package server

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestImageDeletionWaitsForCompleteCatalog(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	a := deletionFixture(t, v, "batch", "image.png", false)
	b := deletionFixture(t, v, "batch", "image-2.png", false)
	require.NoError(t, writeImageJSON(filepath.Join(v.root, "deleted-assets.json"), map[string]imageAssetRecord{a.AssetID: a}))
	// Opening the catalog fails before the sibling can be discovered.
	catalog := filepath.Join(v.root, "assets.sqlite3")
	require.NoError(t, os.Mkdir(catalog, 0700))
	t.Setenv("WILDLLAMA_IMAGES_DIR", v.root)
	restarted := &Server{}
	t.Cleanup(restarted.stopImageJobs)
	blocked := restarted.imageService()
	require.Error(t, blocked.assetCatalogError)
	require.Error(t, blocked.assetDeleteErr)
	require.FileExists(t, b.Path)
	require.FileExists(t, a.Path)
	require.False(t, blocked.assetDeletions[a.AssetID].DeletionCompleted)
	require.NoError(t, os.Remove(catalog))
	require.NoError(t, v.syncImageAssetsLocked())
	recovered := &Server{}
	t.Cleanup(recovered.stopImageJobs)
	current := recovered.imageService()
	require.NoError(t, current.assetDeleteErr)
	require.True(t, current.assetDeletions[a.AssetID].DeletionCompleted)
	require.NoFileExists(t, a.Path)
	require.FileExists(t, b.Path)
}

func TestImageDeletionKeepsRecreatedPathsAndUnrelatedFiles(t *testing.T) {
	for _, mode := range []string{"last asset", "session"} {
		t.Run(mode, func(t *testing.T) {
			_, v, router, _, _ := newImageTestService(t)
			a := deletionFixture(t, v, "batch", "image.png", false)
			b := deletionFixture(t, v, "batch", "image-2.png", false)
			v.jobs = []*imageJob{{ID: a.JobID, Kind: "generate", SessionID: a.SessionID, Config: v.config, Status: "completed"}}
			remove := func(path string) {
				t.Helper()
				res := imageTestHTTP(router, "DELETE", "/api/images/"+path, nil, "")
				require.Equal(t, 200, res.Code, res.Body.String())
			}
			remove("assets/" + a.AssetID)
			dir := filepath.Dir(a.Path)
			note := filepath.Join(dir, "notes.txt")
			foreign := filepath.Join(dir, ".wildimage-holiday", "backup.png")
			temporary := filepath.Join(dir, ".wildimage-12345", "generated.png")
			for _, path := range []string{a.Path, note, foreign, temporary, filepath.Join(dir, "preview.tmp")} {
				require.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
				require.NoError(t, os.WriteFile(path, []byte("replacement"), 0600))
			}
			remove("assets/" + a.AssetID)
			require.FileExists(t, a.Path)
			if mode == "session" {
				remove("sessions/" + a.SessionID)
			} else {
				remove("assets/" + b.AssetID)
			}
			require.NoFileExists(t, b.Path)
			require.NoFileExists(t, temporary)
			require.NoFileExists(t, filepath.Join(dir, "preview.tmp"))
			for _, path := range []string{a.Path, note, foreign} {
				got, err := os.ReadFile(path)
				require.NoError(t, err)
				require.Equal(t, "replacement", string(got))
			}
		})
	}
}

func TestImageDeletionRetryDoesNotCollectNewlyUnusedInput(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	a := deletionFixture(t, v, "output", "image.png", false)
	input := deletionFixture(t, v, "input", "image.png", true)
	a.ReferenceAssetIDs = []string{input.AssetID}
	v.assets[a.AssetID] = a
	// A second job keeps the reference alive during the original deletion.
	v.jobs = []*imageJob{{ID: "other", Status: "completed", ParentAssetID: input.AssetID}}
	remove := func() {
		res := imageTestHTTP(router, "DELETE", "/api/images/assets/"+a.AssetID, nil, "")
		require.Equal(t, 200, res.Code, res.Body.String())
	}
	remove()
	require.FileExists(t, input.Path)
	v.jobs = nil // bounded history is pruned before the client retries
	remove()
	require.FileExists(t, input.Path)
	require.NotContains(t, v.assetDeletions, input.AssetID)
}

func TestImageDeletionCompletedReceiptReconcilesStaleCatalog(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	a := deletionFixture(t, v, "deleted", "image.png", false)
	res := imageTestHTTP(router, "DELETE", "/api/images/assets/"+a.AssetID, nil, "")
	require.Equal(t, 200, res.Code, res.Body.String())
	// Restoring an older catalog must not revive this row or give the
	// completed receipt permission to unlink a replacement a second time.
	require.NoError(t, v.persistImageAssetsLocked(map[string]imageAssetRecord{a.AssetID: a}, nil))
	require.NoError(t, os.MkdirAll(filepath.Dir(a.Path), 0700))
	require.NoError(t, os.WriteFile(a.Path, []byte("replacement"), 0600))
	t.Setenv("WILDLLAMA_IMAGES_DIR", v.root)
	s := &Server{}
	t.Cleanup(s.stopImageJobs)
	restarted := s.imageService()
	require.NoError(t, restarted.assetDeleteErr)
	require.NotContains(t, restarted.assets, a.AssetID)
	require.NoError(t, restarted.loadImageCatalog())
	require.NotContains(t, restarted.assets, a.AssetID)
	require.FileExists(t, a.Path)
}

func TestImageDeletionGalleryReplayDoesNotRetryUnrelatedPendingItem(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	a := deletionFixture(t, v, "removed", "image.png", false)
	token := imageGalleryDeleteToken("undated", "UTC", []string{a.AssetID})
	_, err := v.deleteImageAssetsLocked([]imageAssetRecord{a}, token)
	require.NoError(t, err)
	unrelated := deletionFixture(t, v, "other", "image.png", false)
	v.assetDeletions[unrelated.AssetID] = unrelated
	body, err := json.Marshal(map[string]any{"day": "undated", "tz": "UTC", "count": 1, "delete_token": token})
	require.NoError(t, err)
	res := imageTestHTTP(router, "DELETE", "/api/images/gallery/day", body, "application/json")
	require.Equal(t, 200, res.Code, res.Body.String())
	require.FileExists(t, unrelated.Path)
	require.False(t, v.assetDeletions[unrelated.AssetID].DeletionCompleted)
}

func TestLegacyImageDeletionKeepsReplacementDuringJournalCommit(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	asset := deletionFixture(t, v, "legacy", "image.png", false)
	checked, err := asset.checkRemoval()
	require.NoError(t, err)
	require.NotNil(t, checked)

	// Simulate another writer publishing a different file while the
	// deletion journal is committed. Legacy rows have no content digest.
	require.NoError(t, os.Rename(asset.Path, asset.Path+".old"))
	replacement := make([]byte, checked.Size())
	require.NoError(t, os.WriteFile(asset.Path, replacement, 0600))
	require.NoError(t, os.Chtimes(asset.Path, checked.ModTime(), checked.ModTime()))
	err = removeCheckedImagePath(asset.OutputRoot, asset.relativePath(), false, checked)
	require.ErrorIs(t, err, errImageAssetChanged)
	got, err := os.ReadFile(asset.Path)
	require.NoError(t, err)
	require.Equal(t, replacement, got)
}

func TestImageDeletionDetectsContentChangeWithSameStamp(t *testing.T) {
	// Pick two decodable fixture PNGs with the same length and dimensions.
	seen := map[int][]byte{}
	var original, replacement []byte
	for i := range 256 {
		data := imageUploadFixture(t, uint8(i))
		if old, ok := seen[len(data)]; ok {
			original, replacement = old, data
			break
		}
		seen[len(data)] = data
	}
	require.NotEmpty(t, original)
	require.NotEqual(t, original, replacement)
	for _, mode := range []string{"output", "upload pending on restart"} {
		t.Run(mode, func(t *testing.T) {
			_, v, router, _, _ := newImageTestService(t)
			var asset imageAssetRecord
			if mode == "output" {
				job := &imageJob{ID: "saved", Kind: "generate", Status: "completed", Config: v.config}
				v.jobs = []*imageJob{job}
				path := filepath.Join(job.Config.OutputDir, job.ID, "image.png")
				require.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
				require.NoError(t, os.WriteFile(path, original, 0600))
				result := imagegen.Result{Path: path, Width: 64, Height: 32}
				require.NoError(t, v.registerImageResult(nil, job, result, "image.png", 0, 1, 1))
				asset = v.assets[job.Result.AssetID]
			} else {
				res := imageTestHTTP(router, "POST", imageUploadURI("", ""), original, "image/png")
				require.Equal(t, 201, res.Code, res.Body.String())
				upload, _ := imageUploadedResponse(t, res)
				asset = v.assets[upload.AssetID]
				require.NoError(t, writeImageJSON(filepath.Join(v.root, "deleted-assets.json"), map[string]imageAssetRecord{asset.AssetID: asset}))
			}
			before, err := os.Stat(asset.Path)
			require.NoError(t, err)
			replace := func(data []byte) {
				t.Helper()
				require.NoError(t, os.WriteFile(asset.Path, data, 0600))
				require.NoError(t, os.Chtimes(asset.Path, before.ModTime(), before.ModTime()))
				after, err := os.Stat(asset.Path)
				require.NoError(t, err)
				require.True(t, asset.matchesFile(after))
			}
			replace(replacement)
			t.Setenv("WILDLLAMA_IMAGES_DIR", v.root)
			s := &Server{}
			t.Cleanup(s.stopImageJobs)
			restarted := s.imageService()
			if mode != "output" {
				require.ErrorIs(t, restarted.assetDeleteErr, errImageAssetChanged)
			}
			remove := func() int {
				return imageTestHTTP(mustImageRouter(t, s), "DELETE", "/api/images/assets/"+asset.AssetID, nil, "").Code
			}
			require.Equal(t, 409, remove())
			got, err := os.ReadFile(asset.Path)
			require.NoError(t, err)
			require.Equal(t, replacement, got)
			replace(original)
			require.Equal(t, 200, remove())
			require.NoFileExists(t, asset.Path)
		})
	}
}
