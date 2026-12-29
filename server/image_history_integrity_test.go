package server

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestMediaHistoryConflictingJobsKeepDetachedSource(t *testing.T) {
	root := t.TempDir()
	t.Setenv("WILDLLAMA_IMAGES_DIR", root)
	clip := preparedVideoFixture(t, root, "source")
	require.NoError(t, os.WriteFile(clip+".detached", nil, 0600))
	history := filepath.Join(root, "jobs.json")
	require.NoError(t, writeImageJSON(history, []*imageJob{
		{ID: "same", Kind: "generate", Status: "completed"},
		{ID: "same", Kind: "video", Status: "queued"},
	}))
	original, err := os.ReadFile(history)
	require.NoError(t, err)
	s := &Server{}
	t.Cleanup(s.stopImageJobs)
	v := s.imageService()
	require.ErrorContains(t, v.jobHistoryError, "job history")
	require.Error(t, v.persistJobsLocked())
	require.FileExists(t, clip)
	after, err := os.ReadFile(history)
	require.NoError(t, err)
	require.Equal(t, original, after)
}

func TestImageCatalogRejectsConflictingIdentities(t *testing.T) {
	t.Run("legacy", func(t *testing.T) {
		root := t.TempDir()
		t.Setenv("WILDLLAMA_IMAGES_DIR", root)
		require.NoError(t, writeImageJSON(filepath.Join(root, "assets.json"), map[string]imageAssetRecord{
			"one/image.png": {imageAsset: imageAsset{AssetID: "one/image.png"}},
			"two/image.png": {imageAsset: imageAsset{AssetID: "other/image.png"}},
		}))
		s := &Server{}
		t.Cleanup(s.stopImageJobs)
		v := s.imageService()
		require.Error(t, v.assetCatalogError)
		require.Empty(t, v.assets)
		require.Error(t, v.syncImageAssetsLocked())
		require.NoFileExists(t, filepath.Join(root, "assets.sqlite3"))
	})
	t.Run("transaction", func(t *testing.T) {
		v := &imageService{root: t.TempDir(), assets: map[string]imageAssetRecord{"one": {imageAsset: imageAsset{AssetID: "one"}}}}
		require.NoError(t, v.syncImageAssetsLocked())
		require.Error(t, v.persistImageAssetsLocked(map[string]imageAssetRecord{"two": {imageAsset: imageAsset{AssetID: "other"}}}, []string{"one"}))
		require.NoError(t, v.loadImageCatalog())
		require.Contains(t, v.assets, "one")
	})
}

func TestImageRestartPreservesUnreadableReceipt(t *testing.T) {
	root := t.TempDir()
	t.Setenv("WILDLLAMA_IMAGES_DIR", root)
	job := &imageJob{ID: "batch", RequestID: "original", Kind: "generate", Status: "running"}
	require.NoError(t, writeImageJSON(filepath.Join(root, "jobs.json"), []*imageJob{job}))
	state := filepath.Join(root, "job-state", "batch.json")
	require.NoError(t, os.MkdirAll(state, 0700))
	s := &Server{}
	t.Cleanup(s.stopImageJobs)
	v := s.imageService()
	require.NotEmpty(t, cloneImageJobLocked(v.jobs[0]).PersistenceError)
	code, _ := v.clearImageHistory()
	require.Equal(t, 409, code)
	require.DirExists(t, state)
	for range 201 {
		v.jobs = append(v.jobs, &imageJob{ID: newImageID(), Kind: "generate", Status: "completed", CreatedAt: time.Now().UTC()})
	}
	require.NoError(t, v.persistJobsLocked())
	require.Equal(t, "batch", v.jobs[0].ID)
	require.NoError(t, os.Remove(state))
	now := time.Now().UTC()
	job.Status, job.Phase, job.FinishedAt = "completed", "completed", &now
	require.NoError(t, writeImageJSON(state, job))
	restart := &Server{}
	t.Cleanup(restart.stopImageJobs)
	saved := restart.imageService().jobs[0]
	require.Equal(t, "batch", saved.ID)
	require.Equal(t, "completed", saved.Status)
	require.Empty(t, cloneImageJobLocked(saved).PersistenceError)
}
