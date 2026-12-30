package server

import (
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestVideoFrameReleasedOnlyAfterLastClipAndAttempt(t *testing.T) {
	_, v, r, _, _ := newImageTestService(t)
	body := imageUploadFixture(t, 12)
	upload := func(request string, frame bool) imageAsset {
		url := imageUploadURI(request, "")
		if frame {
			url += "&video_frame=true"
		}
		reply := imageTestHTTP(r, "POST", url, body, "image/png")
		require.Equal(t, 201, reply.Code, reply.Body.String())
		value, _ := imageUploadedResponse(t, reply)
		return value
	}
	frame := upload("first-frame", true)
	legacy := upload("legacy-copy", false)
	draft := upload("pending-frame", true)
	require.True(t, v.assets[frame.AssetID].VideoFrame)
	add := func(id string) {
		job := &imageJob{ID: id, Kind: "video", Status: "completed", ParentAssetID: frame.AssetID,
			Video: &imagegen.VideoOptions{Frames: 5, FPS: 16}, Generation: &imageGenerationSummary{}}
		path := filepath.Join(v.root, "output", id, "video.webm")
		require.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
		require.NoError(t, os.WriteFile(path, []byte("clip"), 0600))
		require.NoError(t, v.registerVideoResult(job, imagegen.Result{Path: path}))
	}
	add("one")
	add("two")
	// Published videos need not be in the bounded queue anymore.
	v.jobs = []*imageJob{{ID: "paused", Kind: "video", Status: "paused", ParentAssetID: frame.AssetID, Generation: &imageGenerationSummary{}}}
	code, _ := v.videoDetail(t.Context(), "one", true)
	require.Equal(t, 200, code)
	require.FileExists(t, frame.Path)
	code, _ = v.clearVideoHistory("paused")
	require.Equal(t, 200, code)
	require.FileExists(t, frame.Path)
	code, _ = v.videoDetail(t.Context(), "two", true)
	require.Equal(t, 200, code)
	require.NoFileExists(t, frame.Path)
	require.NotContains(t, v.assets, frame.AssetID)
	require.FileExists(t, draft.Path)
	v.releaseVideoFramesLocked(legacy.AssetID)
	require.FileExists(t, legacy.Path)
}

func TestVideoFrameDraftGraceAndImageSharing(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	frame := deletionFixture(t, v, "input-video", "image.png", true)
	frame.RequestID, frame.SessionID, frame.VideoFrame = "uploaded", "", true
	frame.GeneratedAtMS = time.Now().UnixMilli()
	v.assets[frame.AssetID] = frame
	v.releaseVideoFramesLocked()
	require.FileExists(t, frame.Path)
	frame.GeneratedAtMS = time.Now().Add(-8 * 24 * time.Hour).UnixMilli()
	v.assets[frame.AssetID] = frame
	saved := deletionFixture(t, v, "retained", "image.png", false)
	saved.ReferenceAssetIDs = []string{frame.AssetID}
	v.assets[saved.AssetID] = saved
	v.releaseVideoFramesLocked()
	require.FileExists(t, frame.Path)
	require.Nil(t, v.videoArchive, "an image owner already rules out deletion")
	saved.ReferenceAssetIDs = nil
	v.assets[saved.AssetID] = saved
	v.releaseVideoFramesLocked()
	require.NoFileExists(t, frame.Path)
	require.FileExists(t, saved.Path)
}

func TestVideoFrameCleanupNeverFollowsUnexpectedAncestors(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	input := deletionFixture(t, v, "input-original", "image.png", true)
	frame := deletionFixture(t, v, "input-private", "image.png", true)
	frame.SessionID, frame.RequestID, frame.VideoFrame = "", "uploaded", true
	frame.ParentAssetID = input.AssetID
	v.assets[frame.AssetID] = frame
	v.releaseVideoFramesLocked(frame.AssetID)
	require.FileExists(t, input.Path)
	require.FileExists(t, frame.Path)
	frame.ParentAssetID = ""
	frame.ReferenceAssetIDs = []string{input.AssetID}
	v.assets[frame.AssetID] = frame
	v.releaseVideoFramesLocked(frame.AssetID)
	require.FileExists(t, input.Path)
	require.FileExists(t, frame.Path)
	require.Empty(t, v.assetDeletions)
}

func TestVideoFrameRetainedByPendingPublication(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	frame := deletionFixture(t, v, "input-private", "image.png", true)
	frame.RequestID, frame.SessionID, frame.VideoFrame = "uploaded", "", true
	v.assets[frame.AssetID] = frame
	v.jobs = []*imageJob{{ID: "pending", Kind: "video", Status: "interrupted", VideoRecordPending: true,
		VideoFile: &videoRecord{ID: "pending", FrameAssetID: frame.AssetID}}}
	v.releaseVideoFramesLocked(frame.AssetID)
	require.FileExists(t, frame.Path)
	v.jobs = nil
	v.releaseVideoFramesLocked(frame.AssetID)
	require.NoFileExists(t, frame.Path)
}

func TestVideoFrameRecoveryHonorsCommitAndSharedClips(t *testing.T) {
	for _, test := range []struct {
		name           string
		commit, shared bool
	}{{"rollback", false, false}, {"committed", true, false}, {"shared", true, true}} {
		t.Run(test.name, func(t *testing.T) {
			_, v, router, _, _ := newImageTestService(t)
			t.Setenv("WILDLLAMA_IMAGES_DIR", v.root)
			reply := imageTestHTTP(router, "POST", imageUploadURI("saved-frame", "")+"&video_frame=true", imageUploadFixture(t, 80), "image/png")
			require.Equal(t, 201, reply.Code)
			frame, _ := imageUploadedResponse(t, reply)
			stage := func(id, suffix string) {
				r := videoRecord{ID: id, FrameAssetID: frame.AssetID, Path: filepath.Join(v.root, "out", id, "video.webm")}
				require.NoError(t, os.MkdirAll(filepath.Dir(r.Path), 0700))
				require.NoError(t, os.WriteFile(r.Path+suffix, []byte("fixture"), 0600))
				require.NoError(t, writeImageJSON(v.videoRecordPath(id)+suffix, storedVideo{videoRecord: r}))
			}
			stage("deleted", ".stage")
			if test.shared {
				stage("kept", "")
			}
			require.NoError(t, writeImageJSON(v.videoDeletionPath(), videoDeletion{Token: "stage", IDs: []string{"deleted"}, Committed: test.commit}))
			restarted := &Server{}
			t.Cleanup(restarted.stopImageJobs)
			recovered := restarted.imageService()
			require.NoError(t, recovered.assetDeleteErr)
			require.NoFileExists(t, v.videoDeletionPath())
			if test.commit && !test.shared {
				require.NoFileExists(t, frame.Path)
				require.NotContains(t, recovered.assets, frame.AssetID)
			} else {
				require.FileExists(t, frame.Path)
				require.Contains(t, recovered.assets, frame.AssetID)
			}
		})
	}
}
