package server

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestVideoGalleryDeletionCancelledBeforeJournal(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	clip := *integrityClip(t, v, "keep").VideoFile
	day := clip.Created.UTC().Format(imageGalleryDate)
	token := videoDayToken(day, "UTC", []videoRecord{clip})
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	for _, path := range []string{
		"/api/videos/gallery?day=" + day + "&token=" + token,
		"/api/videos/records/" + clip.ID,
	} {
		w := httptest.NewRecorder()
		router.ServeHTTP(w, httptest.NewRequestWithContext(ctx, http.MethodDelete, path, nil))
		require.Empty(t, w.Body.Bytes())
		require.FileExists(t, v.videoRecordPath(clip.ID))
		require.FileExists(t, clip.Path)
		require.NoFileExists(t, v.videoDeletionPath())
	}
	require.ErrorIs(t, v.deleteVideosContextLocked(ctx, []videoRecord{clip}), context.Canceled)
	require.NoError(t, v.loadVideoGalleryLocked())
	require.Contains(t, v.videoArchive, clip.ID)
}

func TestVideoGalleryDeletionUsesLegacySummary(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	clip := *integrityClip(t, v, "legacy").VideoFile
	// Legacy scripts cannot be decoded as today's window prompt list.
	legacy := struct {
		videoRecord
		Details map[string]string `json:"details"`
	}{clip, map[string]string{"window_prompts": "legacy"}}
	require.NoError(t, writeImageJSON(v.videoRecordPath(clip.ID), legacy))
	reply := imageTestHTTP(router, http.MethodDelete, "/api/videos/records/"+clip.ID, nil, "")
	require.Equal(t, http.StatusOK, reply.Code, reply.Body.String())
	require.NoFileExists(t, v.videoRecordPath(clip.ID))
	require.NoFileExists(t, clip.Path)
}

func TestVideoGalleryDeletionChecksEverySelectedJobBeforeStaging(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	first := *integrityClip(t, v, "first").VideoFile
	last := *integrityClip(t, v, "last").VideoFile
	v.jobs = []*imageJob{pausedVideoFixture(v.root, "unrelated", "shared"), pausedVideoFixture(v.root, last.ID, "private")}
	require.NoError(t, v.canDeleteVideoLocked(first))
	require.ErrorContains(t, v.deleteVideosLocked([]videoRecord{first, last}), "retomável")
	require.NoFileExists(t, v.videoDeletionPath())
	for _, clip := range []videoRecord{first, last} {
		require.FileExists(t, v.videoRecordPath(clip.ID))
		require.FileExists(t, clip.Path)
	}
}

func TestVideoGalleryDeletionLegacyCommitRetainsFrameAcrossRetry(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	frame := deletionFixture(t, v, "input-private", "image.png", true)
	frame.RequestID, frame.SessionID, frame.VideoFrame = "uploaded", "", true
	v.assets[frame.AssetID] = frame
	tx := videoDeletion{Token: "legacy", IDs: []string{"first", "second"}, Committed: true}
	for _, id := range tx.IDs {
		clip := videoRecord{ID: id, Path: filepath.Join(v.root, "out", id, "video.webm")}
		if id == "first" {
			clip.FrameAssetID = frame.AssetID
		}
		require.NoError(t, writeImageJSON(v.videoRecordPath(id)+"."+tx.Token, clip))
	}
	require.NoError(t, writeImageJSON(v.videoDeletionPath(), tx))
	v.videoDeleteOpen = true
	// The second clip fails after the first clip's record has disappeared.
	blocker := filepath.Join(v.root, "job-state", "second.json", "busy")
	require.NoError(t, os.MkdirAll(filepath.Dir(blocker), 0700))
	require.NoError(t, os.WriteFile(blocker, nil, 0600))
	require.Error(t, v.recoverVideoDeletionLocked())
	require.NoFileExists(t, v.videoRecordPath("first")+"."+tx.Token)
	require.FileExists(t, frame.Path)
	require.NoError(t, os.Remove(blocker))
	require.NoError(t, os.Remove(filepath.Dir(blocker)))
	require.NoError(t, v.recoverVideoDeletionLocked())
	require.NoFileExists(t, frame.Path)
	require.NoFileExists(t, v.videoDeletionPath())
}

func TestMiniMaxSourceDeletionWaitsForJournalRecovery(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	private := preparedVideoFixture(t, v.root, "private")
	shared := preparedVideoFixture(t, v.root, "shared")
	v.jobs = []*imageJob{pausedVideoFixture(v.root, "paused", "shared")}
	v.videoDeleteOpen = true
	require.NoError(t, writeImageJSON(v.videoDeletionPath(), videoDeletion{Token: "pending", IDs: []string{"old"}}))
	for _, id := range []string{"private", "shared"} {
		require.NoError(t, v.detachVideoSource(id))
		require.FileExists(t, v.sourcePath(id))
		require.FileExists(t, v.sourcePath(id)+".detached")
	}
	require.NoError(t, v.recoverVideoDeletionLocked())
	for _, suffix := range []string{"", ".json", ".detached"} {
		require.NoFileExists(t, private+suffix)
		require.FileExists(t, shared+suffix)
	}
}
