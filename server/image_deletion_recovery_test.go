package server

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestImageDeletionPreservesResumableVideoReference(t *testing.T) {
	_, v, r, _, _ := newImageTestService(t)
	frame := deletionFixture(t, v, "frame", "image.png", false)
	job := &imageJob{ID: "paused", Kind: "video", Status: "cancelled", ParentAssetID: frame.AssetID,
		Video: &imagegen.VideoOptions{}, diskStep: 2}
	v.jobs = []*imageJob{job}
	deleteFrame := func() int {
		return imageTestHTTP(r, "DELETE", "/api/images/assets/"+frame.AssetID, nil, "").Code
	}
	require.Equal(t, 409, deleteFrame())
	require.FileExists(t, frame.Path)
	require.Empty(t, v.assetDeletions)
	job.diskStep = 0
	require.Equal(t, 200, deleteFrame())
}

func TestImageDeletionWaitsForOtherStoppingSessions(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	v.deletedSessions = map[string]bool{"chat-a": true, "chat-b": true}
	frame := deletionFixture(t, v, "frame", "image.png", false)
	job := &imageJob{ID: "active", SessionID: "chat-a", Kind: "generate", Status: "running", executing: true,
		Config: v.config, ParentAssetID: frame.AssetID}
	v.jobs = []*imageJob{job}
	v.ownedDirectories = map[string]imageOwnedDirectory{job.ID: {SessionID: job.SessionID, Root: v.config.OutputDir}}
	folder := filepath.Join(v.config.OutputDir, job.ID)
	require.NoError(t, os.MkdirAll(folder, 0700))
	_, _, _, err := v.deleteImageSessionFilesLocked("chat-b", nil)
	require.NoError(t, err)
	require.FileExists(t, frame.Path)
	require.DirExists(t, folder)
	job.executing = false
	job.Status = "cancelled"
	_, _, _, err = v.deleteImageSessionFilesLocked("chat-a", nil)
	require.NoError(t, err)
	require.NoFileExists(t, frame.Path)
	require.NoDirExists(t, folder)
}

func TestImageDeletionJournalOmitsPromptsAndRecoversLargeLegacyBatches(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	path := filepath.Join(v.root, "deleted-assets.json")
	a := deletionFixture(t, v, "published", "image.png", false)
	a.Generation = &imageGenerationMetadata{Prompt: "private prompt"}
	_, err := v.deleteImageAssetsLocked([]imageAssetRecord{a}, "")
	require.NoError(t, err)
	data, err := os.ReadFile(path)
	require.NoError(t, err)
	require.NotContains(t, string(data), "private prompt")

	// Old journals could exceed 16 MiB with a single large series.
	out, err := os.Create(path)
	require.NoError(t, err)
	_, err = out.WriteString("{")
	require.NoError(t, err)
	a.Generation.Prompt = strings.Repeat("a", 32768)
	a.DeletionCompleted = true
	for i := range 512 {
		a.JobID = fmt.Sprintf("legacy-%d", i)
		a.AssetID = a.JobID + "/" + a.Filename
		a.Path = filepath.Join(a.OutputRoot, a.relativePath())
		if i > 0 {
			_, err = out.WriteString(",")
			require.NoError(t, err)
		}
		_, err = fmt.Fprintf(out, "%q:", a.AssetID)
		require.NoError(t, err)
		require.NoError(t, json.NewEncoder(out).Encode(a))
	}
	_, err = out.WriteString("}")
	require.NoError(t, err)
	require.NoError(t, out.Close())
	v.loadImageAssetDeletions()
	require.NoError(t, v.assetDeleteErr)
	require.Len(t, v.assetDeletions, 512)
	require.Nil(t, v.assetDeletions[a.AssetID].Generation)
	info, err := os.Stat(path)
	require.NoError(t, err)
	require.Less(t, info.Size(), int64(1<<20))
}

func TestImageDeletionJournalRejectsPartialContents(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	a := deletionFixture(t, v, "safe", "image.png", false)
	record, err := json.Marshal(a)
	require.NoError(t, err)
	path := filepath.Join(v.root, "deleted-assets.json")
	for _, body := range []string{fmt.Sprintf("{%q:%s,%q:%s}", a.AssetID, record, a.AssetID, record),
		fmt.Sprintf("{%q:%s,%q:false}", a.AssetID, record, "broken"),
		fmt.Sprintf("{%q:%s} null", a.AssetID, record)} {
		require.NoError(t, os.WriteFile(path, []byte(body), 0600))
		v.loadImageAssetDeletions()
		require.Error(t, v.assetDeleteErr)
		require.Empty(t, v.assetDeletions)
		require.FileExists(t, a.Path)
	}
}

func TestVideoDeletionDayRejectsBusyClipBeforeDeletingSiblings(t *testing.T) {
	s, v, _, _, _ := newImageTestService(t)
	router := gin.New()
	s.registerVideoRoutes(router)
	start := time.Date(2026, 11, 21, 15, 0, 0, 0, time.UTC)
	clips := []videoRecord{{ID: "recent", Created: start}, {ID: "older", Created: start.Add(-time.Minute)}}
	for i := range clips {
		clip := &clips[i]
		clip.Path = filepath.Join(v.root, "out", clip.ID, "video.webm")
		require.NoError(t, os.MkdirAll(filepath.Dir(clip.Path), 0700))
		require.NoError(t, os.WriteFile(clip.Path, []byte("test"), 0600))
		require.NoError(t, writeImageJSON(v.videoRecordPath(clip.ID), storedVideo{videoRecord: *clip}))
	}
	v.jobs = []*imageJob{{ID: "older", Kind: "video", Status: "running", executing: true}}
	day := "2026-11-21"
	path := "/api/videos/gallery?tz=UTC&day=" + day + "&token=" + videoDayToken(day, "UTC", clips)
	require.Equal(t, 409, imageTestHTTP(router, "DELETE", path, nil, "").Code)
	for _, clip := range clips {
		require.FileExists(t, clip.Path)
		require.FileExists(t, v.videoRecordPath(clip.ID))
	}
}
