package server

import (
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestVideoIntegrityFinalRecordRetainsCheckpointOnlyWhenNeeded(t *testing.T) {
	for _, locked := range []bool{false, true} {
		if locked && runtime.GOOS != "windows" {
			continue
		}
		_, v, _, _, _ := newImageTestService(t)
		job := integrityClip(t, v, "durable")
		v.jobs = []*imageJob{job}
		job.VideoWorkDir = v.root
		job.Generation.Profile = defaultVideoProfile().runtimeProfile("i2v")
		cp := job.videoCheckpointPath()
		require.NotEmpty(t, cp)
		require.NoError(t, os.MkdirAll(filepath.Dir(cp), 0700))
		require.NoError(t, os.WriteFile(cp, []byte("fixture"), 0600))
		require.NoError(t, os.WriteFile(cp+".voice", []byte("voice"), 0600))
		record := v.videoRecordPath(job.ID)
		if locked {
			f, err := os.Open(record)
			require.NoError(t, err)
			v.finalizeVideoRecordLocked(job)
			require.NoError(t, f.Close())
		} else {
			require.NoError(t, os.Remove(record))
			require.NoError(t, os.Mkdir(record, 0700))
			v.finalizeVideoRecordLocked(job)
			require.True(t, job.VideoRecordPending)
			require.Error(t, v.canDeleteVideoLocked(*job.VideoFile))
			status, _ := v.clearVideoHistory(job.ID)
			require.Equal(t, 409, status)
			v.preserveVideoDetails()
			job.discoverSavedStep()
			require.FileExists(t, cp)
			require.FileExists(t, cp+".voice")
			require.NoError(t, os.Remove(record))
			v.preserveVideoDetails()
		}
		require.False(t, job.VideoRecordPending)
		require.FileExists(t, record)
		require.NoFileExists(t, cp)
		require.NoFileExists(t, cp+".voice")
	}
}

func TestVideoIntegrityGalleryFailureKeepsRecoverableOutput(t *testing.T) {
	for _, backup := range []bool{false, true} {
		name := "history"
		if backup {
			name = "fallback"
		}
		t.Run(name, func(t *testing.T) {
			_, v, _, _, _ := newImageTestService(t)
			job := &imageJob{ID: "finished", Kind: "video", Status: "running", Generation: &imageGenerationSummary{Prompt: "preserved"}, Video: &imagegen.VideoOptions{Frames: 5, FPS: 16}}
			v.jobs = []*imageJob{job}
			path := filepath.Join(v.root, "output", job.ID, "video.webm")
			require.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
			require.NoError(t, os.WriteFile(path, []byte("fixture"), 0600))
			require.NoError(t, os.MkdirAll(v.videoRecordPath(job.ID), 0700))
			history := filepath.Join(v.root, "jobs.json")
			if backup {
				require.NoError(t, os.MkdirAll(history, 0700))
			}
			err := v.registerVideoResult(job, imagegen.Result{Path: path, Seed: 91})
			require.Error(t, err)
			require.NotNil(t, job.VideoFile)
			require.NoError(t, os.Remove(v.videoRecordPath(job.ID)))
			if backup {
				require.NoError(t, os.Remove(history))
				job.VideoFile = nil
			} else {
				data, err := os.ReadFile(history)
				require.NoError(t, err)
				var snapshots []*imageJob
				require.NoError(t, json.Unmarshal(data, &snapshots))
				require.Len(t, snapshots, 1)
				v.jobs = snapshots
			}
			v.jobs[0].Status = "interrupted"
			v.recoverImageJobStates()
			v.preserveVideoDetails()
			require.NotNil(t, v.jobs[0].VideoFile)
			restored, err := v.readVideo(job.ID)
			require.NoError(t, err)
			require.Equal(t, path, restored.Path)
			require.Equal(t, int64(91), restored.Seed)
			require.Equal(t, "preserved", restored.Details.Prompt)
		})
	}
}

func TestVideoIntegrityInterruptedHistoryChecksFileBeforeDroppingResume(t *testing.T) {
	for _, missing := range []bool{false, true} {
		_, v, _, _, _ := newImageTestService(t)
		job := integrityClip(t, v, "broken")
		if missing {
			require.NoError(t, os.Remove(v.videoRecordPath(job.ID)))
		}
		require.NoError(t, os.WriteFile(job.VideoFile.Path, []byte("damaged"), 0600))
		job.Status = "interrupted"
		v.jobs = []*imageJob{job}
		v.preserveVideoDetails()
		require.Nil(t, job.VideoFile)
		require.NotEmpty(t, job.PersistenceError)
		require.False(t, job.HistoryCleared)
	}
}

func TestVideoIntegrityInterruptedPublicationRetainsCheckpointUntilVerified(t *testing.T) {
	for _, problem := range []string{"deletion pending", "unreadable gallery", "conflicting gallery", "wrong duration"} {
		t.Run(problem, func(t *testing.T) {
			_, v, _, _, _ := newImageTestService(t)
			job := integrityClip(t, v, "interrupted")
			p := defaultVideoProfile()
			p.Width, p.Height = 64, 64
			job.Generation.Profile = p.runtimeProfile("i2v")
			job.VideoWorkDir, job.Status = v.root, "running"
			writeQueueHistoryStep(t, job)
			require.NoError(t, writeImageJSON(filepath.Join(v.root, "jobs.json"), []*imageJob{job}))
			record := v.videoRecordPath(job.ID)
			valid, err := os.ReadFile(record)
			require.NoError(t, err)
			switch problem {
			case "deletion pending":
				require.NoError(t, os.Mkdir(v.videoDeletionPath(), 0700))
			case "unreadable gallery":
				require.NoError(t, os.WriteFile(record, []byte("{"), 0600))
			case "conflicting gallery", "wrong duration":
				other := *job.VideoFile
				if problem == "wrong duration" {
					other.Frames++
				} else {
					other.Seed++
				}
				require.NoError(t, writeImageJSON(record, other))
			}
			t.Setenv("WILDLLAMA_IMAGES_DIR", v.root)
			server := &Server{}
			t.Cleanup(server.stopImageJobs)
			restarted := server.imageService()
			require.FileExists(t, job.videoCheckpointPath())
			require.True(t, restarted.jobs[0].VideoRecordPending)
			require.NotEmpty(t, restarted.jobs[0].CheckpointError)
			require.True(t, restarted.jobs[0].keepJobHistory())
			require.NoError(t, restarted.persistJobsLocked())
			if problem == "deletion pending" {
				require.NoError(t, os.Remove(v.videoDeletionPath()))
			}
			require.NoError(t, os.WriteFile(record, valid, 0600))
			repaired := &Server{}
			t.Cleanup(repaired.stopImageJobs)
			restored := repaired.imageService().jobs[0]
			require.False(t, restored.VideoRecordPending)
			require.Empty(t, restored.PersistenceError)
			require.Empty(t, restored.CheckpointError)
			require.NoFileExists(t, job.videoCheckpointPath())
			after, err := os.ReadFile(record)
			require.NoError(t, err)
			require.Equal(t, valid, after)
		})
	}
}

func integrityClip(t *testing.T, v *imageService, id string) *imageJob {
	t.Helper()
	job := &imageJob{ID: id, Kind: "video", Status: "completed", Generation: &imageGenerationSummary{Prompt: "fixture"}, Video: &imagegen.VideoOptions{Frames: 5, FPS: 16}}
	job.Config.OutputDir = filepath.Join(v.root, "outputs", "videos")
	path := filepath.Join(job.Config.OutputDir, job.ID, "video.webm")
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
	require.NoError(t, os.WriteFile(path, []byte("video fixture"), 0600))
	require.NoError(t, v.registerVideoResult(job, imagegen.Result{Path: path, Seed: 303}))
	return job
}

func TestVideoIntegrityPendingPublicationProtectsOriginalFrame(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	frame := deletionFixture(t, v, "original", "image.png", false)
	job := integrityClip(t, v, "pending")
	p := defaultVideoProfile()
	p.Width, p.Height = 64, 64
	job.Generation.Profile = p.runtimeProfile("i2v")
	job.ParentAssetID, job.VideoWorkDir = frame.AssetID, v.root
	v.jobs = []*imageJob{job}
	writeQueueHistoryStep(t, job)

	// The output disappeared after registration. Recovery needs both the
	// saved step and the original frame if it cannot verify the clip.
	clip := job.VideoFile.Path
	require.NoError(t, os.Rename(clip, clip+".offline"))
	v.finalizeVideoRecordLocked(job)
	require.True(t, job.VideoRecordPending)
	require.False(t, job.canResumeVideo())
	remove := func() int {
		return imageTestHTTP(router, "DELETE", "/api/images/assets/"+frame.AssetID, nil, "").Code
	}
	require.Equal(t, 409, remove())
	require.FileExists(t, frame.Path)
	require.Empty(t, v.assetDeletions)

	require.NoError(t, os.Rename(clip+".offline", clip))
	v.finalizeVideoRecordLocked(job)
	require.False(t, job.VideoRecordPending)
	require.NoFileExists(t, job.videoCheckpointPath())
	require.Equal(t, 200, remove())
}

func TestVideoIntegrityChangedOutputNotServedOrDeleted(t *testing.T) {
	for _, tc := range []struct {
		name        string
		replacement string
	}{{"empty", ""}, {"truncated", "video"}, {"same size", "other fixture"}} {
		t.Run(tc.name, func(t *testing.T) {
			_, v, r, _, _ := newImageTestService(t)
			job := integrityClip(t, v, "clip")
			path := job.VideoFile.Path
			require.Equal(t, 200, imageTestHTTP(r, "HEAD", "/api/videos/files/clip", nil, "").Code)
			require.NoError(t, os.WriteFile(path, []byte(tc.replacement), 0600))
			require.NoError(t, os.Chtimes(path, time.Unix(1, 0), time.Unix(1, 0)))
			require.Equal(t, 404, imageTestHTTP(r, "GET", "/api/videos/files/clip", nil, "").Code)
			require.Equal(t, 409, imageTestHTTP(r, "DELETE", "/api/videos/records/clip", nil, "").Code)
			require.FileExists(t, v.videoRecordPath(job.ID))
			got, err := os.ReadFile(path)
			require.NoError(t, err)
			require.Equal(t, tc.replacement, string(got))
		})
	}
}

func TestVideoIntegrityChangedOutputCannotReplaceInterruptedJob(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	job := integrityClip(t, v, "clip")
	require.NoError(t, os.WriteFile(job.VideoFile.Path, []byte("damaged"), 0600))
	job.Status, job.VideoFile = "interrupted", nil
	v.jobs = []*imageJob{job}
	v.preserveVideoDetails()
	require.Nil(t, job.VideoFile)
	require.NotEmpty(t, job.PersistenceError)
}

func TestVideoIntegrityRestartKeepsCheckpointWhenGalleryGenerationDiffers(t *testing.T) {
	for _, mismatch := range []string{"seed", "frames", "fps"} {
		t.Run(mismatch, func(t *testing.T) {
			_, v, _, _, _ := newImageTestService(t)
			job := integrityClip(t, v, "clip")
			p := defaultVideoProfile()
			p.Width, p.Height = 64, 64
			job.Generation.Profile = p.runtimeProfile("i2v")
			seed := int64(0)
			job.Generation.Profile.Seed = &seed
			job.VideoWorkDir, job.Status = v.root, "interrupted"
			v.jobs = []*imageJob{job}
			writeQueueHistoryStep(t, job)
			record := *job.VideoFile
			job.VideoFile = nil
			record.Seed = seed
			switch mismatch {
			case "seed":
				record.Seed++
			case "frames":
				record.Frames++
			case "fps":
				record.FPS++
			}
			require.NoError(t, v.writeVideoRecordLocked(storedVideo{videoRecord: record}))
			v.preserveVideoDetails()
			job.discoverSavedStep()
			require.Nil(t, job.VideoFile)
			require.NotEmpty(t, job.PersistenceError)
			require.Equal(t, 1, job.resumableStep())
			require.Error(t, v.canDeleteVideoLocked(record))
			require.FileExists(t, job.videoCheckpointPath())
			require.FileExists(t, record.Path)
		})
	}
}

func TestVideoIntegrityStaleDayDeletionRollsBack(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	first := *integrityClip(t, v, "one").VideoFile
	stale := *integrityClip(t, v, "two").VideoFile
	require.NoError(t, v.loadVideoGalleryLocked())
	replacement := stale
	replacement.Path = filepath.Join(v.root, "other", replacement.ID, "video.webm")
	require.NoError(t, os.MkdirAll(filepath.Dir(replacement.Path), 0700))
	require.NoError(t, os.WriteFile(replacement.Path, []byte("replacement"), 0600))
	require.NoError(t, writeImageJSON(v.videoRecordPath(replacement.ID), storedVideo{videoRecord: replacement}))
	require.Error(t, v.deleteVideosLocked([]videoRecord{first, stale}))
	for _, path := range []string{first.Path, stale.Path, replacement.Path, v.videoRecordPath(first.ID), v.videoRecordPath(stale.ID)} {
		require.FileExists(t, path)
	}
	require.NoFileExists(t, v.videoDeletionPath())
	require.NoError(t, v.loadVideoGalleryLocked())
	require.Equal(t, replacement.Path, v.videoArchive[replacement.ID].Path)
	require.NotEqual(t, videoDayToken("today", "UTC", []videoRecord{first, stale}), videoDayToken("today", "UTC", []videoRecord{first, replacement}))
}

func TestVideoIntegrityLegacyPlaybackUsesOnlySummary(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	id := "legacy"
	path := filepath.Join(v.root, "out", id, "video.webm")
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
	require.NoError(t, os.WriteFile(path, []byte("legacy"), 0600))
	// Legacy files can have unknown details while retaining a valid summary.
	record := map[string]any{"id": id, "path": path, "details": map[string]any{"window_prompts": "old layout"}}
	require.NoError(t, writeImageJSON(v.videoRecordPath(id), record))
	require.Equal(t, 200, imageTestHTTP(router, "GET", "/api/videos/files/"+id, nil, "").Code)
	require.NoError(t, v.loadVideoGalleryLocked())
	require.Contains(t, v.videoArchive, id)
}

func TestVideoIntegrityLegacyCleanupPreservesReplacement(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	job := integrityClip(t, v, "legacy")
	require.NoError(t, os.WriteFile(job.VideoFile.Path, []byte("replaced"), 0600))
	require.Error(t, removeVideoOutput(*job.VideoFile))
	require.FileExists(t, job.VideoFile.Path)
}

func TestVideoIntegrityCachedIndividualDeletionRequiresRefresh(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	job := integrityClip(t, v, "modified")
	require.NoError(t, v.loadVideoGalleryLocked())
	replacement := *job.VideoFile
	replacement.Seed++
	require.NoError(t, writeImageJSON(v.videoRecordPath(job.ID), storedVideo{videoRecord: replacement}))
	status, _ := v.videoDetail(t.Context(), job.ID, true)
	require.Equal(t, 409, status)
	require.FileExists(t, job.VideoFile.Path)
	require.FileExists(t, v.videoRecordPath(job.ID))
	require.NoError(t, v.loadVideoGalleryLocked())
	require.Equal(t, replacement.Seed, v.videoArchive[job.ID].Seed)
}

func TestVideoIntegrityPartialCleanupRetainsPrivateFrameIDs(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	var clips []videoRecord
	var frames []imageAssetRecord
	for _, id := range []string{"one", "two"} {
		frame := deletionFixture(t, v, "input-"+id, "image.png", true)
		frame.RequestID, frame.SessionID, frame.VideoFrame = "uploaded-"+id, "", true
		v.assets[frame.AssetID] = frame
		frames = append(frames, frame)
		clip := *integrityClip(t, v, id).VideoFile
		clip.FrameAssetID = frame.AssetID
		require.NoError(t, writeImageJSON(v.videoRecordPath(id), storedVideo{videoRecord: clip}))
		clips = append(clips, clip)
	}
	// The first file is gone by the time the second cleanup fails.
	block := filepath.Join(v.root, "job-state", "two.json")
	require.NoError(t, os.MkdirAll(block, 0700))
	require.NoError(t, os.WriteFile(filepath.Join(block, "locked"), nil, 0600))
	require.Error(t, v.deleteVideosLocked(clips))
	require.FileExists(t, v.videoDeletionPath())
	require.NoError(t, os.Remove(filepath.Join(block, "locked")))
	require.NoError(t, os.Remove(block))
	require.NoError(t, v.recoverVideoDeletionLocked())
	require.NoFileExists(t, v.videoDeletionPath())
	for _, frame := range frames {
		require.NoFileExists(t, frame.Path)
		require.NotContains(t, v.assets, frame.AssetID)
	}
}
