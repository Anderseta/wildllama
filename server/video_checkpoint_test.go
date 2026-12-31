package server

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"testing"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestVideoCheckpointRechecksVoiceBeforeRelease(t *testing.T) {
	for _, scenario := range []string{"missing", "changed", "reserve"} {
		t.Run(scenario, func(t *testing.T) {
			v := &imageService{}
			job := pausedVideoFixture(t.TempDir(), "saved", "")
			job.Video.History = nil
			job.Generation.Profile.Width, job.Generation.Profile.Height = 64, 64
			job.voiceReference = []byte("original")
			job.VoiceDigest = videoVoiceDigest(job.voiceReference)
			require.NoError(t, job.saveResumeVoice())
			writeQueueHistoryStep(t, job)
			job.discoverSavedStep()
			path := job.videoCheckpointPath()
			cp, err := imagegen.LoadVideoCheckpoint(path, job.latentSize(), job.Video.Windows())
			require.NoError(t, err)
			defer cp.Close()
			job.checkpoint = cp

			if scenario == "changed" {
				require.NoError(t, os.WriteFile(path+".voice", []byte("modified"), 0600))
			} else {
				require.NoError(t, os.Remove(path+".voice"))
			}
			if scenario == "reserve" {
				job.Config.MinFreeDiskMiB = 1 << 30
			}
			v.releaseSavedVideoCheckpoint(job)
			require.Nil(t, job.checkpoint)
			require.Zero(t, cp.Step())
			require.Equal(t, 1, job.diskStep)
			if scenario == "reserve" {
				require.Contains(t, job.CheckpointError, "voz")
				require.NoFileExists(t, path+".voice")
				require.Equal(t, []byte("original"), job.voiceReference)
				return
			}
			require.Empty(t, job.CheckpointError)
			job.voiceReference = nil
			voice, err := job.resumeVoice()
			require.NoError(t, err)
			require.Equal(t, []byte("original"), voice)
		})
	}
}

func TestVideoCheckpointRejectsLinkBeforeQueueing(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	v.workerStarted = true
	job := pausedVideoFixture(v.root, "saved", "")
	job.Video.History = nil
	job.Generation.Profile.Width, job.Generation.Profile.Height = 64, 64
	v.jobs = []*imageJob{job}
	writeQueueHistoryStep(t, job)
	path := job.videoCheckpointPath()
	require.NoError(t, os.Rename(path, path+".original"))
	if err := os.Symlink(path+".original", path); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	job.discoverSavedStep()
	require.True(t, job.unreadableStep)
	require.Zero(t, job.diskStep)
	code, _ := v.resumeVideo(job.ID)
	require.Equal(t, http.StatusConflict, code)
	require.Empty(t, v.queue)
	require.Same(t, job, v.jobs[0])
	require.FileExists(t, path+".original")
}

func TestVideoResumeDuplicateWithoutWorkerContext(t *testing.T) {
	job := &imageJob{ID: "resumed", Kind: "video", Video: &imagegen.VideoOptions{}, Status: "queued", isResume: true}
	v := &imageService{jobs: []*imageJob{job}}
	check := func(want int) {
		t.Helper()
		status, result := v.resumeVideo(job.ID)
		require.Equal(t, want, status)
		require.Same(t, job, v.jobs[0])
		require.Empty(t, v.queue)
		if want == http.StatusAccepted {
			require.NotSame(t, job, result["job"])
			require.Equal(t, job.ID, result["job"].(*imageJob).ID)
		}
	}
	check(http.StatusAccepted)
	job.pauseRequested = true
	check(http.StatusConflict)
	job.pauseRequested = false
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	job.ctx = ctx
	check(http.StatusConflict)
}

func TestVideoResumeCancellationDuringAdmission(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	v.workerStarted = true
	job := pausedVideoFixture(v.root, "saved", "")
	job.Video.History = nil
	v.jobs = []*imageJob{job}
	path := "/api/videos/jobs/saved"
	resume := func(ctx context.Context) int {
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, httptest.NewRequestWithContext(ctx, http.MethodPost, path+"/resume", nil))
		return rec.Code
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	resume(ctx)
	require.Empty(t, v.queue)
	require.Same(t, job, v.jobs[0])

	ctx, cancel = context.WithCancel(t.Context())
	require.Equal(t, http.StatusAccepted, resume(ctx))
	cancel()
	current := <-v.queue
	require.NoError(t, current.ctx.Err())
	current.Status, current.executing = "running", true
	require.Equal(t, http.StatusAccepted, resume(t.Context()))
	require.Equal(t, http.StatusAccepted, imageTestHTTP(router, http.MethodPost, path+"/pause", nil, "").Code)
	require.Equal(t, http.StatusConflict, resume(t.Context()))
	require.Empty(t, v.queue)
	require.Same(t, current, v.jobs[0])
}
