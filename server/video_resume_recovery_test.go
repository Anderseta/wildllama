package server

import (
	"net/http"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestMiniMaxResumeRechecksFirstCheckpoint(t *testing.T) {
	for _, scenario := range []string{"absent", "restored", "damaged"} {
		t.Run(scenario, func(t *testing.T) {
			root := t.TempDir()
			job := pausedVideoFixture(root, "retry", "")
			job.Video.History = nil
			job.Video.Long.Window = 39
			job.Generation.Profile.Width, job.Generation.Profile.Height = 64, 64
			job.Generation.Profile.Seed = new(int64)
			job.ResumeFromStart = true
			job.discoverSavedStep()
			require.Zero(t, job.resumableStep())
			v := &imageService{root: root, ctx: t.Context(), jobs: []*imageJob{job}, queue: make(chan *imageJob, 1), workerStarted: true}
			require.NoError(t, v.persistJobsLocked())
			history := filepath.Join(root, "jobs.json")
			before, err := os.ReadFile(history)
			require.NoError(t, err)
			wantStep := 0
			if scenario != "absent" {
				writeQueueHistoryStep(t, job)
				wantStep = 1
			}
			if scenario == "damaged" {
				require.NoError(t, os.WriteFile(job.videoCheckpointPath(), []byte("incomplete"), 0600))
				code, _ := v.resumeVideo(job.ID)
				require.Equal(t, http.StatusConflict, code)
				require.Same(t, job, v.jobs[0])
				require.Empty(t, v.queue)
				after, err := os.ReadFile(history)
				require.NoError(t, err)
				require.Equal(t, before, after)
				writeQueueHistoryStep(t, job)
			}
			code, response := v.resumeVideo(job.ID)
			require.Equal(t, http.StatusAccepted, code, response)
			require.Len(t, v.queue, 1)
			next := <-v.queue
			defer next.cancel()
			require.Nil(t, next.checkpoint)
			require.Equal(t, wantStep, next.diskStep)
			require.Equal(t, wantStep, next.CheckpointStep)
			require.Equal(t, wantStep == 0, next.ResumeFromStart)
		})
	}
}

func TestMiniMaxAutomaticPauseClearsLiveProgress(t *testing.T) {
	for _, scenario := range []string{"shutdown", "restart"} {
		t.Run(scenario, func(t *testing.T) {
			job := pausedVideoFixture(t.TempDir(), "retry", "source")
			job.Status, job.Phase = "running", "sampling"
			job.Progress = imageProgress{VideoPercent: 37, VideoAttempt: 2, VideoETASeconds: 45,
				Current: 3, Total: 8, SamplingCurrent: 3, SamplingTotal: 8, Message: "sampling"}
			if scenario == "restart" {
				job.Status, job.Phase, job.ResumeFromStart = "interrupted", "interrupted", true
				job.discoverSavedStep()
			} else {
				job.finishVideoInterruption(true)
			}
			require.Equal(t, "paused", job.Status)
			require.Equal(t, "paused", job.Phase)
			require.True(t, job.canResumeVideo())
			require.Equal(t, imageProgress{VideoPercent: 37, VideoAttempt: 2}, job.Progress)
		})
	}
}
