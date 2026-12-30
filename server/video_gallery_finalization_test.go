package server

import (
	"math"
	"os"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestMiniMaxGalleryFinalizationChecksPublicationBeforeDroppingCheckpoint(t *testing.T) {
	for _, state := range []string{"matching", "legacy", "storyboard", "frames", "fps"} {
		t.Run(state, func(t *testing.T) {
			v, job, record := miniMaxGalleryJob(t)
			writeQueueHistoryStep(t, job)
			path := job.videoCheckpointPath()
			require.NoError(t, os.WriteFile(path+".voice", []byte("sample"), 0600))
			switch state {
			case "legacy":
				record.Details = nil
				record.Frames, record.FPS = 0, 0
			case "storyboard":
				record.Details.WindowPrompts[1] = "outro roteiro"
			case "frames":
				record.Frames++
			case "fps":
				record.FPS++
			}
			require.NoError(t, v.writeVideoRecordLocked(record))

			// Force the timing refresh to fail on every OS without locking
			// the earlier record against reads.
			job.Timings = &imageJobTimings{RunSeconds: math.NaN()}
			v.finalizeVideoRecordLocked(job)
			job.discoverSavedStep()
			if state == "matching" || state == "legacy" {
				require.False(t, job.VideoRecordPending)
				require.Empty(t, job.CheckpointError)
				require.NoFileExists(t, path)
				require.NoFileExists(t, path+".voice")
				return
			}
			require.True(t, job.VideoRecordPending)
			require.NotEmpty(t, job.CheckpointError)
			require.FileExists(t, path)
			require.FileExists(t, path+".voice")
		})
	}
}

func TestMiniMaxGalleryRecoveryChecksSamplingAndInput(t *testing.T) {
	for _, conflict := range []string{"cfg", "sampler", "scheduler", "windows", "frame"} {
		t.Run(conflict, func(t *testing.T) {
			v, job, record := miniMaxGalleryJob(t)
			job.Status, job.VideoFile = "interrupted", nil
			writeQueueHistoryStep(t, job)
			switch conflict {
			case "cfg":
				record.Details.CFG++
			case "sampler":
				record.Details.Sampler = "euler_a"
			case "scheduler":
				record.Details.Scheduler = "beta"
			case "windows":
				record.Details.Windows++
			case "frame":
				job.ParentAssetID, record.FrameAssetID = "original", "other"
			}
			require.NoError(t, v.writeVideoRecordLocked(record))
			v.preserveVideoDetails()
			job.discoverSavedStep()
			require.Nil(t, job.VideoFile)
			require.NotEmpty(t, job.PersistenceError)
			require.Equal(t, 1, job.resumableStep())
		})
	}
}
