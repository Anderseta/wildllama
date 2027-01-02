package server

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestMiniMaxGalleryStoryboardPublication(t *testing.T) {
	v, job, record := miniMaxGalleryJob(t)
	v.videoArchive = make(map[string]videoRecord)
	record.Details.WindowPrompts = []string{strings.Repeat("<rio>\n& ", 32<<10)}
	require.NoError(t, v.writeVideoRecordLocked(record))
	revision := v.videoRevision
	path := v.videoRecordPath(job.ID)
	saved, err := os.ReadFile(path)
	require.NoError(t, err)
	compact, err := json.Marshal(record)
	require.NoError(t, err)
	require.True(t, bytes.Equal(compact, saved))
	got, err := v.readVideo(job.ID)
	require.NoError(t, err)
	require.Equal(t, record, got)

	invalid := record
	invalid.Seed++
	invalid.Details = &videoDetails{CFG: math.NaN()}
	require.Error(t, v.writeVideoRecordLocked(invalid))
	require.Equal(t, revision, v.videoRevision)
	require.Equal(t, record.videoRecord, v.videoArchive[job.ID])
	after, err := os.ReadFile(path)
	require.NoError(t, err)
	require.Equal(t, saved, after)
	files, err := os.ReadDir(filepath.Dir(path))
	require.NoError(t, err)
	require.Len(t, files, 1)
}

func BenchmarkMiniMaxGalleryPublication(b *testing.B) {
	v := &imageService{root: b.TempDir()}
	record := storedVideo{
		videoRecord: videoRecord{ID: "clip", Path: filepath.Join(v.root, "clip", "video.webm")},
		Details:     &videoDetails{WindowPrompts: []string{strings.Repeat("river at dawn.  ", 16<<10)}},
	}
	path := v.videoRecordPath(record.ID)
	for _, tc := range []struct {
		name  string
		write func() error
	}{
		{"indented", func() error { return writeImageJSON(path, record) }},
		{"gallery", func() error { return v.writeVideoRecordLocked(record) }},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if err := tc.write(); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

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
