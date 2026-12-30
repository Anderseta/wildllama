package server

import (
	"os"
	"testing"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func miniMaxGalleryJob(t *testing.T) (*imageService, *imageJob, storedVideo) {
	t.Helper()
	v := &imageService{root: t.TempDir()}
	job := integrityClip(t, v, "story")
	p := defaultMiniMaxVideoProfile()
	p.Width, p.Height, p.Diffusion = 64, 64, "mini.gguf"
	p.Long = &imagegen.LongVideoOptions{Enabled: true, Method: "motion", Seconds: 3, Window: 39, Overlap: 22, Resume: true}
	p.WindowPrompts = []string{"partida", "viagem", "chegada"}
	job.Video, job.VideoWorkDir = &p.VideoOptions, v.root
	job.Generation.Profile = p.runtimeProfile("t2v")
	seed := int64(0)
	job.Generation.Profile.Seed = &seed
	job.VideoFile.Seed, job.VideoFile.Frames, job.VideoFile.FPS = seed, p.PublishedFrames(), p.FPS
	v.jobs = []*imageJob{job}
	record := storedVideo{videoRecord: *job.VideoFile}
	record.fromJob(job)
	return v, job, record
}

func TestMiniMaxGalleryRecoveryKeepsCheckpointOnMetadataConflict(t *testing.T) {
	for _, conflict := range []string{"storyboard", "timeline", "source", "model", "resolution", "prompt", "pending"} {
		t.Run(conflict, func(t *testing.T) {
			v, job, record := miniMaxGalleryJob(t)
			job.Status = "interrupted"
			if conflict != "pending" {
				job.VideoFile = nil
			}
			writeQueueHistoryStep(t, job)
			path := job.videoCheckpointPath()
			require.NoError(t, os.WriteFile(path+".voice", []byte("voice"), 0600))
			switch conflict {
			case "storyboard", "pending":
				record.Details.WindowPrompts[1] = "outro roteiro"
			case "timeline":
				record.Details.Timeline.Overlap = 5
			case "source":
				record.Details.ImportedFrames, record.Details.PrefixFrames = 44, 22
			case "model":
				record.Details.Model = "other.gguf"
			case "resolution":
				record.Details.Width *= 2
			case "prompt":
				record.Details.Prompt = "outro pedido"
			}
			require.NoError(t, v.writeVideoRecordLocked(record))
			v.preserveVideoDetails()
			job.discoverSavedStep()
			if conflict == "pending" {
				require.True(t, job.VideoRecordPending)
				require.NotEmpty(t, job.CheckpointError)
			} else {
				require.Nil(t, job.VideoFile)
				require.NotEmpty(t, job.PersistenceError)
				require.Equal(t, 1, job.resumableStep())
			}
			require.FileExists(t, path)
			require.FileExists(t, path+".voice")
		})
	}
}

func TestMiniMaxGalleryBackfillRequiresMatchingPublication(t *testing.T) {
	for _, state := range []string{"matching", "replaced", "damaged"} {
		t.Run(state, func(t *testing.T) {
			v, job, record := miniMaxGalleryJob(t)
			record.Details = nil
			switch state {
			case "replaced":
				record.Created = record.Created.Add(1)
			case "damaged":
				require.NoError(t, os.WriteFile(record.Path, []byte("short"), 0600))
			}
			require.NoError(t, v.writeVideoRecordLocked(record))
			v.preserveVideoDetails()
			got, err := v.readVideo(job.ID)
			require.NoError(t, err)
			if state == "matching" {
				require.Empty(t, job.PersistenceError)
				require.NotNil(t, got.Details)
				require.Equal(t, job.Video.WindowPrompts, got.Details.WindowPrompts)
				require.Equal(t, job.Video.Long, got.Details.Timeline)
			} else {
				require.NotEmpty(t, job.PersistenceError)
				require.Equal(t, record, got)
			}
		})
	}
}
