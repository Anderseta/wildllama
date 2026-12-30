package server

import (
	"testing"
	"time"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestVideoResumeTimeCountsOnlyRunner(t *testing.T) {
	start := time.Now()
	job := &imageJob{CreatedAt: start, Video: &imagegen.VideoOptions{}, PriorVideoSeconds: 11}
	job.startImageTiming(start)
	require.Equal(t, 11.0, job.cumulativeVideoSeconds())
	*job.Timings.VideoEngineSeconds = 6
	job.finishImageTiming(start.Add(90 * time.Second))
	snapshot := job.imageTimingSnapshot(start.Add(95 * time.Second))
	*snapshot.VideoEngineSeconds = 0
	require.Equal(t, 17.0, job.cumulativeVideoSeconds())
	require.Equal(t, 90.0, job.Timings.RunSeconds)
	job.Timings.VideoEngineSeconds = nil
	require.Equal(t, 101.0, job.cumulativeVideoSeconds(), "legacy job")
	job.Timings = nil
	require.Equal(t, 11.0, job.cumulativeVideoSeconds(), "paused before start")
}

func TestImageJobElapsedTimeIndependentOfWallTimestamp(t *testing.T) {
	start := time.Now()
	adjusted := start.UTC().Add(time.Minute)
	job := &imageJob{CreatedAt: start, StartedAt: &adjusted}
	job.startImageTiming(start)
	job.trackImagePhase("generation", start.Add(40*time.Millisecond))
	active := job.imageTimingSnapshot(start.Add(100 * time.Millisecond))
	require.Equal(t, 0.04, *active.FirstSamplingSeconds)
	require.Equal(t, 0.1, active.RunSeconds)
	require.NotNil(t, active.PhaseStartedAt)
	job.finishImageTiming(start.Add(150 * time.Millisecond))
	require.Equal(t, 0.15, job.Timings.RunSeconds)
	require.Equal(t, adjusted, *job.StartedAt)
	require.Equal(t, start.Add(150*time.Millisecond).UTC(), *job.FinishedAt)
	require.Nil(t, job.Timings.PhaseStartedAt)
}

func TestImageJobTimingsAccumulateAcrossImagesAndFreezeAtCompletion(t *testing.T) {
	created := time.Unix(100, 0)
	at := func(seconds int) time.Time { return created.Add(time.Duration(seconds) * time.Second) }
	started := at(3)
	job := &imageJob{CreatedAt: created, StartedAt: &started}
	job.startImageTiming(started)
	job.trackImagePhase("loading", at(5))
	job.trackImagePhase("sampling", at(8))
	job.trackImagePhase("sampling", at(9))
	job.trackImagePhase("decoding", at(11))
	job.trackImagePhase("completed", at(12))
	job.trackImagePhase("loading", at(13))
	job.trackImagePhase("sampling", at(15))

	live := job.imageTimingSnapshot(at(18))
	require.Equal(t, float64(3), live.QueueSeconds)
	require.Equal(t, float64(15), live.RunSeconds)
	require.Equal(t, float64(18), live.TotalSeconds)
	require.Equal(t, float64(5), *live.FirstSamplingSeconds)
	require.Equal(t, map[string]float64{"preparing": 2, "loading": 5, "sampling": 6, "decoding": 1, "publishing": 1}, live.PhaseSeconds)
	live.PhaseSeconds["sampling"] = 99
	*live.FirstSamplingSeconds = 99

	job.trackImagePhase("restoring_text", at(19))
	job.finishImageTiming(at(24))
	completed := job.imageTimingSnapshot(at(100))
	require.Equal(t, float64(24), completed.TotalSeconds)
	require.Equal(t, float64(5), *completed.FirstSamplingSeconds)
	require.Equal(t, map[string]float64{"preparing": 2, "loading": 5, "sampling": 7, "decoding": 1, "publishing": 1, "restoring_text": 5}, completed.PhaseSeconds)
}

func TestImageJobSnapshotsDetachPeakMemory(t *testing.T) {
	service := &imageService{}
	job := &imageJob{}
	service.updateImageProgress(job, imagegen.Progress{Phase: "loading", PeakRSSBytes: 2048})
	snapshot := cloneImageJobLocked(job)
	service.updateImageProgress(job, imagegen.Progress{Phase: "sampling", PeakRSSBytes: 4096})
	service.updateImageProgress(job, imagegen.Progress{Phase: "decoding", PeakRSSBytes: 1024})
	require.Equal(t, uint64(2048), snapshot.Memory.PeakRSSBytes)
	require.Equal(t, uint64(4096), job.Memory.PeakRSSBytes)
}
