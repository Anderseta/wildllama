package server

import (
	"maps"
	"time"
)

type imageJobTimings struct {
	QueueSeconds         float64            `json:"queue_seconds"`
	RunSeconds           float64            `json:"run_seconds"`
	VideoEngineSeconds   *float64           `json:"video_engine_seconds,omitempty"`
	TotalSeconds         float64            `json:"total_seconds"`
	FirstSamplingSeconds *float64           `json:"first_sampling_seconds,omitempty"`
	PhaseSeconds         map[string]float64 `json:"phase_seconds,omitempty"`
	PhaseStartedAt       *time.Time         `json:"phase_started_at,omitempty"`
	// UTC timestamps are for persistence and display. Keep the original
	// monotonic clock for elapsed time, including across system clock changes.
	runStarted time.Time
}

type imageJobMemory struct {
	PeakRSSBytes uint64 `json:"peak_rss_bytes,omitempty"`
}

// The service lock protects the active phase and its timestamps. Inactive
// phases accumulate across retries and batch images.
func (job *imageJob) trackImagePhase(phase string, now time.Time) {
	if job.Timings == nil || job.timingPhaseStarted.IsZero() {
		return
	}
	if (phase == "sampling" || phase == "generation") && job.Timings.FirstSamplingSeconds == nil {
		seconds := max(0, now.Sub(job.Timings.runStarted).Seconds())
		job.Timings.FirstSamplingSeconds = &seconds
	}
	// A runner completion describes the image. The job still publishes the
	// asset and can have more images or text restoration remaining.
	if phase == "completed" {
		phase = "publishing"
	}
	if phase == job.timingPhase {
		return
	}
	job.Timings.PhaseSeconds[job.timingPhase] += max(0, now.Sub(job.timingPhaseStarted).Seconds())
	job.timingPhase, job.timingPhaseStarted = phase, now
}

func (job *imageJob) imageTimingSnapshot(now time.Time) *imageJobTimings {
	if job.Timings == nil {
		return nil
	}
	result := *job.Timings
	result.PhaseSeconds = maps.Clone(result.PhaseSeconds)
	if result.VideoEngineSeconds != nil {
		value := *result.VideoEngineSeconds
		result.VideoEngineSeconds = &value
	}
	if result.FirstSamplingSeconds != nil {
		value := *result.FirstSamplingSeconds
		result.FirstSamplingSeconds = &value
	}
	if !job.timingPhaseStarted.IsZero() {
		started := job.timingPhaseStarted.UTC()
		result.PhaseStartedAt = &started
		result.RunSeconds = max(0, now.Sub(result.runStarted).Seconds())
		result.TotalSeconds = result.QueueSeconds + result.RunSeconds
		result.PhaseSeconds[job.timingPhase] += max(0, now.Sub(job.timingPhaseStarted).Seconds())
	}
	return &result
}

func (job *imageJob) startImageTiming(now time.Time) {
	queued := job.CreatedAt
	if job.RequeuedAt != nil {
		queued = *job.RequeuedAt
	}
	job.Timings = &imageJobTimings{
		runStarted:   now,
		QueueSeconds: max(0, now.Sub(queued).Seconds()),
		PhaseSeconds: make(map[string]float64),
	}
	if job.Video != nil {
		// A pause before the engine starts contributes zero seconds.
		job.Timings.VideoEngineSeconds = new(float64)
	}
	job.timingPhase, job.timingPhaseStarted = "preparing", now
}

func (job *imageJob) cumulativeVideoSeconds() float64 {
	if job.Timings == nil {
		return job.PriorVideoSeconds
	}
	if elapsed := job.Timings.VideoEngineSeconds; elapsed != nil {
		return job.PriorVideoSeconds + *elapsed
	}
	// Older saved jobs only tracked the whole worker lifetime.
	return job.PriorVideoSeconds + job.Timings.RunSeconds
}

func (job *imageJob) finishImageTiming(now time.Time) {
	finished := now.UTC()
	job.FinishedAt = &finished
	job.Timings = job.imageTimingSnapshot(now)
	if job.Timings != nil {
		job.Timings.PhaseStartedAt = nil
		job.Timings.runStarted = time.Time{}
	}
	job.timingPhase, job.timingPhaseStarted = "", time.Time{}
}
