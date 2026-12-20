package server

import "time"

// cloneImageJobLocked detaches every public mutable reference. Network writes
// can then run without holding the service mutex or racing live progress.
func cloneImageJobLocked(job *imageJob) *imageJob {
	copy := *job
	if job.Video != nil {
		video := *job.Video
		video.WindowPrompts = append([]string(nil), job.Video.WindowPrompts...)
		if video.Long != nil {
			long := *video.Long
			video.Long = &long
		}
		copy.Video = &video
	}
	copy.voiceReference = nil
	copy.projection = nil
	copy.CanProject = job.projection != nil && job.Status == "running" && !job.pauseRequested && job.VideoFile == nil
	copy.VoiceDigest = ""
	copy.CanPause = (job.Status == "running" || job.Status == "queued") && job.videoCheckpointPath() != "" && !job.pauseRequested && job.VideoFile == nil
	if job.pauseRequested && !imageTerminal(job.Status) {
		copy.Phase = "pausing"
	}
	copy.ResumeStep = job.resumableStep()
	if job.Video.LongResume() {
		copy.CheckpointStep = job.diskStep
	}
	copy.Results = append([]imageAsset(nil), job.Results...)
	copy.DeletedAssetIDs = append([]string(nil), job.DeletedAssetIDs...)
	copy.RestoreErrors = append([]string(nil), job.RestoreErrors...)
	copy.Timings = job.imageTimingSnapshot(time.Now())
	if job.Memory != nil {
		value := *job.Memory
		copy.Memory = &value
	}
	if job.Result != nil {
		value := *job.Result
		copy.Result = &value
	}
	if job.Generation != nil {
		value := *job.Generation
		value.items = nil
		value.Profile = cloneImageProfile(value.Profile)
		value.ReferenceAssetIDs = append([]string(nil), value.ReferenceAssetIDs...)
		value.ReferenceFocus = append(value.ReferenceFocus[:0:0], value.ReferenceFocus...)
		copy.Generation = &value
	}
	copy.cancel, copy.ctx = nil, nil
	return &copy
}
