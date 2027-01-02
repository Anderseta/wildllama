package server

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"runtime/debug"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
	"github.com/ollama/ollama/internal/cudaload"
	"github.com/ollama/ollama/internal/filesnapshot"
)

type imageAssetRecord struct {
	imageAsset
	OutputRoot        string                   `json:"output_root"`
	Bytes             int64                    `json:"bytes,omitempty"`
	ModifiedNS        int64                    `json:"modified_ns,omitempty"`
	ContentSHA256     string                   `json:"content_sha256,omitempty"`
	Input             bool                     `json:"input,omitempty"`
	VideoFrame        bool                     `json:"video_frame,omitempty"`
	UploadFingerprint string                   `json:"upload_fingerprint,omitempty"`
	ReferenceAssetIDs []string                 `json:"reference_asset_ids,omitempty"`
	DeletionCompleted bool                     `json:"deletion_completed,omitempty"`
	DeletionBatch     string                   `json:"deletion_batch,omitempty"`
	Generation        *imageGenerationMetadata `json:"generation,omitempty"`
}

func (v *imageService) persistJobsLocked() error {
	if v.jobHistoryError != nil {
		return v.jobHistoryError
	}
	if v.assetOwnersDirty {
		if err := v.persistImageAssetsLocked(v.assets, nil); err != nil {
			return err
		}
		v.assetOwnersDirty = false
	}
	jobs := v.retainedJobsLocked()
	// Every write commits all retained jobs, even when another request
	// triggered it. Repair only the exact, isolated history error.
	var repaired []*imageJob
	for _, j := range jobs {
		if j.historyWriteError != "" && j.historyWriteError == j.PersistenceError {
			repaired = append(repaired, j)
			j.PersistenceError = ""
		}
	}
	if err := writeMediaJobs(filepath.Join(v.root, "jobs.json"), jobs); err != nil {
		for _, j := range repaired {
			j.PersistenceError = j.historyWriteError
		}
		return err
	}
	v.jobs = jobs
	for _, job := range jobs {
		job.historyPending = false
		job.historyWriteError = ""
	}
	for _, j := range repaired {
		if imageTerminal(j.Status) && !j.canResumeVideo() && !j.VideoRecordPending {
			v.releaseFinishedVideoInputsLocked(j)
		}
	}
	return nil
}

func (job *imageJob) keepJobHistory() bool {
	return job.canResumeVideo() || job.VideoRecordPending || job.historyPending ||
		job.recoveryReadError != nil || job.pendingVideoCleanup()
}

// Counting resumable videos against the history limit could immediately
// discard a new result and its request ID before the next client poll.
func (v *imageService) retainedJobsLocked() []*imageJob {
	remove := len(v.jobs) - 200
	if v.recoveringJobs || remove <= 0 {
		return v.jobs
	}
	for _, job := range v.jobs {
		if job.keepJobHistory() {
			remove--
			if remove == 0 {
				return v.jobs
			}
		}
	}
	// A long video or a resumed job can finish after hundreds of later
	// submissions. Evict by completion time, keeping API pagination order.
	candidates := make([]int, 0, len(v.jobs))
	for i, job := range v.jobs {
		if imageTerminal(job.Status) && !job.executing && !job.keepJobHistory() {
			candidates = append(candidates, i)
		}
	}
	if len(candidates) == 0 {
		return v.jobs
	}
	finished := func(i int) time.Time {
		job := v.jobs[i]
		if job.FinishedAt != nil {
			return *job.FinishedAt
		}
		return job.CreatedAt
	}
	slices.SortStableFunc(candidates, func(a, b int) int { return finished(a).Compare(finished(b)) })
	drop := candidates[:min(remove, len(candidates))]
	slices.Sort(drop)
	kept := make([]*imageJob, 0, len(v.jobs)-len(drop))
	for i, job := range v.jobs {
		if len(drop) > 0 && i == drop[0] {
			drop = drop[1:]
			continue
		}
		kept = append(kept, job)
	}
	return kept
}

func (v *imageService) update(job *imageJob, phase, message string, current, total int64) {
	v.recordProgress(job, imagegen.Progress{Phase: phase, Message: message}, current, total)
}

func (v *imageService) updateImageProgress(job *imageJob, report imagegen.Progress) {
	v.recordProgress(job, report, int64(report.Current), int64(report.Total))
}

func (v *imageService) recordProgress(job *imageJob, report imagegen.Progress, current, total int64) {
	phase, message, peakRSSBytes := report.Phase, report.Message, report.PeakRSSBytes
	v.mu.Lock()
	defer v.mu.Unlock()
	if peakRSSBytes > 0 {
		if job.Memory == nil {
			job.Memory = &imageJobMemory{}
		}
		job.Memory.PeakRSSBytes = max(job.Memory.PeakRSSBytes, peakRSSBytes)
	}
	if job.Phase == "cancelling" || job.pauseRequested {
		return
	}
	job.trackImagePhase(phase, time.Now())
	job.Phase = phase
	previous := job.Progress
	if report.BatchIndex > 0 && report.BatchIndex != previous.BatchIndex {
		previous.BatchIndex = report.BatchIndex
		previous.SamplingCurrent, previous.SamplingTotal = 0, 0
	}
	if job.Kind == "video" && (phase == "ram_offload" || phase == "cpu_fallback" || phase == "gpu_memory_limit" || phase == "ram_memory_limit") {
		job.VideoMemoryIssue = message
		if previous.VideoAttempt > 0 && previous.Message != "" {
			job.VideoMemoryIssue += " Última etapa observada: " + previous.Message + "."
		}
	}
	job.Progress = imageProgress{Current: current, Total: total, Message: message, BatchIndex: previous.BatchIndex, BatchCount: previous.BatchCount,
		SamplingCurrent: previous.SamplingCurrent, SamplingTotal: previous.SamplingTotal, VideoPercent: max(previous.VideoPercent, report.VideoPercent), VideoETASeconds: report.VideoETASeconds, VideoAttempt: max(previous.VideoAttempt, report.VideoAttempt)}
	if phase == "starting" {
		job.Progress.SamplingCurrent, job.Progress.SamplingTotal = 0, 0
	} else if phase == "sampling" && total > 0 && current >= 0 && current <= total {
		job.Progress.SamplingCurrent, job.Progress.SamplingTotal = current, total
	}
	backendChanged := false
	if phase == "ram_offload" || phase == "cpu_fallback" || report.VideoHostWeights {
		backendChanged = !job.RAMOffload
		job.RAMOffload = true
	}
	if phase == "cpu_fallback" && job.ComputeBackend != "cpu" {
		job.ComputeBackend = "cpu"
		backendChanged = true
	}
	if backendChanged {
		v.persistImageJobStateLocked(job)
	}
	// Byte/step progress is live; persisted running/terminal states avoid disk churn.
}

func (v *imageService) setImageComputeBackend(job *imageJob, cpu bool) {
	backend := "cuda0"
	if cpu {
		backend = "cpu"
	}
	v.mu.Lock()
	defer v.mu.Unlock()
	if job.ComputeBackend != backend || job.RAMOffload != cpu {
		job.ComputeBackend = backend
		job.RAMOffload = cpu
		// Persist a backend transition once, rather than writing every step.
		v.persistImageJobStateLocked(job)
	}
}

func (v *imageService) enqueue(job *imageJob) (*imageJob, error) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.closed {
		return nil, errors.New("image service is shutting down")
	}
	if err := v.checkImageSessionLocked(job.SessionID, job.RequestID); err != nil {
		return nil, err
	}
	if job.Kind == "generate" || job.Kind == "video" {
		for _, id := range imageJobReferences(job) {
			if _, exists := v.liveImageAssetLocked(id); !exists {
				return nil, errors.New("reference image is no longer available")
			}
		}
	}
	if job.RequestID != "" {
		if !imageSafeID(job.RequestID) {
			return nil, errors.New("invalid image request_id")
		}
		if expires := v.cancelledRequests[job.RequestID]; !isVideoJob(job) && expires.After(time.Now()) {
			return nil, errors.New("this image request was cancelled before submission completed")
		}
		for _, existing := range v.jobs {
			if existing.RequestID == job.RequestID {
				if existing.Fingerprint != job.Fingerprint {
					return nil, errors.New("request_id already belongs to a different image request")
				}
				return existing, nil
			}
		}
	}
	if job.Kind == "video_install" {
		for _, existing := range v.jobs {
			if existing.Kind == job.Kind && existing.ModelID == job.ModelID && existing.Config.ModelsDir == job.Config.ModelsDir && !imageTerminal(existing.Status) {
				return existing, nil
			}
		}
	}
	if job.Config.Version != 0 && job.Config.Revision != v.config.Revision {
		return nil, errImageConfigChanged
	}
	transfer := imageTransferJob(job)
	queue := v.queue
	if transfer {
		if v.transferQueue == nil {
			v.transferQueue = make(chan *imageJob, 16)
		}
		queue = v.transferQueue
	}
	if len(queue) >= cap(queue) {
		v.compactImageQueueLocked()
		if len(queue) >= cap(queue) {
			return nil, errImageGPUQueueFull
		}
	}
	job.ID = newImageID()
	job.Status = "queued"
	job.Phase = "queued"
	job.ComputeBackend = ""
	job.RAMOffload = false
	job.CreatedAt = time.Now().UTC()
	job.ctx, job.cancel = context.WithCancel(v.ctx)
	job.ctx = imagegen.WithDiskReserve(job.ctx, job.Config.MinFreeDiskMiB)
	if job.Kind == "generate" && job.SessionID != "" {
		if err := v.recordImageDirectoryLocked(job); err != nil {
			job.cancel()
			return nil, err
		}
	}
	previous := v.jobs
	v.jobs = append(v.jobs, job)
	if err := v.persistJobsLocked(); err != nil {
		v.jobs = previous
		job.cancel()
		return nil, err
	}
	if transfer && !v.transferStarted {
		v.transferStarted = true
		v.workers.Add(1)
		go func() { defer v.workers.Done(); v.workQueue(true) }()
	} else if !transfer && !v.workerStarted {
		v.workerStarted = true
		v.workers.Add(1)
		go func() { defer v.workers.Done(); v.work() }()
	}
	queue <- job
	v.notifyImageQueueForLocked(transfer)
	return job, nil
}

func (v *imageService) notifyImageQueueLocked() {
	v.notifyImageQueueForLocked(false)
}

func imageTransferJob(job *imageJob) bool {
	return job.Kind == "video_install" || job.Kind == "install" || job.Kind == "import" || job.Kind == "install_lora"
}

func (v *imageService) notifyImageQueueForLocked(transfer bool) {
	changed := &v.queueChanged
	if transfer {
		changed = &v.transferChanged
	}
	if *changed == nil {
		*changed = make(chan struct{}, 1)
	}
	select {
	case *changed <- struct{}{}:
	default:
	}
}

func (v *imageService) nextImageJobFor(transfer bool) (*imageJob, bool) {
	v.mu.Lock()
	for {
		queue, changed := v.queue, v.queueChanged
		if transfer {
			queue, changed = v.transferQueue, v.transferChanged
		}
		select {
		case job, open := <-queue:
			v.mu.Unlock()
			return job, open
		default:
			v.mu.Unlock()
			<-changed
			v.mu.Lock()
		}
	}
}

func (v *imageService) compactImageQueueLocked() {
	if v.closed {
		return
	}
	// Dequeue uses the same mutex, so temporarily draining the channel cannot
	// let the worker take a later request ahead of an earlier survivor.
	for _, queue := range []chan *imageJob{v.queue, v.transferQueue} {
		count := len(queue)
		kept := make([]*imageJob, 0, count)
		for range count {
			job := <-queue
			if !imageTerminal(job.Status) {
				kept = append(kept, job)
			}
		}
		for _, job := range kept {
			queue <- job
		}
	}
}

func (v *imageService) work() {
	v.workQueue(false)
}

func (v *imageService) workQueue(transfer bool) {
	for {
		job, open := v.nextImageJobFor(transfer)
		if !open {
			return
		}
		v.mu.Lock()
		if imageTerminal(job.Status) {
			v.mu.Unlock()
			continue
		}
		closed := v.closed
		if job.ctx.Err() != nil || closed {
			now := time.Now().UTC()
			job.finishVideoInterruption(closed)
			job.FinishedAt = &now
			v.persistImageJobStateLocked(job)
			v.mu.Unlock()
			continue
		}
		begin := time.Now()
		started := begin.UTC()
		job.StartedAt = &started
		job.Status = "running"
		job.executing = true
		if job.Kind == "generate" || job.Kind == "video" {
			job.startImageTiming(begin)
		}
		if err := v.persistJobsLocked(); err != nil {
			job.executing = false
			job.Status, job.Phase = "failed", "failed"
			job.finishImageTiming(time.Now())
			job.Error = "Cannot durably start image task: " + err.Error()
			v.persistImageJobStateLocked(job)
			job.cancel()
			v.mu.Unlock()
			continue
		}
		v.mu.Unlock()
		var err error
		if job.Kind == "video_install" {
			err = v.installVideoPackage(job)
		} else if job.Kind == "install_lora" {
			err = v.installLoRA(job)
		} else if job.Kind == "import" {
			err = v.copyLocal(job)
		} else if job.Kind == "install" {
			err = v.install(job)
		} else {
			err = v.generate(job)
		}
		v.mu.Lock()
		job.executing = false
		if job.TextRestoreDeferred && job.Status == "completed" {
			// Full successful delivery was committed while holding the lease.
			// A later cancellation cannot undo saved output or require a reload.
			job.cancel()
			job.releaseWorkBuffers()
			v.mu.Unlock()
			continue
		}
		job.finishImageTiming(time.Now())
		switch {
		case job.VideoFile != nil && job.ctx.Err() != nil:
			job.Status, job.Phase = "completed", "completed"
			err = nil
		case job.ctx.Err() != nil:
			job.finishVideoInterruption(v.closed)
			if job.Status == "paused" {
				err = nil
			}
		case err != nil:
			job.Status = "failed"
			job.Phase = "failed"
		default:
			job.Status = "completed"
			job.Phase = "completed"
		}
		if err != nil {
			job.Error = err.Error()
		}
		if job.VideoFile != nil {
			v.finalizeVideoRecordLocked(job)
		}
		job.cancel()
		v.persistImageJobStateLocked(job)
		v.mu.Unlock()
	}
}

func (v *imageService) install(job *imageJob) error {
	bundle, err := imagegen.Install(job.ctx, job.Config.ModelsDir, job.RecipeID, job.IncludeVision, func(progress imagegen.DownloadProgress) {
		v.updateDownload(job, progress)
	})
	if err != nil {
		return err
	}
	return v.recordBundle(bundle)
}

func (v *imageService) updateDownload(job *imageJob, progress imagegen.DownloadProgress) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if job.Phase == "cancelling" {
		return
	}
	job.Phase = progress.Phase
	job.Progress = imageProgress{Current: progress.Completed, Total: progress.Total, Message: progress.Message,
		Role: progress.Role, Filename: progress.Filename, FileIndex: progress.FileIndex, FileCount: progress.FileCount}
}

func (v *imageService) recordBundle(bundle imagegen.Bundle) error {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.configLoadFailed {
		return errors.New(v.configError)
	}
	// Only the deletion itself may publish the revision in its receipt.
	if err := v.recoverImageLibraryDeletionLocked(); err != nil {
		return fmt.Errorf("resolve the pending image library change before saving: %w", err)
	}
	next := cloneImageConfig(v.config)
	matched := false
	for i := range next.Profiles {
		profile := &next.Profiles[i]
		if profile.ModelID != bundle.ID {
			continue
		}
		matched = true
		if profile.DiffusionModel == "" {
			profile.DiffusionModel = bundle.Profile.DiffusionModel
		}
		if profile.TextEncoder == "" {
			profile.TextEncoder = bundle.Profile.TextEncoder
		}
		if profile.VAE == "" {
			profile.VAE = bundle.Profile.VAE
		}
		if profile.VisionEncoder == "" {
			profile.VisionEncoder = bundle.Profile.VisionEncoder
		}
		if profile.Tokenizer == "" {
			profile.Tokenizer = bundle.Profile.Tokenizer
		}
	}
	if !matched {
		profile := imageProfile{Profile: bundle.Profile, Name: bundle.Name}
		if bundle.RecipeID == imagegen.MOSSRecipeID {
			profile.ExecutionMode = "exclusive"
		}
		profile.LoRAs = append([]imagegen.LoRA(nil), bundle.Profile.LoRAs...)
		for _, existing := range next.Profiles {
			if existing.ID == profile.ID {
				profile.ID = "image-" + newImageID()
				break
			}
		}
		next.Profiles = append(next.Profiles, profile)
	}
	if err := validateImageConfig(next); err != nil {
		return err
	}
	next.Revision++
	if err := writeImageJSON(filepath.Join(v.root, "config.json"), next); err != nil {
		return err
	}
	v.config = next
	return nil
}

func (v *imageService) generate(job *imageJob) (runErr error) {
	// A blocked gallery can retain the job until restart. Release verified
	// disk-backed slots on that path too, keeping the recovery files intact.
	// On a text restore, do it once before the large reload instead.
	checkpointChecked := false
	if job.Kind == "video" {
		defer func() {
			if !checkpointChecked && (job.VideoFile == nil || job.VideoRecordPending) {
				v.releaseSavedVideoCheckpoint(job)
			}
		}()
	}
	request := job.Request
	generation, err := imageGenerationFor(request, job.Profile)
	if err != nil {
		return err
	}
	if err := v.resolveImageGenerationDimensions(generation); err != nil {
		return err
	}
	profile := generation.Profile.Profile
	seed, err := imageBatchSeed(request, generation.Profile, generation.Count)
	if err != nil {
		return err
	}
	input := imagegen.Request{Video: job.Video, Inpaint: request.Inpaint, Prompt: generation.Prompt, NegativePrompt: generation.NegativePrompt, Width: profile.Width, Height: profile.Height, Seed: seed}
	var historyInfo os.FileInfo
	if job.Video != nil && job.Video.History != nil {
		// A queued job may start long after admission. Check the prepared clip
		// again before changing the resident text model or allocating a runner.
		src, err := v.openVideoSource(job.Video.History.ID, false)
		if err != nil {
			return err
		}
		src.file.Close()
		meta := src.meta
		if meta.Width != profile.Width || meta.Height != profile.Height || meta.Frames != job.Video.History.Frames {
			return errors.New("O vídeo preparado não corresponde à referência original.")
		}
		input.HistoryFile = v.sourcePath(job.Video.History.ID)
		input.HistorySilent = src.syntheticAudio
		historyInfo = src.info
		input.VideoHistoryCache = &v.videoHistoryCache
	}
	budgetCtx := imagegen.WithDiskReserve(job.ctx, job.Config.MinFreeDiskMiB)
	// History staging depends on the loaded checkpoint and runtime capabilities.
	// Check resumed clips below, still before suspending any resident model.
	deferredSpaceCheck := job.isResume && input.Video != nil && input.Video.History != nil
	if !deferredSpaceCheck {
		if err := imagegen.CheckGenerationSpace(budgetCtx, job.Config.OutputDir, job.Config.WorkDir, profile, input); err != nil {
			return err
		}
	}
	input.VoiceReference = job.voiceReference
	input.ReferenceFocus = generation.ReferenceFocus
	refs := generation.ReferenceAssetIDs
	parent := request.ParentAssetID
	if parent == "" && len(refs) > 0 {
		parent = refs[0]
	}
	if parent != "" {
		v.mu.Lock()
		_, exists := v.liveImageAssetLocked(parent)
		v.mu.Unlock()
		if !exists {
			return errors.New("parent image is not a registered image asset")
		}
	}
	for _, id := range refs {
		v.mu.Lock()
		asset, ok := v.liveImageAssetLocked(id)
		v.mu.Unlock()
		if !ok {
			return errors.New("reference image is not a registered image asset")
		}
		file, err := openImageAsset(asset)
		if err != nil {
			return err
		}
		file.Close()
		input.ReferenceImages = append(input.ReferenceImages, filepath.Join(asset.OutputRoot, asset.relativePath()))
	}
	// Continuations depend on the selected runner's history layout. Validate
	// them once we know it, still before suspending any resident model.
	if input.Video == nil || input.Video.History == nil {
		if err := imagegen.ValidateRequest(profile, input); err != nil {
			return err
		}
	}
	v.mu.Lock()
	job.Generation = generation
	job.ParentAssetID = parent
	job.Progress.BatchCount = generation.Count
	v.mu.Unlock()
	mode := request.ExecutionMode
	if mode == "" {
		mode = job.Profile.ExecutionMode
	}
	if mode == "" {
		mode = job.Config.ExecutionMode
	}
	if mode == "auto" {
		mode = "exclusive"
	}
	if !validImageMode(mode, false) {
		return errors.New("invalid image execution mode")
	}
	// A chat series owns one GPU turn from the first prompt to the last saved image.
	chatSeries := job.SessionID != "" && job.Video == nil && generation.Count > 1
	if chatSeries {
		mode = "exclusive"
	}
	if mode == "simultaneous" && profile.MaxVRAMMiB <= 0 {
		return errors.New("simultaneous mode requires a positive image VRAM fitting target")
	}
	// Recheck the runtime after queueing, before disrupting resident text. This
	// performs no subprocess launch or tensor load, and closes on every path.
	probeDevice := v.deviceProbe(job.ctx)
	engine, err := v.openEngine(job.ctx, job.Config.Config, probeDevice)
	if err != nil {
		return err
	}
	var release func()
	var saved []imageTextState
	var beforeImageFree uint64
	imageStarted, activeOwned := false, false
	// Always close the image process before releasing the GPU lease.
	defer func() {
		if release != nil {
			defer release()
		}
		if closeErr := engine.Close(); closeErr != nil && runErr == nil {
			runErr = closeErr
		}
		// Video drafts choose whether to warm text again. Retain the choice
		// across a checkpoint resume, even when the global image setting changes.
		restoreText := job.Config.RestoreTextModels
		if job.Kind == "video" && job.VideoRestoreText != nil {
			restoreText = *job.VideoRestoreText
		}
		needsRestore := false
		for _, state := range saved {
			if state.duration != 0 {
				needsRestore = true
				break
			}
		}
		v.mu.Lock()
		if activeOwned {
			v.active = nil
		}
		shuttingDown := v.closed
		restoreDeferred := false
		if restoreText && needsRestore && !shuttingDown && request.DeferTextRestore && runErr == nil && job.ctx.Err() == nil && len(job.Results) == generation.Count {
			oldStatus, oldPhase, oldFinished := job.Status, job.Phase, job.FinishedAt
			oldTimings, oldTimingPhase, oldTimingPhaseStarted := job.Timings, job.timingPhase, job.timingPhaseStarted
			job.Status, job.Phase = "completed", "completed"
			job.finishImageTiming(time.Now())
			job.TextRestoreDeferred = true
			if err := v.persistJobsLocked(); err != nil {
				job.Status, job.Phase, job.FinishedAt = oldStatus, oldPhase, oldFinished
				job.Timings, job.timingPhase, job.timingPhaseStarted = oldTimings, oldTimingPhase, oldTimingPhaseStarted
				job.TextRestoreDeferred = false
				runErr = errors.Join(runErr, fmt.Errorf("images saved but deferred completion could not be persisted: %w", err))
			} else {
				restoreDeferred = true
			}
		}
		v.mu.Unlock()
		restoreParent := v.ctx
		if (job.Kind == "generate" && job.SessionID != "") || job.Kind == "video" {
			// Bind cancellation before Restore starts. A stop arriving while
			// a large text runner is loading must also release the GPU lease.
			restoreParent = job.ctx
		}
		if restoreText && needsRestore && !shuttingDown && !restoreDeferred && restoreParent.Err() == nil {
			v.update(job, "restoring_text", "Restoring previously resident text models and profiles", 0, 0)
			// A failed window may still have a verified recovery point.
			if job.Video.LongResume() {
				checkpointChecked = true
				v.releaseSavedVideoCheckpoint(job)
			}
			cleanup, cancel := context.WithTimeout(restoreParent, 10*time.Minute)
			defer cancel()
			if imageStarted && beforeImageFree > 0 {
				v.update(job, "restoring_text", "Waiting briefly for released image memory before restoring text", 0, 0)
				// Driver accounting can lag behind process exit. This is a short
				// best-effort wait, not a new quota: other programs may consume
				// memory, and the normal scheduler still gets to attempt restore.
				_ = v.waitForImageMemoryRecovery(cleanup, beforeImageFree)
			}
			if restoreParent.Err() != nil {
				return
			}
			v.update(job, "restoring_text", "Restoring previously resident text models and profiles", 0, 0)
			failures := v.text.Restore(cleanup, saved)
			if restoreParent.Err() != nil {
				return
			}
			v.mu.Lock()
			job.RestoreErrors = failures
			v.mu.Unlock()
		}
	}()
	status := mediaStatus(job.ctx, engine)
	if err := job.ctx.Err(); err != nil {
		return err
	}
	if len(generation.items) > 1 && !(status.ImageSeriesSupported && status.ImagePromptSeriesSupported) {
		return errors.New("image runtime does not support distinct prompts in a series")
	}
	if !status.Ready {
		return fmt.Errorf("image runtime is not ready: %s", status.Error)
	}
	if input.Video != nil && input.Video.History != nil {
		if err := status.ValidateRequest(profile, input); err != nil {
			return err
		}
	}
	// The image plugin and text plugin may target different GPU generations.
	// Check before releasing text or creating a video checkpoint.
	cpuReason := imageCUDAIncompatibility(probeDevice, status)
	if err := job.ctx.Err(); err != nil {
		return err
	}
	if cpuReason != "" {
		if !profile.OffloadToCPU {
			return fmt.Errorf("%s Instale um motor de mídia compatível ou use um perfil que permita execução na CPU.", cpuReason)
		}
		if job.Video.CPUFallbackError() != nil {
			switch job.Video.AttentionBackend {
			case imagegen.MiniMaxAttentionSage, imagegen.WanAttentionSageFP8:
				return fmt.Errorf("%s SageAttention exige CUDA. Selecione outra atenção e permita a execução na CPU.", cpuReason)
			}
			return fmt.Errorf("%s Para continuar sem CUDA, habilite a tentativa na CPU nas opções de vídeo.", cpuReason)
		}
	}
	if err := status.ValidateCapabilities(profile, input); err != nil {
		return err
	}
	v.mu.Lock()
	job.EffectiveMode = mode
	v.mu.Unlock()
	v.update(job, "waiting_for_text", "Waiting for active text and RAG requests to finish", 0, 0)
	transition, stopWait := context.WithTimeout(job.ctx, 10*time.Minute)
	release, err = v.gate.exclusive(transition, job.ID)
	stopWait()
	if err != nil {
		return err
	}
	// A lease can take minutes to acquire. Keep disk-backed motion slots
	// and the live preview unallocated until chat/RAG has drained. Validate
	// the checkpoint and the current scratch budget before unloading text.
	if job.Video != nil {
		if historyInfo != nil {
			if current, err := os.Lstat(input.HistoryFile); err != nil || !filesnapshot.Same(historyInfo, current) {
				return errChangedVideoSource
			}
		}
		if profile.ModelID == imagegen.WanRapidI2V || job.Video.LongResume() {
			input.VideoCheckpoint, err = v.prepareVideoCheckpoint(job)
			if err != nil {
				return err
			}
			if job.Video.LongResume() {
				input.SaveVideoCheckpoint = v.longVideoSaver(job)
			}
		}
		if err := status.CheckGenerationSpace(budgetCtx, job.Config.OutputDir, job.Config.WorkDir, profile, input); err != nil {
			return err
		}
	}
	if err := job.ctx.Err(); err != nil {
		return err
	}
	// Make sure a single PNG or a whole series can be registered before
	// unloading text. Keep one connection until all outputs have committed.
	var catalog *sql.DB
	if job.Video == nil {
		v.mu.Lock()
		catalog, err = v.openImageCatalog()
		v.mu.Unlock()
		if err != nil {
			return err
		}
		defer catalog.Close()
		if err := job.ctx.Err(); err != nil {
			return err
		}
	}
	if mode == "exclusive" {
		v.update(job, "unloading_text", "Releasing text weights, context and draft memory", 0, 0)
		drain, cancel := context.WithTimeout(job.ctx, 2*time.Minute)
		saved, err = v.text.Suspend(drain)
		cancel()
		if err != nil {
			return err
		}
	}
	runtimeProfile, cpuOnly := profile, cpuReason != ""
	if !cpuOnly {
		v.update(job, "checking_memory", "Checking actual free CUDA memory; the fitting target is not a hard process limit", 0, 0)
		runtimeProfile, cpuOnly, beforeImageFree, err = v.admitImageMemory(job.ctx, profile)
		if err != nil {
			return err
		}
	}
	if mode == "simultaneous" {
		if err = v.gate.coexist(job.ID); err != nil {
			return err
		}
	}
	if job.Video != nil && profile.IsMiniMaxVideo() && status.MiniMaxLiveProjection &&
		(job.Video.LongEnabled() || status.MiniMaxNormalProjection) {
		// Optional, independent from the checkpoint. If shared memory is
		// unavailable keep running the original generation without a viewer.
		if preview := imagegen.NewVideoProjection(); preview != nil {
			input.VideoProjection = preview
			v.mu.Lock()
			job.projection = preview
			v.mu.Unlock()
			defer func() {
				v.mu.Lock()
				job.projection = nil
				v.mu.Unlock()
				preview.Close()
			}()
		}
	}
	v.mu.Lock()
	v.active = engine
	activeOwned = true
	v.mu.Unlock()
	for index := 1; index <= generation.Count; index++ {
		if err := job.ctx.Err(); err != nil {
			return err
		}
		input.Seed = imageOutputSeed(request, seed, index-1)
		filename := "video.webm"
		if job.Video == nil {
			input.Seed = imagegen.ResolveSeed(input.Seed)
			filename = imageOutputFilename(profile, input.Seed)
		}
		input.OutputPath = filepath.Join(job.Config.OutputDir, job.ID, filename)
		v.setImageBatchProgress(job, index, generation.Count)
		if index > 1 && cpuReason == "" {
			v.update(job, "checking_memory", "Checking free CUDA memory for the next batch image", 0, 0)
			var free uint64
			runtimeProfile, cpuOnly, free, err = v.admitImageMemory(job.ctx, profile)
			if err != nil {
				return err
			}
			// A driver probe can finish after a cancellation. Preserve the
			// backend of the last image and skip dispatching another one.
			if err := job.ctx.Err(); err != nil {
				return err
			}
			beforeImageFree = free
		}
		if cpuOnly {
			if err := job.Video.CPUFallbackError(); err != nil {
				return err
			}
		}
		input.CPUOnly = cpuOnly
		v.setImageComputeBackend(job, cpuOnly)
		if cpuOnly {
			reason := cpuReason
			if reason == "" {
				reason = "Sem margem de VRAM suficiente."
			}
			v.update(job, "cpu_selection", reason+" Iniciando na CPU dentro do orçamento de RAM.", 0, 0)
		}
		v.update(job, "loading_image", "Preparing the isolated image runner", 0, 0)
		imageStarted = true
		if generation.Count > 1 && job.Video == nil && status.ImageSeriesSupported {
			items := make([]imagegen.SeriesOutput, generation.Count)
			items[0] = imagegen.SeriesOutput{Filename: filename, Seed: input.Seed}
			for offset := 1; offset < generation.Count; offset++ {
				itemSeed := imageOutputSeed(request, seed, offset)
				itemSeed = imagegen.ResolveSeed(itemSeed)
				items[offset] = imagegen.SeriesOutput{Filename: imageOutputFilename(profile, itemSeed), Seed: itemSeed}
			}
			published := 0
			// Both the gallery and chat display each PNG as it finishes. Keep one
			// runner for the whole batch, but never defer decoding to a later seed.
			input.Series = &imagegen.ImageSeries{Sequential: true, Outputs: items, Prompts: generation.items, Publish: func(offset int, result imagegen.Result) error {
				if offset != published || offset >= len(items) {
					return errors.New("unexpected native image series order")
				}
				item := items[offset]
				if err := v.registerImageResult(catalog, job, result, item.Filename, item.Seed, offset+1, generation.Count); err != nil {
					return err
				}
				published++
				return nil
			}}
			_, err := v.runMedia(job, engine, runtimeProfile, input)
			if err == nil && published != len(items) {
				return errors.New("image series did not publish all requested outputs")
			}
			return err
		}
		result, generationErr := v.runMedia(job, engine, runtimeProfile, input)
		if job.Video != nil {
			v.mu.Lock()
			if job.Timings != nil {
				elapsed := result.DurationSeconds
				job.Timings.VideoEngineSeconds = &elapsed
			}
			v.mu.Unlock()
		}
		if result.Path != "" {
			var saveErr error
			if job.Video != nil {
				saveErr = v.registerVideoResult(job, result)
			} else {
				saveErr = v.registerImageResult(catalog, job, result, filename, input.Seed, index, generation.Count)
			}
			if err := saveErr; err != nil {
				return errors.Join(generationErr, err)
			}
		} else if generationErr == nil {
			return errors.New("image runner returned no output")
		}
		if generationErr != nil {
			return generationErr
		}
		input.GPUResidentFailedAtMiB = result.GPUResidentFailedAtMiB
	}
	return nil
}

// Convert a recoverable runner panic to a job error before releasing its GPU
// lease. The queue remains available and normal attempts pay one defer per run.
func (v *imageService) runMedia(job *imageJob, engine imagegen.Runner, profile imagegen.Profile, input imagegen.Request) (result imagegen.Result, err error) {
	defer func() {
		if cause := recover(); cause != nil {
			slog.Error("media runner panicked", "job", job.ID, "cause", cause, "stack", string(debug.Stack()))
			err = errors.New("Falha interna do gerador. Consulte o log do Wildllama para os detalhes.")
		}
	}()
	return engine.Run(job.ctx, profile, input, func(progress imagegen.Progress) { v.updateImageProgress(job, progress) })
}

func imageCUDAIncompatibility(probe imageDeviceProbe, status imagegen.RunnerStatus) string {
	if status.CUDAArchitectures == "" || probe == nil {
		return ""
	}
	gpu, found := probe()
	if !found {
		return "Nenhuma GPU CUDA disponível para o motor de mídia."
	}
	if ok, known := cudaload.ArchitectureCompatible(status.CUDAArchitectures, gpu.ComputeMajor, gpu.ComputeMinor); known && !ok {
		return fmt.Sprintf("O motor de mídia foi compilado para CUDA SM %s e é incompatível com %s (SM %d.%d).", status.CUDAArchitectures, gpu.Description, gpu.ComputeMajor, gpu.ComputeMinor)
	}
	return ""
}

func (v *imageService) admitImageMemory(ctx context.Context, profile imagegen.Profile) (imagegen.Profile, bool, uint64, error) {
	if !profile.OffloadToCPU {
		free, err := v.waitForMemory(ctx, profile.MaxVRAMMiB, profile.VRAMReserveMiB)
		return profile, false, free, err
	}
	if err := ctx.Err(); err != nil {
		return profile, false, 0, err
	}
	free, err := v.text.FreeVRAM(ctx)
	if err != nil {
		return profile, false, 0, err
	}
	// A configured GPU target is a ceiling, never a requirement to fill it.
	// Preserve OS/other-program headroom and clamp only the runner's copy.
	reserve := uint64(profile.VRAMReserveMiB) << 20
	availableMiB := uint64(0)
	if free > reserve {
		availableMiB = (free - reserve) >> 20
	}
	if profile.MaxVRAMMiB > 0 && availableMiB > uint64(profile.MaxVRAMMiB) {
		availableMiB = uint64(profile.MaxVRAMMiB)
	}
	if availableMiB < 64 {
		// No GPU allocation is needed for the CPU attempt. In particular, zero
		// must not be sent as an accidental unlimited GPU budget.
		return profile, true, free, nil
	}
	profile.MaxVRAMMiB = int(min(availableMiB, uint64(1048576)))
	return profile, false, free, nil
}

func (v *imageService) waitForMemory(ctx context.Context, target, reserve int) (uint64, error) {
	needed := uint64(target+reserve) * 1024 * 1024
	check, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	for {
		free, err := v.text.FreeVRAM(check)
		if err != nil {
			return 0, err
		}
		if free >= needed {
			return free, nil
		}
		select {
		case <-check.Done():
			return 0, fmt.Errorf("insufficient free CUDA memory: fitting target plus headroom requires %d MiB: %w", target+reserve, check.Err())
		case <-time.After(500 * time.Millisecond):
		}
	}
}

func (v *imageService) waitForImageMemoryRecovery(ctx context.Context, before uint64) error {
	// Small display/driver fluctuations must not turn a normal restore into a
	// fixed three-second delay. Preserve the observed baseline, allowing 64 MiB.
	const tolerance = uint64(64 << 20)
	target := uint64(0)
	if before > tolerance {
		target = before - tolerance
	}
	check, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()
	for {
		free, err := v.text.FreeVRAM(check)
		if err != nil {
			return err
		}
		if free >= target {
			return nil
		}
		select {
		case <-check.Done():
			return check.Err()
		case <-ticker.C:
		}
	}
}

func (s *Server) imageInstallHandler(c *gin.Context) {
	var request struct {
		PipelineID    string `json:"pipeline_id"`
		RecipeID      string `json:"recipe_id,omitempty"`
		RequestID     string `json:"request_id,omitempty"`
		IncludeVision *bool  `json:"include_vision,omitempty"`
	}
	if !imageBind(c, &request) {
		return
	}
	if request.RecipeID != "" {
		if request.PipelineID != "" && request.PipelineID != request.RecipeID {
			c.JSON(400, gin.H{"error": "conflicting pipeline_id and recipe_id"})
			return
		}
		request.PipelineID = request.RecipeID
		request.RecipeID = ""
	}
	found := false
	for _, recipe := range imagegen.Recipes() {
		if recipe.ID == request.PipelineID {
			found = true
		}
	}
	if !found {
		c.JSON(400, gin.H{"error": "unknown image pipeline recipe"})
		return
	}
	v := s.imageService()
	v.mu.Lock()
	config := cloneImageConfig(v.config)
	v.mu.Unlock()
	includeVision := request.IncludeVision == nil || *request.IncludeVision
	job, err := v.enqueue(&imageJob{Kind: "install", ModelID: request.PipelineID, RequestID: request.RequestID, RecipeID: request.PipelineID, IncludeVision: includeVision, Config: config, Fingerprint: imageFingerprint(request)})
	if err != nil {
		c.JSON(409, gin.H{"error": err.Error()})
		return
	}
	v.writeJob(c, 202, job)
}

func (s *Server) imageJobHistoryClearHandler(c *gin.Context) {
	status, result := s.imageService().clearImageHistory()
	c.JSON(status, result)
}

func (v *imageService) clearImageHistory() (int, gin.H) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.jobHistoryError != nil {
		return 500, gin.H{"error": v.jobHistoryError.Error()}
	}
	previous := v.jobs
	jobs := append([]*imageJob(nil), previous...)
	cleared := []string{}
	for i, job := range jobs {
		if isVideoJob(job) || job.HistoryCleared || job.executing || !imageTerminal(job.Status) {
			continue
		}
		if job.recoveryReadError != nil {
			return 409, gin.H{"error": job.recoveryReadError.Error()}
		}
		// Retain request identity and the published asset links for chat and
		// idempotent retries. The queue transcript and telemetry can be discarded.
		value := *job
		value.HistoryCleared = true
		value.Error, value.PersistenceError, value.RestoreErrors = "", "", nil
		value.Progress, value.Timings, value.Memory = imageProgress{}, nil, nil
		jobs[i] = &value
		cleared = append(cleared, job.ID)
	}
	if len(cleared) > 0 {
		v.jobs = jobs
		if err := v.persistJobsLocked(); err != nil {
			v.jobs = previous
			return 500, gin.H{"error": err.Error()}
		}
	}
	for _, job := range jobs {
		if !isVideoJob(job) && job.HistoryCleared && imageSafeID(job.ID) {
			if err := removeImageOwnedPath(v.root, filepath.Join("job-state", job.ID+".json"), false); err != nil {
				return 500, gin.H{"error": err.Error()}
			}
		}
	}
	return 200, gin.H{"cleared": len(cleared), "cleared_ids": cleared}
}

func (s *Server) imageJobsHandler(c *gin.Context) {
	v := s.imageService()
	if c.Request.Method == http.MethodGet {
		limit := 0
		if raw := c.Query("limit"); raw != "" {
			var err error
			limit, err = strconv.Atoi(raw)
			if err != nil || limit < 1 || limit > 200 {
				c.JSON(400, gin.H{"error": "image job limit must be between 1 and 200"})
				return
			}
		}
		summary := c.Query("summary") == "true"
		paged := c.Query("paged") == "true"
		before := c.Query("before")
		requestID := c.Query("request_id")
		sessionID := c.Query("session_id")
		queueSummary := summary && requestID == "" && sessionID == ""
		compact := queueSummary && c.Query("compact") == "true"
		historyLimit := 0
		if raw := c.Query("history_limit"); raw != "" {
			var err error
			historyLimit, err = strconv.Atoi(raw)
			if !compact || err != nil || historyLimit < 1 || historyLimit > 200 {
				c.JSON(http.StatusBadRequest, gin.H{"error": "history_limit requires a compact queue and must be between 1 and 200"})
				return
			}
		}
		v.mu.Lock()
		capacity := len(v.jobs)
		if limit > 0 && limit < capacity {
			capacity = limit
		}
		jobs := make([]*imageJob, 0, capacity)
		more, units, finished := false, 0, 0
		for i := len(v.jobs) - 1; i >= 0; i-- {
			if isVideoJob(v.jobs[i]) || queueSummary && v.jobs[i].HistoryCleared {
				continue
			}
			if (requestID == "" || v.jobs[i].RequestID == requestID) && (sessionID == "" || v.jobs[i].SessionID == sessionID) {
				source := v.jobs[i]
				// The history budget applies across pages. Never hide an active
				// generation behind a burst of newer imports or cancellations.
				terminal := historyLimit > 0 && imageTerminal(source.Status)
				if terminal {
					finished++
				}
				if paged && before != "" {
					if source.ID == before {
						before = ""
					}
					continue
				}
				if terminal && finished > historyLimit {
					continue
				}
				// Cap snapshot work under the mutex. Enforce the actual encoded
				// byte budget after unlocking, including variable-length prompts.
				// Look ahead to the next eligible job before promising a cursor.
				if paged && (units >= 1500 || limit > 0 && len(jobs) >= limit) {
					more = true
					break
				}
				if summary {
					// Do not copy profile/prompt metadata only to discard it.
					value := *source
					value.Generation = nil
					if compact {
						value.ResultCount = len(source.Results)
						if value.ResultCount > 0 {
							value.Result = &source.Results[value.ResultCount-1]
						} else if source.Result != nil {
							value.ResultCount = 1
						}
						value.PublishedCount = value.ResultCount + len(source.DeletedAssetIDs)
						if source.Generation != nil {
							value.BatchCount = source.Generation.Count
						}
						value.Results, value.DeletedAssetIDs = nil, nil
					}
					source = &value
				}
				job := cloneImageJobLocked(source)
				units += 12 + len(job.Results) + len(job.DeletedAssetIDs)
				jobs = append(jobs, job)
				if !paged && limit > 0 && len(jobs) >= limit {
					break
				}
			}
		}
		revision := v.galleryRevision
		v.mu.Unlock()
		if paged {
			if before != "" {
				c.JSON(http.StatusConflict, gin.H{"error": "image job cursor expired"})
				return
			}
			page := make([]json.RawMessage, 0, len(jobs))
			remaining := (2 << 20) - 1024
			for _, job := range jobs {
				data, err := json.Marshal(job)
				if err != nil {
					c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
					return
				}
				if len(page) > 0 && len(data)+1 > remaining {
					more = true
					break
				}
				// Very long paths can make even one 1000-output job too big.
				// Preserve its metadata and let the caller page just its assets.
				if len(data)+1 > remaining && len(job.Results) > 0 {
					job.ResultCount = len(job.Results)
					job.Results, job.Result = nil, nil
					data, err = json.Marshal(job)
					if err != nil || len(data)+1 > remaining {
						c.JSON(http.StatusRequestEntityTooLarge, gin.H{"error": "image job metadata exceeds the page budget"})
						return
					}
				}
				page = append(page, data)
				remaining -= len(data) + 1
			}
			result := gin.H{"jobs": page, "gallery_revision": revision, "history_clear_supported": true}
			if more {
				result["next_before"] = jobs[len(page)-1].ID
			}
			c.JSON(http.StatusOK, result)
			return
		}
		c.JSON(200, gin.H{"jobs": jobs, "gallery_revision": revision, "history_clear_supported": true})
		return
	}
	var request imageJobRequest
	if !imageBind(c, &request) {
		return
	}
	if (len(request.Items) == 0 && strings.TrimSpace(request.Prompt) == "") || len(request.Prompt) > 32768 || len(request.NegativePrompt) > 32768 || len(request.SessionID) > 256 || len(request.ReferenceImages) > 4 || !validImageMode(request.ExecutionMode, true) || request.Seed != nil && *request.Seed < -1 || request.Count < 0 || request.Count > imagegen.MaxImageSeries || len(request.ParentAssetID) > 512 {
		c.JSON(400, gin.H{"error": "invalid image job request"})
		return
	}
	if request.DesktopLaunchMS < 0 || request.DesktopLaunchMS > 253402300799999 {
		c.JSON(400, gin.H{"error": "invalid Wildgoose launch timestamp"})
		return
	}
	// A retry from a different desktop launch is still the same generation.
	fingerprintRequest := request
	fingerprintRequest.DesktopLaunchMS = 0
	fingerprint := imageFingerprint(fingerprintRequest)
	v.mu.Lock()
	if err := v.checkImageSessionLocked(request.SessionID, request.RequestID); err != nil {
		v.mu.Unlock()
		c.JSON(410, gin.H{"error": err.Error()})
		return
	}
	config := cloneImageConfig(v.config)
	for _, job := range v.jobs {
		if request.RequestID != "" && job.RequestID == request.RequestID {
			if job.Fingerprint != fingerprint {
				v.mu.Unlock()
				c.JSON(409, gin.H{"error": "request_id belongs to a different image request"})
				return
			}
			response := cloneImageJobLocked(job)
			v.mu.Unlock()
			c.JSON(202, gin.H{"job": response})
			return
		}
	}
	profileID := request.ProfileID
	if profileID == "" {
		profileID = config.DefaultProfileID
	}
	var profile imageProfile
	found := false
	for _, item := range config.Profiles {
		if item.ID == profileID {
			profile = item
			found = true
			break
		}
	}
	v.mu.Unlock()
	// A retry acknowledges the original job above, even after a profile
	// change. New jobs use this exact snapshot through enqueue and execution.
	if expected := c.Request.Header.Values(imageRevisionHeader); len(expected) != 0 && (len(expected) != 1 || expected[0] != imageFingerprint(config)) {
		imageProfileConflict(c)
		return
	}
	if !found {
		c.JSON(400, gin.H{"error": "image profile was not found"})
		return
	}
	generation, err := planImageGeneration(request, profile, false)
	if err != nil {
		c.JSON(400, gin.H{"error": err.Error()})
		return
	}
	if err := v.resolveImageGenerationDimensions(generation); err != nil {
		c.JSON(400, gin.H{"error": err.Error()})
		return
	}
	parent := request.ParentAssetID
	if parent == "" && len(generation.ReferenceAssetIDs) > 0 {
		parent = generation.ReferenceAssetIDs[0]
	}
	if parent != "" {
		v.mu.Lock()
		_, exists := v.liveImageAssetLocked(parent)
		v.mu.Unlock()
		if !exists {
			c.JSON(400, gin.H{"error": "parent image is not a registered image asset"})
			return
		}
	}
	ctx := c.Request.Context()
	probe, err := v.openEngine(ctx, config.Config, v.deviceProbe(ctx))
	if err != nil {
		c.JSON(400, gin.H{"error": err.Error()})
		return
	}
	status := mediaStatus(ctx, probe)
	_ = probe.Close()
	if !status.Ready {
		c.JSON(400, gin.H{"error": "image runtime is not ready: " + status.Error})
		return
	}
	if len(request.Items) > 1 && !(status.ImageSeriesSupported && status.ImagePromptSeriesSupported) {
		c.JSON(400, gin.H{"error": "Atualize o runtime de imagem do Wildllama para gerar uma fila com prompts diferentes."})
		return
	}
	features := imagegen.Request{Inpaint: request.Inpaint, ReferenceImages: generation.ReferenceAssetIDs}
	if err := status.ValidateCapabilities(generation.Profile.Profile, features); err != nil {
		c.JSON(400, gin.H{"error": err.Error()})
		return
	}
	job, err := v.enqueue(&imageJob{Kind: "generate", RequestID: request.RequestID, SessionID: request.SessionID, ProfileID: profile.ID, ModelID: profile.ModelID, Request: request, Config: config, Profile: profile, Fingerprint: fingerprint, Generation: generation, ParentAssetID: parent})
	if errors.Is(err, errImageConfigChanged) {
		imageProfileConflict(c)
		return
	}
	if err != nil {
		c.JSON(409, gin.H{"error": err.Error()})
		return
	}
	v.writeJob(c, 202, job)
}

func (v *imageService) writeJob(c *gin.Context, status int, job *imageJob) {
	v.mu.Lock()
	response := cloneImageJobLocked(job)
	v.mu.Unlock()
	c.JSON(status, gin.H{"job": response})
}

func imageJobResponseLocked(job *imageJob, metadataOnly bool) *imageJob {
	if !metadataOnly || len(job.Results) == 0 {
		return cloneImageJobLocked(job)
	}
	meta := *job
	meta.ResultCount = len(meta.Results)
	meta.Result, meta.Results = nil, nil
	return cloneImageJobLocked(&meta)
}

func (s *Server) imageJobHandler(c *gin.Context) {
	v := s.imageService()
	start, err := strconv.Atoi(c.Query("results_from"))
	paged := c.Query("results_from") != ""
	if paged && (err != nil || start < 0) {
		c.JSON(http.StatusBadRequest, gin.H{"error": "invalid image result offset"})
		return
	}
	v.mu.Lock()
	for _, job := range v.jobs {
		if job.ID == c.Param("id") && !isVideoJob(job) {
			if paged {
				if start >= len(job.Results) {
					v.mu.Unlock()
					c.JSON(http.StatusConflict, gin.H{"error": "image results changed"})
					return
				}
				count := len(job.Results)
				assets := append([]imageAsset(nil), job.Results[start:min(start+32, count)]...)
				owner := job.SessionID
				v.mu.Unlock()
				c.JSON(http.StatusOK, gin.H{"images": assets, "session_id": owner, "count": count})
				return
			}
			response := imageJobResponseLocked(job, c.Query("metadata_only") == "true")
			v.mu.Unlock()
			c.JSON(200, gin.H{"job": response})
			return
		}
	}
	v.mu.Unlock()
	c.JSON(404, gin.H{"error": "image job not found"})
}

func (s *Server) imageCancelHandler(c *gin.Context) {
	s.cancelMediaJob(c, false)
}

// The child can still report progress while stopping. Retain the percentage
// and attempt, but clear live counters and time estimates immediately.
func (job *imageJob) stopMediaProgress(phase string) {
	job.trackImagePhase(phase, time.Now())
	job.Phase = phase
	job.Progress.Message = ""
	job.Progress.VideoETASeconds = 0
	job.Progress.SamplingCurrent, job.Progress.SamplingTotal = 0, 0
	job.Progress.Current, job.Progress.Total = 0, 0
}

func (s *Server) cancelMediaJob(c *gin.Context, video bool) {
	v := s.imageService()
	v.mu.Lock()
	for _, job := range v.jobs {
		if job.ID != c.Param("id") && (c.Param("request_id") == "" || job.RequestID != c.Param("request_id")) {
			continue
		}
		if isVideoJob(job) != video {
			v.mu.Unlock()
			c.JSON(http.StatusNotFound, gin.H{"error": "job not found"})
			return
		}
		if job.cancel != nil && !imageTerminal(job.Status) {
			job.cancel()
			if job.Status == "running" && !job.pauseRequested && job.Phase != "cancelling" {
				job.stopMediaProgress("cancelling")
			}
		}
		wasQueued := job.Status == "queued"
		if wasQueued {
			now := time.Now().UTC()
			job.Status, job.Phase = "cancelled", "cancelled"
			job.FinishedAt = &now
			v.compactImageQueueLocked()
		}
		// A cancellation ACK must fit the polling budget even on a persistence
		// failure. Chat can still ingest up to one page of outputs immediately.
		compact := c.Query("compact") == "true" && (job.SessionID == "" || len(job.Results) > 32)
		// A queued cancellation has no worker to save it. A worker can also
		// finish without saving its final state. Repeated cancellations repair
		// either write, but must not erase a missing checkpoint diagnostic.
		retry := job.Status == "cancelled" && job.PersistenceError != "" && !job.unreadableStep && !job.HistoryCleared
		if wasQueued || retry {
			v.persistImageJobStateLocked(job)
			if job.PersistenceError != "" {
				response := imageJobResponseLocked(job, compact)
				v.mu.Unlock()
				c.JSON(500, gin.H{"error": "image request was cancelled but its status could not be persisted: " + response.PersistenceError, "job": response})
				return
			}
		}
		response := imageJobResponseLocked(job, compact)
		v.mu.Unlock()
		c.JSON(200, gin.H{"job": response})
		return
	}
	if id := c.Param("request_id"); id != "" {
		if !imageSafeID(id) {
			v.mu.Unlock()
			c.JSON(400, gin.H{"error": "invalid image request_id"})
			return
		}
		now := time.Now()
		for key, expires := range v.cancelledRequests {
			if !expires.After(now) {
				delete(v.cancelledRequests, key)
			}
		}
		if _, exists := v.cancelledRequests[id]; !exists && len(v.cancelledRequests) >= 128 {
			oldest := ""
			var expires time.Time
			for key, value := range v.cancelledRequests {
				if oldest == "" || value.Before(expires) {
					oldest = key
					expires = value
				}
			}
			delete(v.cancelledRequests, oldest)
		}
		v.cancelledRequests[id] = now.Add(5 * time.Minute)
		v.mu.Unlock()
		c.JSON(200, gin.H{"cancelled": true, "request_id": id})
		return
	}
	v.mu.Unlock()
	if video {
		c.JSON(404, gin.H{"error": "video job not found"})
	} else {
		c.JSON(404, gin.H{"error": "image job not found"})
	}
}

func (s *Server) imageAssetHandler(c *gin.Context) {
	v := s.imageService()
	v.mu.Lock()
	asset, ok := v.liveImageAssetLocked(c.Param("id") + "/" + c.Param("filename"))
	v.mu.Unlock()
	if !ok {
		c.JSON(404, gin.H{"error": "image asset not found"})
		return
	}
	file, err := openImageAsset(asset)
	if err != nil {
		c.JSON(404, gin.H{"error": "image asset is unavailable"})
		return
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		c.JSON(404, gin.H{"error": "image asset is unavailable"})
		return
	}
	c.Header("X-Content-Type-Options", "nosniff")
	c.Header("Cache-Control", "no-store")
	http.ServeContent(c.Writer, c.Request, asset.Filename, info.ModTime(), file)
}

func (s *Server) stopImageJobs() {
	if err := s.shutdownMedia(); err != nil {
		slog.Error("save video checkpoint on shutdown", "error", err)
	}
}

func (s *Server) shutdownMedia() error {
	return s.prepareMediaShutdown(false, "")
}

var errMediaBusy = errors.New("Há uma geração, transferência ou inferência em andamento. Aguarde a conclusão antes de reiniciar o Wildllama.")

func (v *imageService) mediaBusyLocked() bool {
	if v.meshRunning || v.videoPreparing || v.imageUploads > 0 {
		return true
	}
	for _, j := range v.jobs {
		if j.executing || !imageTerminal(j.Status) {
			return true
		}
	}
	return false
}

// shutdownMu serializes the entire transition, including recovery. A desktop
// ticket expires if the caller disappears between checkpointing and exit.
func (s *Server) prepareMediaShutdown(idleOnly bool, ticket string) error {
	v := s.imageService()
	v.shutdownMu.Lock()
	defer v.shutdownMu.Unlock()
	return v.prepareMediaShutdownLocked(idleOnly, ticket)
}

func (v *imageService) prepareDesktopShutdown(ctx context.Context, idleOnly bool, ticket string) error {
	v.shutdownMu.Lock()
	defer v.shutdownMu.Unlock()
	// A disconnected caller may have waited behind another checkpoint.
	// Never pause jobs or revoke the other caller's reservation in that case.
	if err := ctx.Err(); err != nil {
		return err
	}
	if v.shutdownTicket != "" && ticket != v.shutdownTicket {
		return errMediaBusy
	}
	if err := v.prepareMediaShutdownLocked(idleOnly, ticket); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		v.abortMediaShutdownLocked(ticket)
		return err
	}
	return nil
}

func (v *imageService) prepareMediaShutdownLocked(idleOnly bool, ticket string) error {
	v.mu.Lock()
	if v.closed {
		v.mu.Unlock()
		if ticket != "" && ticket != v.shutdownTicket {
			return errMediaBusy
		}
		v.clearShutdownTicket()
		return v.completeMediaShutdown(ticket)
	}
	if idleOnly {
		// Reserve admission while the job mutex still excludes enqueue/resume.
		if v.mediaBusyLocked() || !v.gate.closeIfIdle() {
			v.mu.Unlock()
			return errMediaBusy
		}
	}
	v.closed = true
	v.shutdownCancel()
	for _, job := range v.jobs {
		if job.cancel != nil && !imageTerminal(job.Status) {
			job.cancel()
		}
	}
	engine := v.active
	v.mu.Unlock()
	if engine != nil {
		_ = engine.Close()
	}
	v.gate.shutdown()
	v.mu.Lock()
	close(v.queue)
	v.notifyImageQueueLocked()
	if v.transferQueue != nil {
		close(v.transferQueue)
		v.notifyImageQueueForLocked(true)
	}
	v.mu.Unlock()
	v.workers.Wait()
	v.videoHistoryCache.Forget("")
	return v.completeMediaShutdown(ticket)
}

func (v *imageService) completeMediaShutdown(ticket string) error {
	if err := v.saveVideoCheckpoints(); err != nil {
		v.reopenMedia()
		return err
	}
	if ticket != "" {
		v.shutdownTicket = ticket
		// A timer already waiting for shutdownMu may outlive Stop. A retry
		// with the same ticket owns a different timer and a fresh deadline.
		var timer *time.Timer
		timer = time.AfterFunc(2*time.Minute, func() {
			v.shutdownMu.Lock()
			defer v.shutdownMu.Unlock()
			if v.shutdownTimer == timer {
				v.abortMediaShutdownLocked(ticket)
			}
		})
		v.shutdownTimer = timer
	}
	return nil
}

func (v *imageService) clearShutdownTicket() {
	if v.shutdownTimer != nil {
		v.shutdownTimer.Stop()
		v.shutdownTimer = nil
	}
	v.shutdownTicket = ""
}

func (v *imageService) abortMediaShutdown(ticket string) bool {
	v.shutdownMu.Lock()
	defer v.shutdownMu.Unlock()
	return v.abortMediaShutdownLocked(ticket)
}

func (v *imageService) abortMediaShutdownLocked(ticket string) bool {
	if ticket == "" || ticket != v.shutdownTicket {
		return false
	}
	v.clearShutdownTicket()
	v.reopenMedia()
	return true
}

// Workers have drained the closed channels. Recreate only the dispatch
// state, preserving saved steps and any checkpoint still held in memory.
func (v *imageService) reopenMedia() {
	v.mu.Lock()
	defer v.mu.Unlock()
	v.ctx, v.shutdownCancel = context.WithCancel(context.Background())
	v.queue = make(chan *imageJob, cap(v.queue))
	v.transferQueue = nil
	v.workerStarted, v.transferStarted = false, false
	v.gate.reopen()
	v.closed = false
}
