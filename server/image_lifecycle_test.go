package server

import (
	"context"
	"encoding/json"
	"errors"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestUnreadableMediaHistoryPreservesJobs(t *testing.T) {
	const valid = `[{"id":"previous","kind":"video","status":"completed"}]`
	for _, unreadable := range []bool{false, true} {
		name := "invalid JSON"
		if unreadable {
			name = "read failure"
		}
		t.Run(name, func(t *testing.T) {
			root := t.TempDir()
			t.Setenv("WILDLLAMA_IMAGES_DIR", root)
			path := filepath.Join(root, "jobs.json")
			original := []byte(`[{"id":"previous"}`)
			if unreadable {
				require.NoError(t, os.Mkdir(path, 0700))
			} else {
				require.NoError(t, os.WriteFile(path, original, 0600))
			}
			s := &Server{}
			service := s.imageService()
			t.Cleanup(s.stopImageJobs)
			if unreadable {
				// Even if access returns, this running service did not load the file.
				require.NoError(t, os.Remove(path))
				original = []byte(valid)
				require.NoError(t, os.WriteFile(path, original, 0600))
			}
			router := gin.New()
			s.registerImageRoutes(router)
			for _, route := range []struct{ method, path string }{
				{"GET", "/api/images/jobs"}, {"GET", "/api/videos/jobs"},
				{"GET", "/api/images/jobs/previous"}, {"GET", "/api/images/jobs/previous/outputs"},
				{"POST", "/api/images/jobs/by-request/previous/cancel"}, {"POST", "/api/videos/jobs/previous/resume"},
			} {
				resp := imageTestHTTP(router, route.method, route.path, nil, "")
				require.Equal(t, 500, resp.Code)
				require.Contains(t, resp.Body.String(), "job history")
			}
			_, err := service.enqueue(&imageJob{Kind: "generate"})
			require.ErrorContains(t, err, "job history")
			resp := imageTestHTTP(router, "DELETE", "/api/images/sessions/example", nil, "")
			require.Equal(t, 500, resp.Code)
			require.NoFileExists(t, filepath.Join(root, "deleted-sessions.json"))
			require.ErrorContains(t, service.persistJobsLocked(), "job history")
			got, err := os.ReadFile(path)
			require.NoError(t, err)
			require.Equal(t, original, got)
			require.NoError(t, os.WriteFile(path, []byte(valid), 0600))
			restarted := &Server{}
			t.Cleanup(restarted.stopImageJobs)
			history := restarted.imageService()
			require.NoError(t, history.jobHistoryError)
			require.Len(t, history.jobs, 1)
			require.Equal(t, "previous", history.jobs[0].ID)
		})
	}
}

func TestMediaHistoryAndResumeReleaseLockBeforeHTTPWrite(t *testing.T) {
	_, service, router, _, _ := newImageTestService(t)
	service.jobs = []*imageJob{
		{ID: "image", Kind: "generate", Status: "failed"},
		{ID: "video", Kind: "video", Status: "failed"},
		{ID: "resumed", Kind: "video", Video: &imagegen.VideoOptions{}, Status: "queued", isResume: true},
	}
	for _, tc := range []struct {
		method, url string
		status      int
	}{
		{"DELETE", "/api/images/jobs/history", 200},
		{"DELETE", "/api/videos/jobs/video/history", 200},
		{"POST", "/api/videos/jobs/resumed/resume", 202},
	} {
		t.Run(tc.url, func(t *testing.T) {
			rec := videoGalleryTestWriter{httptest.NewRecorder(), func() {
				require.True(t, service.mu.TryLock(), "media queue is blocked during the HTTP write")
				service.mu.Unlock()
			}}
			router.ServeHTTP(rec, httptest.NewRequest(tc.method, tc.url, nil))
			require.Equal(t, tc.status, rec.Code)
		})
	}
}

func imageLifecycleJob(service *imageService, id string) *imageJob {
	return &imageJob{ID: id, Kind: "generate", Config: cloneImageConfig(service.config), Profile: service.config.Profiles[0], Request: imageJobRequest{Prompt: "lifecycle fixture"}, ctx: service.ctx}
}

func TestImageUnavailableStorageLeavesResidentTextAlone(t *testing.T) {
	for _, problem := range []string{"single catalog", "batch catalog", "work directory", "output directory"} {
		t.Run(problem, func(t *testing.T) {
			_, service, _, events, _ := newImageTestService(t)
			job := imageLifecycleJob(service, "storage")
			switch problem {
			case "single catalog", "batch catalog":
				if problem == "batch catalog" {
					job.Request.Count = 3
				}
				require.NoError(t, os.Mkdir(filepath.Join(service.root, "assets.sqlite3"), 0700))
			case "work directory":
				require.NoError(t, os.WriteFile(job.Config.WorkDir, nil, 0600))
			case "output directory":
				require.NoError(t, os.WriteFile(job.Config.OutputDir, nil, 0600))
			}
			require.Error(t, service.generate(job))
			require.NotContains(t, events.snapshot(), "suspend_text")
			require.NotContains(t, events.snapshot(), "run_image")
			require.Empty(t, job.Results)
			release, err := service.gate.reader(t.Context())
			require.NoError(t, err)
			release()
		})
	}
}

func TestImageQueuedRuntimePreflightDoesNotUnloadResidentText(t *testing.T) {
	_, service, _, events, runner := newImageTestService(t)
	runner.status = &imagegen.RunnerStatus{Ready: false, Error: "runtime removed while the image waited in queue"}
	require.ErrorContains(t, service.generate(imageLifecycleJob(service, "runtime-disappeared")), "runtime removed")
	require.Equal(t, []string{"close_image"}, events.snapshot())
	release, err := service.gate.reader(t.Context())
	require.NoError(t, err)
	release()
}

func TestImagePreparedRuntimeIsClosedWhenTransitionIsCancelled(t *testing.T) {
	_, service, _, events, runner := newImageTestService(t)
	ctx, cancel := context.WithCancel(service.ctx)
	defer cancel()
	service.newEngine = func(imagegen.Config) (imagegen.Runner, error) {
		cancel()
		return runner, nil
	}
	job := imageLifecycleJob(service, "cancelled-before-unload")
	job.ctx = ctx
	require.ErrorIs(t, service.generate(job), context.Canceled)
	require.Equal(t, []string{"close_image"}, events.snapshot())
	service.gate.mu.Lock()
	waiting := len(service.gate.writers)
	service.gate.mu.Unlock()
	require.Zero(t, waiting)
}

func TestImageCancelledBeforePreflightDoesNotPrepareRuntime(t *testing.T) {
	_, service, _, events, _ := newImageTestService(t)
	ctx, cancel := context.WithCancel(service.ctx)
	cancel()
	job := imageLifecycleJob(service, "cancelled-before-preflight")
	job.ctx = ctx
	service.newEngine = func(imagegen.Config) (imagegen.Runner, error) {
		t.Fatal("prepared a runner for an already cancelled job")
		return nil, nil
	}
	require.ErrorIs(t, service.generate(job), context.Canceled)
	require.Empty(t, events.snapshot())
}

type imageRecoveryText struct {
	*imageTestText
	free       []uint64
	queries    int
	restoreErr error
}

type imageBlockedRestore struct {
	*imageTestText
	entered chan struct{}
	release <-chan struct{}
}

func (b *imageBlockedRestore) Restore(ctx context.Context, states []imageTextState) []string {
	close(b.entered)
	select {
	case <-b.release:
		return b.imageTestText.Restore(ctx, states)
	case <-ctx.Done():
		return []string{ctx.Err().Error()}
	}
}

func TestImageTextAdmissionRemainsClosedUntilRestoreCompletes(t *testing.T) {
	_, service, _, events, _ := newImageTestService(t)
	releaseRestore := make(chan struct{})
	text := &imageBlockedRestore{imageTestText: &imageTestText{events: events}, entered: make(chan struct{}), release: releaseRestore}
	service.text = text
	finished := make(chan error, 1)
	go func() { finished <- service.generate(imageLifecycleJob(service, "restore-before-chat")) }()
	select {
	case <-text.entered:
	case <-time.After(time.Second):
		t.Fatal("restoration did not begin")
	}
	readers := make(chan func(), 1)
	go func() {
		release, err := service.gate.reader(service.ctx)
		if err == nil {
			readers <- release
		}
	}()
	require.Eventually(t, func() bool {
		service.gate.mu.Lock()
		defer service.gate.mu.Unlock()
		return service.gate.waitingReaders == 1
	}, time.Second, time.Millisecond)
	require.Empty(t, readers)
	close(releaseRestore)
	require.NoError(t, <-finished)
	select {
	case release := <-readers:
		release()
	case <-time.After(time.Second):
		t.Fatal("queued text did not resume after restoration")
	}
}

func TestImageChatCancelAbortsRestoreAndReleasesTextGate(t *testing.T) {
	_, service, router, events, _ := newImageBatchTestService(t)
	fallback := make(chan struct{})
	defer close(fallback)
	bridge := &imageBlockedRestore{imageTestText: &imageTestText{events: events}, entered: make(chan struct{}), release: fallback}
	service.text = bridge
	job := imageLifecycleJob(service, "")
	job.SessionID, job.Request.SessionID = "chat", "chat"
	job.Request.Count = 2
	job, err := service.enqueue(job)
	require.NoError(t, err)
	select {
	case <-bridge.entered:
	case <-time.After(time.Second):
		t.Fatal("text restoration did not start")
	}
	reply := imageTestHTTP(router, "POST", "/api/images/jobs/"+job.ID+"/cancel", nil, "")
	require.Equal(t, 200, reply.Code)
	require.Contains(t, reply.Body.String(), `"phase":"cancelling"`)
	waitImageBatchTerminal(t, service, job)
	service.mu.Lock()
	status, saved := job.Status, len(job.Results)
	service.mu.Unlock()
	require.Equal(t, "cancelled", status)
	require.Equal(t, 2, saved)
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	release, err := service.gate.reader(ctx)
	require.NoError(t, err)
	release()
}

func (b *imageRecoveryText) FreeVRAM(context.Context) (uint64, error) {
	b.events.add("free_memory")
	index := b.queries
	b.queries++
	if index >= len(b.free) {
		index = len(b.free) - 1
	}
	return b.free[index], nil
}
func (b *imageRecoveryText) Restore(ctx context.Context, states []imageTextState) []string {
	b.restoreErr = ctx.Err()
	return b.imageTestText.Restore(ctx, states)
}

type imageCancelOnRecheck struct {
	*imageTestText
	cancel context.CancelFunc
	checks int
}

func (b *imageCancelOnRecheck) FreeVRAM(ctx context.Context) (uint64, error) {
	b.checks++
	if b.checks == 2 {
		b.cancel() // A driver query may return a valid measurement after cancellation.
		return 0, nil
	}
	return b.imageTestText.FreeVRAM(ctx)
}

func TestImageBatchCancelDuringMemoryRecheck(t *testing.T) {
	_, service, _, events, runner := newImageBatchTestService(t)
	job := imageLifecycleJob(service, "cancel-second")
	ctx, cancel := context.WithCancel(service.ctx)
	defer cancel()
	job.ctx, job.Request.Count, job.Profile.OffloadToCPU = ctx, 2, true
	service.text = &imageCancelOnRecheck{imageTestText: &imageTestText{events: events}, cancel: cancel}
	err := service.generate(job)
	require.Len(t, runner.calls, 1)
	require.ErrorIs(t, err, context.Canceled)
	require.Len(t, job.Results, 1)
	require.Equal(t, "cuda0", job.ComputeBackend)
	require.False(t, job.RAMOffload)
	require.Equal(t, 1, countImageEvent(events, "restore_text"))
}

func TestImageRestoreWaitsForReleasedDriverMemory(t *testing.T) {
	_, service, _, events, _ := newImageTestService(t)
	text := &imageRecoveryText{imageTestText: &imageTestText{events: events}, free: []uint64{16 << 30, 8 << 30, 16 << 30}}
	service.text = text
	require.NoError(t, service.generate(imageLifecycleJob(service, "delayed-driver-free")))
	require.Equal(t, []string{"suspend_text", "free_memory", "run_image", "close_image", "free_memory", "free_memory", "restore_text"}, events.snapshot())
	require.NoError(t, text.restoreErr)
}

func TestImageRecoveryTimeoutStillAttemptsRestoreWithLiveContext(t *testing.T) {
	_, service, _, events, _ := newImageTestService(t)
	text := &imageRecoveryText{imageTestText: &imageTestText{events: events}, free: []uint64{16 << 30, 8 << 30}}
	service.text = text
	require.NoError(t, service.generate(imageLifecycleJob(service, "other-program-memory")))
	require.Contains(t, events.snapshot(), "restore_text")
	require.NoError(t, text.restoreErr, "the short recovery deadline must not cancel restoration")
}

func TestImageTransientKeepAliveDoesNotPreloadButNextTextRequestStillQueues(t *testing.T) {
	scheduler := InitScheduler(t.Context())
	backend := &schedulerImageText{server: &Server{sched: scheduler}}
	model := &Model{Name: "transient-model", Digest: "transient-digest"}
	options := api.DefaultOptions()
	options.NumCtx = 4
	require.Empty(t, backend.Restore(t.Context(), []imageTextState{{model: model, options: options, duration: 0}}))
	require.Empty(t, scheduler.pendingReqCh)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	_, failed := scheduler.getRunner(ctx, model, options, &api.Duration{Duration: 0}, false, false, nil)
	require.Empty(t, failed)
	require.Len(t, scheduler.pendingReqCh, 1, "the ordinary next turn retains its normal model-load path")
}

type imageTransientText struct{ *imageTestText }

func (b *imageTransientText) Suspend(ctx context.Context) ([]imageTextState, error) {
	states, err := b.imageTestText.Suspend(ctx)
	for i := range states {
		states[i].duration = 0
	}
	return states, err
}

func TestImageTransientModelsDoNotDelayCompletionForUnusedRestore(t *testing.T) {
	_, service, _, events, _ := newImageTestService(t)
	service.text = &imageTransientText{imageTestText: &imageTestText{events: events}}
	require.NoError(t, service.generate(imageLifecycleJob(service, "transient-model")))
	require.Equal(t, []string{"suspend_text", "free_memory", "run_image", "close_image"}, events.snapshot())
}

func TestImageCompletedAssetSurvivesRunnerErrorOrLateCancellation(t *testing.T) {
	for _, lateCancel := range []bool{false, true} {
		t.Run(map[bool]string{false: "runner-error", true: "late-cancel"}[lateCancel], func(t *testing.T) {
			_, service, router, _, runner := newImageTestService(t)
			job := imageLifecycleJob(service, "saved-result")
			runErr := errors.New("runner reported an error after saving")
			if lateCancel {
				ctx, cancel := context.WithCancel(service.ctx)
				defer cancel()
				job.ctx = ctx
				runner.afterSave = cancel
				runErr = context.Canceled
			}
			runner.resultErr = runErr
			require.ErrorIs(t, service.generate(job), runErr)
			require.NotNil(t, job.Result)
			_, err := os.Stat(job.Result.Path)
			require.NoError(t, err)
			response := imageTestHTTP(router, "GET", "/api/images/assets/"+job.Result.AssetID, nil, "")
			require.Equal(t, 200, response.Code)
			require.Empty(t, job.RestoreErrors)
		})
	}
}

func TestImageFailedWorkerPublishesItsCompletedAsset(t *testing.T) {
	_, service, router, _, runner := newImageTestService(t)
	runner.resultErr = errors.New("runner exited after writing the complete image")
	job := imageLifecycleJob(service, "")
	job.ctx = nil
	job, err := service.enqueue(job)
	require.NoError(t, err)
	require.Eventually(t, func() bool { service.mu.Lock(); defer service.mu.Unlock(); return imageTerminal(job.Status) }, 2*time.Second, time.Millisecond)
	response := imageTestHTTP(router, "GET", "/api/images/jobs/"+job.ID, nil, "")
	var result struct {
		Job imageJob `json:"job"`
	}
	require.NoError(t, json.Unmarshal(response.Body.Bytes(), &result))
	require.Equal(t, "failed", result.Job.Status)
	require.NotNil(t, result.Job.Result)
	require.Contains(t, result.Job.Error, "complete image")
}
