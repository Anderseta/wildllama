package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

type imageBatchTestRunner struct {
	base              *imageTestRunner
	mu                sync.Mutex
	calls             []imagegen.Request
	active, maxActive int
	blockAt           int
	blocked           chan struct{}
	release           <-chan struct{}
	errorAfter        int
	afterSave         func(int)
	closeEntered      chan struct{}
	closeRelease      chan struct{}
	closeOnce         sync.Once
}

func BenchmarkImageBatchPublishWithHistory(b *testing.B) {
	root := b.TempDir()
	service := &imageService{root: root, assets: make(map[string]imageAssetRecord)}
	for i := range 128 {
		service.jobs = append(service.jobs, &imageJob{ID: strconv.Itoa(i), Kind: "generate", Status: "completed",
			Generation: &imageGenerationSummary{Prompt: strings.Repeat("caption ", 512)}})
	}
	job := &imageJob{ID: "batch", Kind: "generate", Status: "running", Generation: &imageGenerationSummary{Count: 10}}
	job.Config.OutputDir = filepath.Join(root, "outputs")
	service.jobs = append(service.jobs, job)
	file := filepath.Join(job.Config.OutputDir, job.ID, "image.png")
	require.NoError(b, os.MkdirAll(filepath.Dir(file), 0700))
	f, err := os.Create(file)
	require.NoError(b, err)
	require.NoError(b, png.Encode(f, image.NewGray(image.Rect(0, 0, 1, 1))))
	require.NoError(b, f.Close())
	result := imagegen.Result{Path: file, Width: 1, Height: 1}
	catalog, err := service.openImageCatalog()
	require.NoError(b, err)
	b.Cleanup(func() { catalog.Close() })
	require.NoError(b, service.registerImageResult(catalog, job, result, "image.png", 0, 1, 10))
	b.ReportAllocs()
	for b.Loop() {
		job.Results = job.Results[:1]
		if err := service.registerImageResult(catalog, job, result, "image.png", 0, 2, 10); err != nil {
			b.Fatal(err)
		}
	}
}

func TestImageOmniNegativeConditioning(t *testing.T) {
	profile := imageProfile{Profile: imagegen.DefaultProfile(imagegen.OmniFP8RecipeID)}
	request := imageJobRequest{Prompt: "A blue ceramic mug"}
	summary, err := imageGenerationFor(request, profile)
	require.NoError(t, err)
	require.Equal(t, " ", summary.NegativePrompt)
	require.Equal(t, "er_sde", summary.Profile.Sampler)

	request.NegativePrompt = "no lettering"
	summary, err = imageGenerationFor(request, profile)
	require.NoError(t, err)
	require.Equal(t, "no lettering", summary.NegativePrompt)

	request.NegativePrompt = ""
	profile.CFGScale = 1
	summary, err = imageGenerationFor(request, profile)
	require.NoError(t, err)
	require.Empty(t, summary.NegativePrompt)
}

func (b *imageBatchTestRunner) Status() imagegen.RunnerStatus { return b.base.Status() }
func (b *imageBatchTestRunner) Close() error {
	if b.closeEntered != nil {
		b.closeOnce.Do(func() { close(b.closeEntered) })
		<-b.closeRelease
	}
	return b.base.Close()
}
func (b *imageBatchTestRunner) Run(ctx context.Context, profile imagegen.Profile, request imagegen.Request, progress func(imagegen.Progress)) (imagegen.Result, error) {
	b.mu.Lock()
	b.calls = append(b.calls, request)
	index := len(b.calls)
	b.active++
	if b.active > b.maxActive {
		b.maxActive = b.active
	}
	b.mu.Unlock()
	defer func() { b.mu.Lock(); b.active--; b.mu.Unlock() }()
	if index == b.blockAt {
		close(b.blocked)
		select {
		case <-b.release:
		case <-ctx.Done():
			return imagegen.Result{}, ctx.Err()
		}
	}
	if plan := request.Series; plan != nil {
		var last imagegen.Result
		for i, item := range plan.Outputs {
			request.Seed = item.Seed
			request.OutputPath = filepath.Join(filepath.Dir(request.OutputPath), item.Filename)
			result, err := b.base.Run(ctx, profile, request, progress)
			if err != nil {
				return last, err
			}
			if err := plan.Publish(i, result); err != nil {
				return last, err
			}
			if b.afterSave != nil {
				b.afterSave(i + 1)
			}
			last = result
			progress(imagegen.Progress{Phase: "sampling", BatchIndex: i + 1, Current: 8, Total: 8})
		}
		return last, nil
	}
	result, err := b.base.Run(ctx, profile, request, progress)
	if b.afterSave != nil {
		b.afterSave(index)
	}
	if err == nil && index == b.errorAfter {
		return result, errors.New("runner error after completed batch image")
	}
	return result, err
}

func newImageBatchTestService(t *testing.T) (*Server, *imageService, *gin.Engine, *imageTestEvents, *imageBatchTestRunner) {
	t.Helper()
	server, service, router, events, base := newImageTestService(t)
	runner := &imageBatchTestRunner{base: base}
	service.newEngine = func(imagegen.Config) (imagegen.Runner, error) { return runner, nil }
	return server, service, router, events, runner
}

func waitImageBatchTerminal(t *testing.T, service *imageService, job *imageJob) {
	t.Helper()
	require.Eventually(t, func() bool { service.mu.Lock(); defer service.mu.Unlock(); return imageTerminal(job.Status) }, 3*time.Second, time.Millisecond)
}

func countImageEvent(events *imageTestEvents, value string) int {
	n := 0
	for _, event := range events.snapshot() {
		if event == value {
			n++
		}
	}
	return n
}

func TestImageBatchSequentialResultsUseOneTextTransition(t *testing.T) {
	_, service, router, events, runner := newImageBatchTestService(t)
	job := imageLifecycleJob(service, "")
	seed := int64(41)
	job.Request.Count = 3
	job.Request.Seed = &seed
	job.Request.DesktopLaunchMS = 1796550000123
	job, err := service.enqueue(job)
	require.NoError(t, err)
	waitImageBatchTerminal(t, service, job)
	service.mu.Lock()
	status, errorMessage := job.Status, job.Error
	results := append([]imageAsset(nil), job.Results...)
	first := *job.Result
	progress := job.Progress
	service.mu.Unlock()
	require.Equal(t, "completed", status, errorMessage)
	require.Len(t, results, 3)
	require.Equal(t, results[0], first)
	for i, asset := range results {
		require.Equal(t, int64(1796550000123), asset.DesktopLaunchMS)
		require.Equal(t, int64(41+i), asset.Seed)
		require.Equal(t, i+1, asset.BatchIndex)
		require.Equal(t, 3, asset.BatchCount)
		require.Regexp(t, `^qwen_[a-f0-9]{16}_`+strconv.Itoa(41+i)+`[.]png$`, asset.Filename)
		require.Equal(t, asset.Filename, filepath.Base(asset.Path))
		require.FileExists(t, asset.Path)
		response := imageTestHTTP(router, "GET", "/api/images/assets/"+asset.AssetID, nil, "")
		require.Equal(t, 200, response.Code)
	}
	require.Equal(t, 3, progress.BatchIndex)
	require.Equal(t, 3, progress.BatchCount)
	require.Equal(t, 1, countImageEvent(events, "suspend_text"))
	require.Equal(t, 1, countImageEvent(events, "restore_text"))
	require.Equal(t, 1, countImageEvent(events, "close_image"))
	runner.mu.Lock()
	active, calls := runner.maxActive, len(runner.calls)
	runner.mu.Unlock()
	require.Equal(t, 1, active)
	require.Equal(t, 3, calls)
}

func TestImageBatchResultsPersistWhileLaterImageIsRunningAndSurviveRestart(t *testing.T) {
	_, service, router, events, runner := newImageBatchTestService(t)
	runner.blockAt = 3
	runner.blocked = make(chan struct{})
	release := make(chan struct{})
	runner.release = release
	job := imageLifecycleJob(service, "")
	job.Request.Count = 3
	job.Request.DeferTextRestore = true
	job.SessionID = "session-a"
	job.Request.SessionID = job.SessionID
	job, err := service.enqueue(job)
	require.NoError(t, err)
	select {
	case <-runner.blocked:
	case <-time.After(time.Second):
		t.Fatal("third image did not start")
	}
	data, err := os.ReadFile(filepath.Join(service.root, "jobs.json"))
	require.NoError(t, err)
	var persisted []imageJob
	require.NoError(t, json.Unmarshal(data, &persisted))
	require.Len(t, persisted, 1)
	require.Len(t, persisted[0].Results, 1)
	require.Equal(t, "running", persisted[0].Status)
	require.Equal(t, 3, persisted[0].Generation.Count)
	t.Setenv("WILDLLAMA_IMAGES_DIR", service.root)
	restarted := &Server{}
	t.Cleanup(restarted.stopImageJobs)
	recovered := restarted.imageService()
	require.Len(t, recovered.jobs, 1)
	require.Equal(t, "interrupted", recovered.jobs[0].Status)
	require.Len(t, recovered.jobs[0].Results, 2)
	require.Equal(t, 1, recovered.jobs[0].Results[0].BatchIndex)
	require.Equal(t, 2, recovered.jobs[0].Results[1].BatchIndex)
	require.Equal(t, 2, recovered.jobs[0].Progress.BatchIndex)
	// Even a crash between the catalog commit and the telemetry checkpoint
	// must retain the exact same outputs and their original batch order.
	require.NoError(t, os.Remove(filepath.Join(service.root, "job-state", job.ID+".json")))
	withoutCheckpoint := &Server{}
	t.Cleanup(withoutCheckpoint.stopImageJobs)
	require.Equal(t, recovered.jobs[0].Results, withoutCheckpoint.imageService().jobs[0].Results)
	response := imageTestHTTP(mustImageRouter(t, restarted), "GET", "/api/images/jobs?session_id=session-a", nil, "")
	require.Equal(t, 200, response.Code)
	asset := recovered.jobs[0].Results[0]
	require.Regexp(t, `^qwen_[a-f0-9]{16}_[0-9]+[.]png$`, asset.Filename)
	require.GreaterOrEqual(t, asset.Seed, int64(0))
	require.Contains(t, response.Body.String(), asset.Filename)
	require.Equal(t, 200, imageTestHTTP(mustImageRouter(t, restarted), "GET", "/api/images/assets/"+asset.AssetID, nil, "").Code)
	response = imageTestHTTP(router, "POST", "/api/images/jobs/"+job.ID+"/cancel", nil, "")
	require.Equal(t, 200, response.Code)
	waitImageBatchTerminal(t, service, job)
	service.mu.Lock()
	status, deferred, count := job.Status, job.TextRestoreDeferred, len(job.Results)
	service.mu.Unlock()
	require.Equal(t, "cancelled", status)
	require.False(t, deferred)
	require.Equal(t, 2, count)
	require.Zero(t, countImageEvent(events, "restore_text"))
}

func TestImageBatchDeferRestoreCommitsOnlyCompletedFullBatch(t *testing.T) {
	_, service, router, events, _ := newImageBatchTestService(t)
	job := imageLifecycleJob(service, "")
	job.Request.Count = 2
	job.Request.DeferTextRestore = true
	job, err := service.enqueue(job)
	require.NoError(t, err)
	waitImageBatchTerminal(t, service, job)
	service.mu.Lock()
	status, deferred, count := job.Status, job.TextRestoreDeferred, len(job.Results)
	service.mu.Unlock()
	require.Equal(t, "completed", status)
	require.True(t, deferred)
	require.Equal(t, 2, count)
	require.Zero(t, countImageEvent(events, "restore_text"))
	require.Equal(t, 1, countImageEvent(events, "suspend_text"))
	response := imageTestHTTP(router, "POST", "/api/images/jobs/"+job.ID+"/cancel", nil, "")
	require.Equal(t, 200, response.Code)
	service.mu.Lock()
	status, deferred = job.Status, job.TextRestoreDeferred
	service.mu.Unlock()
	require.Equal(t, "completed", status)
	require.True(t, deferred)
	release, err := service.gate.reader(t.Context())
	require.NoError(t, err)
	release()
}

func TestImageBatchErrorAfterFinalSaveStillRestoresAndRetainsAllResults(t *testing.T) {
	_, service, _, events, runner := newImageBatchTestService(t)
	runner.errorAfter = 2
	job := imageLifecycleJob(service, "")
	job.Request.Count = 2
	job.Request.DeferTextRestore = true
	job, err := service.enqueue(job)
	require.NoError(t, err)
	waitImageBatchTerminal(t, service, job)
	service.mu.Lock()
	status, deferred, count := job.Status, job.TextRestoreDeferred, len(job.Results)
	service.mu.Unlock()
	require.Equal(t, "failed", status)
	require.False(t, deferred)
	require.Equal(t, 2, count)
	require.Equal(t, 1, countImageEvent(events, "restore_text"))
}

func TestImageBatchCancelDuringCloseWinsBeforeDeferredCommit(t *testing.T) {
	_, service, router, events, runner := newImageBatchTestService(t)
	runner.closeEntered = make(chan struct{})
	runner.closeRelease = make(chan struct{})
	var releaseOnce sync.Once
	releaseClose := func() { releaseOnce.Do(func() { close(runner.closeRelease) }) }
	t.Cleanup(releaseClose)
	job := imageLifecycleJob(service, "")
	job.Request.DeferTextRestore = true
	job, err := service.enqueue(job)
	require.NoError(t, err)
	select {
	case <-runner.closeEntered:
	case <-time.After(time.Second):
		t.Fatal("engine cleanup did not begin")
	}
	response := imageTestHTTP(router, "POST", "/api/images/jobs/"+job.ID+"/cancel", nil, "")
	require.Equal(t, 200, response.Code)
	releaseClose()
	waitImageBatchTerminal(t, service, job)
	service.mu.Lock()
	status, deferred, count := job.Status, job.TextRestoreDeferred, len(job.Results)
	service.mu.Unlock()
	require.Equal(t, "cancelled", status)
	require.False(t, deferred)
	require.Equal(t, 1, count)
	require.Equal(t, 1, countImageEvent(events, "restore_text"))
}

func TestImageBatchExplicitGlobalNoRestoreRemainsAuthoritative(t *testing.T) {
	_, service, _, events, _ := newImageBatchTestService(t)
	job := imageLifecycleJob(service, "")
	job.Request.Count = 2
	job.Request.DeferTextRestore = true
	job.Config.RestoreTextModels = false
	job, err := service.enqueue(job)
	require.NoError(t, err)
	waitImageBatchTerminal(t, service, job)
	service.mu.Lock()
	status, deferred := job.Status, job.TextRestoreDeferred
	service.mu.Unlock()
	require.Equal(t, "completed", status)
	require.False(t, deferred)
	require.Zero(t, countImageEvent(events, "restore_text"))
}

func TestImageBatchHistoryFailurePreservesRegisteredImageAndRestores(t *testing.T) {
	_, service, router, events, runner := newImageBatchTestService(t)
	runner.afterSave = func(index int) {
		if index == 1 {
			_ = os.Remove(filepath.Join(service.root, "jobs.json"))
			_ = os.Mkdir(filepath.Join(service.root, "jobs.json"), 0700)
		}
	}
	job := imageLifecycleJob(service, "")
	job.Request.DeferTextRestore = true
	job, err := service.enqueue(job)
	require.NoError(t, err)
	waitImageBatchTerminal(t, service, job)
	service.mu.Lock()
	status, deferred := job.Status, job.TextRestoreDeferred
	result := *job.Result
	errorMessage := job.Error
	service.mu.Unlock()
	require.Equal(t, "failed", status)
	require.False(t, deferred)
	require.Contains(t, errorMessage, "history could not be persisted")
	require.Equal(t, 1, countImageEvent(events, "restore_text"))
	response := imageTestHTTP(router, "GET", "/api/images/assets/"+result.AssetID, nil, "")
	require.Equal(t, 200, response.Code)
}

func TestImageGenerationSnapshotAndSessionFilterPreserveRecoveryMetadata(t *testing.T) {
	_, service, router, _, _ := newImageBatchTestService(t)
	service.workerStarted = true
	service.config.Profiles[0].PromptPrefix = "visual style"
	service.config.Profiles[0].NegativePrompt = "avoid artifacts"
	body := []byte(`{"request_id":"snapshot","session_id":"session-a","prompt":"raw prompt","negative_prompt":"raw negative","count":2,"width":96,"seed":8}`)
	response := imageTestHTTP(router, "POST", "/api/images/jobs", body, "application/json")
	require.Equal(t, 202, response.Code, response.Body.String())
	service.mu.Lock()
	summary := service.jobs[0].Generation
	service.jobs = append(service.jobs, &imageJob{ID: "other", Status: "completed", SessionID: "session-b"})
	service.mu.Unlock()
	require.Equal(t, "raw prompt", summary.UserPrompt)
	require.Equal(t, "visual style\nraw prompt", summary.Prompt)
	require.Equal(t, "avoid artifacts\nraw negative", summary.NegativePrompt)
	require.Equal(t, 96, summary.Profile.Width)
	require.Equal(t, 2, summary.Count)
	service.config.Profiles[0].PromptPrefix = "changed later"
	require.Equal(t, "visual style", summary.Profile.PromptPrefix)
	response = imageTestHTTP(router, "GET", "/api/images/jobs?session_id=session-a&request_id=snapshot", nil, "")
	var listed struct {
		Jobs []imageJob `json:"jobs"`
	}
	require.NoError(t, json.Unmarshal(response.Body.Bytes(), &listed))
	require.Len(t, listed.Jobs, 1)
	require.Equal(t, "session-a", listed.Jobs[0].SessionID)
}

func TestImageBatchCountSeedAndCacheBoundsFailBeforeNativeWork(t *testing.T) {
	_, _, router, events, _ := newImageBatchTestService(t)
	for _, body := range []string{`{"prompt":"x","count":1001}`, `{"prompt":"x","count":-1}`, `{"prompt":"x","count":2,"seed":9223372036854775807}`} {
		response := imageTestHTTP(router, "POST", "/api/images/jobs", []byte(body), "application/json")
		require.Equal(t, 400, response.Code, response.Body.String())
	}
	require.Empty(t, events.snapshot())
	config := defaultImageConfig(t.TempDir())
	require.Equal(t, 256, config.ConditioningCacheMiB)
	for _, limit := range []int{0, 8192} {
		config.ConditioningCacheMiB = limit
		require.NoError(t, validateImageConfig(config))
	}
	for _, limit := range []int{-1, 8193} {
		config.ConditioningCacheMiB = limit
		require.Error(t, validateImageConfig(config))
	}
}

func TestImageVariationLineageDoesNotSilentlyAddReferenceConditioning(t *testing.T) {
	_, service, router, _, runner := newImageBatchTestService(t)
	parent := imageLifecycleJob(service, "parent")
	require.NoError(t, service.generate(parent))
	child := imageLifecycleJob(service, "variation")
	child.Request.Count = 2
	child.Request.ParentAssetID = parent.Result.AssetID
	require.NoError(t, service.generate(child))
	require.Len(t, child.Results, 2)
	for _, result := range child.Results {
		require.Equal(t, parent.Result.AssetID, result.ParentAssetID)
		response := imageTestHTTP(router, "GET", "/api/images/assets/"+result.AssetID, nil, "")
		require.Equal(t, 200, response.Code)
	}
	require.Empty(t, child.Generation.ReferenceAssetIDs)
	runner.mu.Lock()
	calls := append([]imagegen.Request(nil), runner.calls...)
	runner.mu.Unlock()
	for _, request := range calls {
		require.Empty(t, request.ReferenceImages)
	}
}

func TestImageBatchNativeSeries(t *testing.T) {
	for _, seed := range []int64{-1, 41} {
		_, service, router, events, runner := newImageBatchTestService(t)
		runner.base.status = &imagegen.RunnerStatus{Ready: true, Revision: "test", RAMBudgetSupported: true, ImageSeriesSupported: true}
		job := imageLifecycleJob(service, "")
		job.Request.Count, job.Request.Seed = 3, &seed
		if seed >= 0 {
			job.SessionID = "chat"
			job.Request.ExecutionMode = "simultaneous"
		}
		// Observe the API while the same runner is still active, before it
		// starts the next seed. The final job snapshot alone can hide batching.
		var visible []int
		var progressAtSave []int
		runner.afterSave = func(_ int) {
			response := imageTestHTTP(router, "GET", "/api/images/jobs", nil, "")
			var listed struct {
				Jobs []imageJob `json:"jobs"`
			}
			if response.Code == 200 && json.Unmarshal(response.Body.Bytes(), &listed) == nil && len(listed.Jobs) == 1 {
				visible = append(visible, len(listed.Jobs[0].Results))
				progressAtSave = append(progressAtSave, listed.Jobs[0].Progress.BatchIndex)
			}
		}
		job, err := service.enqueue(job)
		require.NoError(t, err)
		waitImageBatchTerminal(t, service, job)
		service.mu.Lock()
		results := append([]imageAsset(nil), job.Results...)
		status, problem, index := job.Status, job.Error, job.Progress.BatchIndex
		service.mu.Unlock()
		require.Equal(t, "completed", status, problem)
		require.Len(t, results, 3)
		require.Equal(t, 3, index)
		require.Equal(t, []int{1, 2, 3}, visible)
		require.Equal(t, visible, progressAtSave)
		used := map[int64]bool{}
		for i, r := range results {
			require.False(t, used[r.Seed])
			used[r.Seed] = true
			if seed >= 0 {
				require.Equal(t, seed+int64(i), r.Seed)
			}
			require.FileExists(t, r.Path)
		}
		require.Len(t, runner.calls, 1)
		require.True(t, runner.calls[0].Series.Sequential)
		require.Equal(t, "exclusive", job.EffectiveMode)
		require.Equal(t, 1, countImageEvent(events, "suspend_text"))
		require.Equal(t, 1, countImageEvent(events, "restore_text"))
	}
}

func TestImageBatchDistinctPromptsUseOneRunner(t *testing.T) {
	_, service, _, events, runner := newImageBatchTestService(t)
	runner.base.status = &imagegen.RunnerStatus{Ready: true, RAMBudgetSupported: true, ImageSeriesSupported: true, ImagePromptSeriesSupported: true}
	job := imageLifecycleJob(service, "")
	job.Request.Prompt = "shared"
	zero := int64(0)
	for i := 0; i < 10; i++ {
		job.Request.Items = append(job.Request.Items, imagePromptItem{Prompt: fmt.Sprintf("scene %d", i), NegativePrompt: fmt.Sprintf("avoid %d", i), Seed: &zero})
	}
	job, err := service.enqueue(job)
	require.NoError(t, err)
	waitImageBatchTerminal(t, service, job)
	require.Equal(t, "completed", job.Status, job.Error)
	require.Len(t, runner.calls, 1)
	require.Equal(t, 1, countImageEvent(events, "restore_text"))
	require.Len(t, job.Results, 10)
	for i, asset := range job.Results {
		require.Equal(t, int64(0), asset.Seed)
		require.Equal(t, i+1, asset.BatchIndex)
		metadata := service.assets[asset.AssetID].Generation
		require.Contains(t, metadata.Prompt, fmt.Sprintf("shared\nscene %d", i))
		require.Contains(t, metadata.NegativePrompt, fmt.Sprintf("avoid %d", i))
		require.Equal(t, metadata.Prompt, runner.calls[0].Series.Prompts[i].Prompt)
	}
}

func TestImageBatchRejectsInvalidPromptBeforeStarting(t *testing.T) {
	_, service, _, _, _ := newImageBatchTestService(t)
	job := imageLifecycleJob(service, "")
	job.Request.Items = []imagePromptItem{{Prompt: "first"}, {Prompt: "<lora:test:1>"}}
	_, err := imageGenerationFor(job.Request, job.Profile)
	require.ErrorContains(t, err, "image 2")
	job.Request.Count = 10
	_, err = imageGenerationFor(job.Request, job.Profile)
	require.ErrorContains(t, err, "count")
}

func TestImageRejectsInvalidEffectivePromptBeforeQueue(t *testing.T) {
	_, service, router, events, _ := newImageBatchTestService(t)
	service.config.Profiles[0].PromptPrefix = "prefix"
	for _, request := range []imageJobRequest{
		{Prompt: strings.Repeat("x", 32768)},
		{Prompt: "river", NegativePrompt: "rain\x00snow", Count: 10},
		{Prompt: "river <lora:example:0.5>"},
	} {
		body, err := json.Marshal(request)
		require.NoError(t, err)
		reply := imageTestHTTP(router, "POST", "/api/images/jobs", body, "application/json")
		require.Equal(t, 400, reply.Code)
		require.Contains(t, strings.ToLower(reply.Body.String()), "prompt")
	}
	require.Empty(t, service.jobs)
	require.Empty(t, events.snapshot())
}
