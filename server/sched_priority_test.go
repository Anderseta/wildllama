package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"
	"weak"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/ml"
	"github.com/stretchr/testify/require"
)

func priorityFixture(ctx context.Context, name string, background bool, at time.Time) *LlmRequest {
	options := api.DefaultOptions()
	options.NumCtx = 32
	options.NumGPU = 0
	return &LlmRequest{ctx: ctx, model: &Model{ModelPath: name}, opts: options, background: background, queuedAt: at,
		successCh: make(chan *runnerRef, 1), errCh: make(chan error, 1), contextShift: true}
}

func TestSchedulerPriorityBoundedBurstAndAging(t *testing.T) {
	now := time.Now()
	for _, aged := range []bool{false, true} {
		t.Run(map[bool]string{false: "burst", true: "aged"}[aged], func(t *testing.T) {
			queue := &pendingModelQueue{}
			at := now
			if aged {
				at = now.Add(-pendingAgingTime)
			}
			background := priorityFixture(t.Context(), "background", true, at)
			queue.add(background, now)
			for range 6 {
				queue.add(priorityFixture(t.Context(), "interactive", false, now), now)
			}
			beforeBackground := 0
			for len(queue.requests) > 0 {
				if queue.take(now, nil) == background {
					break
				}
				beforeBackground++
			}
			if aged {
				require.Equal(t, 1, beforeBackground)
			} else {
				require.Equal(t, pendingInteractiveBurst, beforeBackground)
			}
		})
	}
}

func TestSchedulerPriorityBoundedCompatibleGrouping(t *testing.T) {
	now := time.Now()
	first := priorityFixture(t.Context(), "A", false, now)
	queue := &pendingModelQueue{previous: modelAffinity(first)}
	oldest := priorityFixture(t.Context(), "B", false, now)
	second := priorityFixture(t.Context(), "A", false, now)
	third := priorityFixture(t.Context(), "A", false, now)
	queue.requests = []*LlmRequest{oldest, second, third}
	resident := &loadedRunnerSnapshot{byKey: map[string]*runnerRef{"A": {}}}
	require.Same(t, second, queue.take(now, resident))
	queue.previous = modelAffinity(second)
	require.Same(t, oldest, queue.take(now, resident), "a resident model may not repeatedly overtake an older request")
	queue.previous = modelAffinity(oldest)
	require.Same(t, third, queue.take(now, resident))

	changed := priorityFixture(t.Context(), "A", false, now)
	changed.opts.NumCtx = 64
	queue = &pendingModelQueue{previous: modelAffinity(first), requests: []*LlmRequest{oldest, changed, second}}
	require.Same(t, oldest, queue.take(now, resident), "a queued model configuration change fences later reuse")
	queue = &pendingModelQueue{previous: modelAffinity(first), requests: []*LlmRequest{oldest, second}}
	oldest.queuedAt = now.Add(-pendingAgingTime)
	require.Same(t, oldest, queue.take(now, resident), "an aged request may not be bypassed for cache affinity")
}

func TestSchedulerPriorityAfterCancellationsAndArrivals(t *testing.T) {
	s := &Scheduler{pendingReqCh: make(chan *LlmRequest, 8)}
	queue := &pendingModelQueue{}
	defer s.discardPendingQueue(queue)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	now := time.Now()
	add := func(ctx context.Context, name string, background bool, at time.Time) *LlmRequest {
		req := priorityFixture(ctx, name, background, at)
		require.True(t, s.reservePendingSlot(req))
		s.pendingReqCh <- req
		return req
	}
	pop := func(want *LlmRequest) {
		t.Helper()
		require.Same(t, want, s.nextPendingRequest(t.Context(), queue))
		require.Equal(t, s.pendingOwned.Load(), s.pendingBacklog.Load())
	}
	a := add(t.Context(), "chat", false, now)
	add(ctx, "cancelled", true, now)
	b := add(t.Context(), "chat", false, now)
	c := add(t.Context(), "chat", false, now)
	pop(a)
	cancel()
	pop(b)
	require.Equal(t, int64(1), s.pendingOwned.Load())
	aged := add(t.Context(), "index", true, now.Add(-pendingAgingTime))
	d := add(t.Context(), "index", true, now)
	pop(aged)
	pop(c)
	e := add(t.Context(), "index", true, now)
	f := add(t.Context(), "chat", false, now)
	pop(f)
	pop(d)
	pop(e)
	require.Zero(t, s.pendingOwned.Load())
}

func TestSchedulerPriorityHeadIsConfigurationFence(t *testing.T) {
	now := time.Now()
	resident := &loadedRunnerSnapshot{byKey: map[string]*runnerRef{"A": {}}}
	first := priorityFixture(t.Context(), "A", false, now)
	changed := priorityFixture(t.Context(), "A", false, now)
	changed.opts.NumCtx *= 2
	queue := &pendingModelQueue{previous: modelAffinity(first)}
	queue.add(changed, now)
	queue.add(first, now)
	require.Same(t, changed, queue.take(now, resident))
	require.Same(t, first, queue.take(now, resident))
}

// Measure dispatch after a load, with distinct waiting callers and profiles.
// Admission and actual runner health/placement checks run outside this path.
func BenchmarkSchedulerPendingDispatch(b *testing.B) {
	for _, tc := range []struct {
		name  string
		depth int
		mixed bool
	}{
		{"one", 1, false},
		{"chat", 32, false},
		{"mixed", 32, true},
		{"backlog", 128, false},
	} {
		b.Run(tc.name, func(b *testing.B) {
			ctx := b.Context()
			s := &Scheduler{pendingReqCh: make(chan *LlmRequest, tc.depth)}
			s.loadedSnapshot.Store(&loadedRunnerSnapshot{byKey: map[string]*runnerRef{"A": {}, "B": {}}})
			queue := &pendingModelQueue{requests: make([]*LlmRequest, 0, tc.depth)}
			waiting := make([]*LlmRequest, tc.depth)
			for i := range waiting {
				caller, cancel := context.WithCancel(ctx)
				b.Cleanup(cancel)
				background := tc.mixed && i%3 == 0
				name := "A"
				if tc.mixed && i%2 == 0 {
					name = "B"
				}
				req := priorityFixture(caller, name, background, time.Now())
				req.modelKey = name
				req.opts.RunnerEnv = map[string]string{
					"LLAMA_ARG_FLASH_ATTN": "on", "OLLAMA_NUM_PARALLEL": "1",
					"WILDLLAMA_MOE_FILE_EXPERTS": "warm", "WILDLLAMA_MOE_PINNED_ROUTE": "1",
					"WILDLLAMA_KV_CACHE_PAGING": "1", "WILDLLAMA_FP8_KV": "1",
					"WILDLLAMA_MTP_SELECTIVE_CATCHUP": "1", "WILDLLAMA_MTP_BLOCK_VERIFY": "1",
				}
				waiting[i] = req
			}
			b.ReportAllocs()
			for b.Loop() {
				for _, req := range waiting {
					if !s.reservePendingSlot(req) {
						b.Fatal("no pending slot")
					}
					s.pendingReqCh <- req
				}
				for range waiting {
					queue.previous = modelAffinity(s.nextPendingRequest(ctx, queue))
				}
			}
		})
	}
}

func TestSchedulerPriorityAdmittedKeys(t *testing.T) {
	for _, tc := range []struct {
		name, key       string
		resident, other *Model
	}{
		{
			"split", "first\x00second\x00third",
			&Model{ModelPath: "first", ModelShardPaths: []string{"second", "third"}},
			&Model{ModelPath: "first", ModelShardPaths: []string{"third", "second"}},
		},
		{
			"manifest", "manifest:one",
			&Model{ManifestDigest: "one", Digest: "shared"},
			&Model{ManifestDigest: "two", Digest: "shared"},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := &Scheduler{pendingReqCh: make(chan *LlmRequest, 4)}
			ctx := api.WithRequestPriority(t.Context(), true)
			opts := api.DefaultOptions()
			opts.NumGPU, opts.NumCtx = 0, 4096
			for _, m := range []*Model{tc.resident, tc.other, tc.resident, tc.resident} {
				_, failed := s.getRunner(ctx, m, opts, nil, false, false, nil)
				require.Empty(t, failed)
			}
			queue := &pendingModelQueue{}
			first := s.nextPendingRequest(ctx, queue)
			require.Equal(t, tc.key, modelAffinity(first).key)
			s.loadedSnapshot.Store(&loadedRunnerSnapshot{byKey: map[string]*runnerRef{tc.key: {}}})
			for _, want := range []*Model{tc.resident, tc.other, tc.resident} {
				queue.previous = modelAffinity(first)
				first = s.nextPendingRequest(ctx, queue)
				require.Same(t, want, first.model)
			}
			require.Zero(t, s.pendingOwned.Load())
		})
	}
}

func BenchmarkSchedulerRequestRouting(b *testing.B) {
	const depth = 32
	ctx := api.WithRequestPriority(b.Context(), true)
	opts := api.DefaultOptions()
	opts.NumGPU, opts.NumCtx = 0, 4096
	for _, kind := range []string{"single", "split", "manifest"} {
		b.Run(kind, func(b *testing.B) {
			s := &Scheduler{pendingReqCh: make(chan *LlmRequest, depth)}
			resident := &loadedRunnerSnapshot{byKey: make(map[string]*runnerRef)}
			var models [8]*Model
			for i := range models {
				m := &Model{ModelPath: fmt.Sprintf("blobs/sha256-%064x", i)}
				switch kind {
				case "split":
					for j := 1; j < 8; j++ {
						m.ModelShardPaths = append(m.ModelShardPaths, fmt.Sprintf("blobs/sha256-%064x", i*8+j+8))
					}
				case "manifest":
					m.ModelPath, m.ManifestDigest = "", fmt.Sprintf("%064x", i)
				}
				models[i] = m
				resident.byKey[schedulerModelKey(m)] = &runnerRef{}
			}
			queue := &pendingModelQueue{requests: make([]*LlmRequest, 0, depth)}
			b.ReportAllocs()
			for b.Loop() {
				s.loadedSnapshot.Store(nil)
				for i := range depth {
					_, failed := s.getRunner(ctx, models[i%len(models)], opts, nil, false, false, nil)
					if len(failed) != 0 {
						b.Fatal(<-failed)
					}
				}
				// The models become resident while requests wait for placement.
				s.loadedSnapshot.Store(resident)
				for range depth {
					queue.previous = modelAffinity(s.nextPendingRequest(ctx, queue))
				}
			}
		})
	}
}

func TestSchedulerAffinityReleasesPreviousModel(t *testing.T) {
	now := time.Now()
	queue := &pendingModelQueue{}
	previous := func() weak.Pointer[Model] {
		request := priorityFixture(t.Context(), "A", false, now)
		request.model.AdapterPaths = []string{"adapter"}
		queue.previous = modelAffinity(request)
		return weak.Make(request.model)
	}()
	runtime.GC()
	require.Nil(t, previous.Value(), "an idle queue must not retain the previous model")
	next := priorityFixture(t.Context(), "A", false, now)
	next.model.AdapterPaths = []string{"adapter"}
	require.True(t, queue.previous.compatibleOptions(next))
}

func TestSchedulerGroupingRequiresTheSameProfileDraft(t *testing.T) {
	now := time.Now()
	path := filepath.Join(t.TempDir(), "draft-mtp.gguf")
	request := func() *LlmRequest {
		req := priorityFixture(t.Context(), "A", false, now)
		req.model.DraftPath = path
		f, err := os.Open(path)
		require.NoError(t, err)
		info, err := f.Stat()
		require.NoError(t, f.Close())
		require.NoError(t, err)
		req.model.profileDraft = &profileDraftBinding{base: &Model{ModelPath: "A"}, file: info}
		return req
	}
	require.NoError(t, os.WriteFile(path, []byte("v1"), 0600))
	var queue pendingModelQueue
	base := func() weak.Pointer[Model] {
		previous := request()
		queue.previous = modelAffinity(previous)
		return weak.Make(previous.model.profileDraft.base)
	}()
	runtime.GC()
	require.Nil(t, base.Value(), "affinity must not retain the model through its draft")
	matching := request()
	require.True(t, queue.previous.compatibleOptions(matching))
	timeStamp := matching.model.profileDraft.file.ModTime()
	require.NoError(t, os.Rename(path, path+".old"))
	require.NoError(t, os.WriteFile(path, []byte("v2"), 0600))
	require.NoError(t, os.Chtimes(path, timeStamp, timeStamp))
	changed := request()
	oldest := priorityFixture(t.Context(), "B", false, now)
	queue.requests = []*LlmRequest{oldest, changed, matching}
	resident := &loadedRunnerSnapshot{byKey: map[string]*runnerRef{"A": {}}}
	require.Same(t, oldest, queue.take(now, resident), "a draft reload must not overtake a waiting model")
}

func TestSchedulerGroupingPreservesRecoveredPromptDimensions(t *testing.T) {
	now := time.Now()
	recovering := func() *LlmRequest {
		req := priorityFixture(t.Context(), "A", false, now)
		req.numCtxAuto, req.numBatchAuto = true, true
		req.opts.HostKVRecovery = true
		return req
	}
	previous := modelAffinity(recovering())
	next := recovering()
	require.True(t, previous.compatibleOptions(next))
	next.opts.NumCtx *= 2
	require.False(t, previous.compatibleOptions(next), "a prepared prompt cannot use a different context")
	next = recovering()
	next.opts.NumBatch /= 2
	require.False(t, previous.compatibleOptions(next), "recovery keeps the admitted batch")
}

func TestSchedulerGroupingAndReuseAgreeAfterRecovery(t *testing.T) {
	now := time.Now()
	loaded := priorityFixture(t.Context(), "A", false, now)
	loaded.opts.HostKVRecovery = true
	physical := loaded.opts.NumUbatch
	loaded.opts.OriginalUbatch, loaded.opts.NumUbatch = &physical, 32
	previous := modelAffinity(loaded)
	runner := &runnerRef{Options: &loaded.opts, llama: &mockLlm{}, contextShift: true}
	runner.model.Store(loaded.model)

	next := priorityFixture(t.Context(), "A", false, now)
	next.model.AdapterPaths, next.model.ProjectorPaths = []string{}, []string{}
	require.True(t, previous.compatibleOptions(next))
	require.True(t, runner.matchesRequestLocked(next))
	next.opts.NumUbatch = 128
	require.False(t, previous.compatibleOptions(next))
	require.False(t, runner.matchesRequestLocked(next))
}

func TestSchedulerGroupingNeverChangesMemoryDraftOrAdapterRequirements(t *testing.T) {
	now := time.Now()
	first := priorityFixture(t.Context(), "A", false, now)
	for _, change := range []struct {
		name  string
		apply func(*LlmRequest)
	}{
		{"context", func(r *LlmRequest) { r.opts.NumCtx = 64 }},
		{"batch", func(r *LlmRequest) { r.opts.NumBatch++ }},
		{"vram", func(r *LlmRequest) { v := 256; r.opts.GPUVRAMLimitMiB = &v }},
		{"ram", func(r *LlmRequest) { r.opts.RunnerEnv = map[string]string{"LLAMA_ARG_CACHE_RAM": "64"} }},
		{"draft", func(r *LlmRequest) { r.model.DraftPath = "different" }},
		{"adapter", func(r *LlmRequest) { r.model.AdapterPaths = []string{"different"} }},
		{"shift", func(r *LlmRequest) { r.contextShift = false }},
		{"template", func(r *LlmRequest) { r.disableJinja = true }},
	} {
		t.Run(change.name, func(t *testing.T) {
			next := priorityFixture(t.Context(), "A", false, now)
			change.apply(next)
			affinity := modelAffinity(first)
			require.False(t, affinity.compatibleOptions(next))
		})
	}
}

func TestSchedulerReusesCancelledSlotsDuringSlowLoad(t *testing.T) {
	t.Setenv("OLLAMA_MAX_QUEUE", "3")
	s := InitScheduler(t.Context())
	opts := api.DefaultOptions()
	opts.NumGPU = 0
	add := func(ctx context.Context, name string) {
		t.Helper()
		_, failed := s.getRunner(ctx, &Model{ModelPath: name}, opts, nil, false, false, nil)
		require.Empty(t, failed, "slot unavailable for %s", name)
	}
	queue := &pendingModelQueue{}
	defer s.discardPendingQueue(queue)
	waiting, cancelWindow := context.WithCancel(t.Context())
	defer cancelWindow()
	incoming, cancelChannel := context.WithCancel(t.Context())
	defer cancelChannel()
	add(t.Context(), "loading")
	add(waiting, "cancelled-in-window")
	add(t.Context(), "first")
	require.Equal(t, "loading", s.nextPendingRequest(t.Context(), queue).model.ModelPath)
	add(incoming, "cancelled-in-channel")
	cancelWindow()
	cancelChannel()
	add(t.Context(), "second")
	add(t.Context(), "third")
	_, full := s.getRunner(t.Context(), &Model{ModelPath: "fourth"}, opts, nil, false, false, nil)
	require.Len(t, full, 1)
	require.ErrorIs(t, <-full, ErrMaxQueue)
	require.Equal(t, int64(3), s.pendingOwned.Load())
	for _, name := range []string{"first", "second", "third"} {
		require.Equal(t, name, s.nextPendingRequest(t.Context(), queue).model.ModelPath)
	}
	require.Zero(t, s.pendingOwned.Load())
	require.Zero(t, s.pendingBacklog.Load())
}

func TestSchedulerReorderWindowRetainsOriginalAdmissionBoundAndCancellation(t *testing.T) {
	t.Setenv("OLLAMA_MAX_QUEUE", "2")
	scheduler := InitScheduler(t.Context())
	options := api.DefaultOptions()
	options.NumGPU = 0
	options.NumCtx = 32
	firstCtx, cancelFirst := context.WithCancel(t.Context())
	defer cancelFirst()
	_, failed := scheduler.getRunner(firstCtx, &Model{ModelPath: "A"}, options, nil, false, false, nil)
	require.Empty(t, failed)
	_, failed = scheduler.getRunner(t.Context(), &Model{ModelPath: "B"}, options, nil, false, false, nil)
	require.Empty(t, failed)
	queue := &pendingModelQueue{}
	defer scheduler.discardPendingQueue(queue)
	cancelFirst()
	selected := scheduler.nextPendingRequest(t.Context(), queue)
	require.Equal(t, "B", selected.model.ModelPath)
	require.Zero(t, scheduler.pendingOwned.Load(), "cancelled queued work releases its admission slot")
	for _, name := range []string{"C", "D"} {
		_, failed = scheduler.getRunner(t.Context(), &Model{ModelPath: name}, options, nil, false, false, nil)
		require.Empty(t, failed)
	}
	selected = scheduler.nextPendingRequest(t.Context(), queue)
	require.Equal(t, "C", selected.model.ModelPath)
	require.Len(t, queue.requests, 1)
	require.Empty(t, scheduler.pendingReqCh)
	_, failed = scheduler.getRunner(t.Context(), &Model{ModelPath: "E"}, options, nil, false, false, nil)
	require.Empty(t, failed)
	_, failed = scheduler.getRunner(t.Context(), &Model{ModelPath: "F"}, options, nil, false, false, nil)
	require.ErrorIs(t, <-failed, ErrMaxQueue)
	require.Equal(t, int64(2), scheduler.pendingOwned.Load(), "channel plus reorder window remain bounded")
}

func TestSchedulerPrioritySelectsChatBeforeQueuedBackgroundLoad(t *testing.T) {
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "1")
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	scheduler := InitScheduler(ctx)
	scheduler.getSystemInfoFn = func() ml.SystemInfo { return ml.SystemInfo{} }
	order := make(chan string, 4)
	scheduler.loadFn = func(request *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
		order <- request.model.ModelPath
		return false
	}
	background := priorityFixture(ctx, "index-model", true, time.Now())
	chat := priorityFixture(ctx, "chat-model", false, time.Now())
	scheduler.pendingReqCh <- background
	scheduler.pendingReqCh <- chat
	done := make(chan struct{})
	go func() { defer close(done); scheduler.processPending(ctx) }()
	select {
	case first := <-order:
		require.Equal(t, "chat-model", first)
	case <-time.After(time.Second):
		t.Fatal("scheduler did not select chat")
	}
	select {
	case second := <-order:
		require.Equal(t, "index-model", second)
	case <-time.After(time.Second):
		t.Fatal("background request was starved")
	}
	cancel()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("scheduler did not stop")
	}
}

func TestSchedulerShutdownRejectsBacklogAndIncomingWithoutLeakingQueueSlots(t *testing.T) {
	t.Setenv("OLLAMA_MAX_QUEUE", "2")
	scheduler := InitScheduler(t.Context())
	options := api.DefaultOptions()
	options.NumCtx = 32
	options.NumGPU = 0
	_, active := scheduler.getRunner(t.Context(), &Model{ModelPath: "A"}, options, nil, false, false, nil)
	_, backlog := scheduler.getRunner(t.Context(), &Model{ModelPath: "B"}, options, nil, false, false, nil)
	queue := &pendingModelQueue{}
	require.Equal(t, "A", scheduler.nextPendingRequest(t.Context(), queue).model.ModelPath)
	_, incoming := scheduler.getRunner(t.Context(), &Model{ModelPath: "C"}, options, nil, false, false, nil)
	scheduler.discardPendingQueue(queue)
	require.Empty(t, active, "active native work is handled separately from queued work")
	require.ErrorIs(t, <-backlog, context.Canceled)
	require.ErrorIs(t, <-incoming, context.Canceled)
	require.Zero(t, scheduler.pendingOwned.Load())
	require.Zero(t, scheduler.pendingBacklog.Load())
	require.Empty(t, scheduler.pendingReqCh)
}

func TestSchedulerShutdownBlocksLateAdmission(t *testing.T) {
	s, runner, req := acquireTestRunner(t)
	ctx, cancel := context.WithCancel(t.Context())
	s.stopping = ctx.Done()
	cancel()
	s.processPending(ctx) // the last queue drain has already run

	for _, model := range []*Model{req.model, {ModelPath: "cold"}} {
		ready, failed := s.getRunner(t.Context(), model, req.opts, nil, false, false, nil)
		require.Empty(t, ready)
		require.Len(t, failed, 1, "late request would have no scheduler left to serve it")
		require.ErrorIs(t, <-failed, context.Canceled)
	}
	require.Zero(t, runner.refCount)
	require.Zero(t, s.pendingOwned.Load())
	require.Empty(t, s.pendingReqCh)
}

func TestInferencePriorityReachesSchedulerThroughRequestContext(t *testing.T) {
	for _, test := range []struct {
		path, header string
		interactive  bool
	}{{"/api/chat", "", true}, {"/api/embed", "", false}, {"/api/chat", "background", false}, {"/api/embed", "interactive", true}} {
		t.Run(test.path+test.header, func(t *testing.T) {
			server := &Server{}
			router := gin.New()
			router.Use(server.inferenceGuard())
			router.POST(test.path, func(c *gin.Context) {
				interactive, specified := api.RequestPriority(c.Request.Context())
				c.JSON(200, gin.H{"interactive": interactive, "specified": specified})
			})
			request := httptest.NewRequest(http.MethodPost, test.path, nil)
			request.Header.Set("X-Wildgoose-Priority", test.header)
			response := httptest.NewRecorder()
			router.ServeHTTP(response, request)
			var value struct {
				Interactive bool `json:"interactive"`
				Specified   bool `json:"specified"`
			}
			require.NoError(t, json.Unmarshal(response.Body.Bytes(), &value))
			require.True(t, value.Specified)
			require.Equal(t, test.interactive, value.Interactive)
		})
	}
}
