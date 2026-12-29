package server

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

func acquireTestRunner(t *testing.T) (*Scheduler, *runnerRef, *LlmRequest) {
	t.Helper()
	opts := api.DefaultOptions()
	opts.NumCtx = 32
	m := &Model{ModelPath: "cancel-test-model"}
	r := withModel(&runnerRef{llama: &mockLlm{}, Options: &opts, contextShift: true}, m)
	s := InitScheduler(t.Context())
	s.loaded[schedulerModelKey(m)] = r
	s.publishLoadedSnapshotLocked()
	req := &LlmRequest{ctx: t.Context(), model: m, opts: opts}
	return s, r, req
}

func TestSchedulerReacquireClearsIdleDeadline(t *testing.T) {
	s, runner, req := acquireTestRunner(t)
	runner.expireTimer = time.AfterFunc(time.Minute, func() {})
	defer runner.expireTimer.Stop()
	runner.expiresAt = time.Now().Add(time.Minute)
	keepAlive := &api.Duration{Duration: time.Hour}
	start := time.Now()
	ready, _ := s.getRunner(req.ctx, req.model, req.opts, keepAlive, false, false, nil)
	if len(ready) != 1 {
		t.Fatal("failed to acquire resident runner")
	}
	if expires := s.loadedModels()[0].expiresAt; expires.Before(start.Add(keepAlive.Duration)) {
		t.Errorf("busy model still reports its previous idle deadline %v", expires)
	}
}

func TestSchedulerReloadsMLXLaunchOptions(t *testing.T) {
	for _, test := range []struct {
		name                string
		oldGPU, newGPU, ctx int
		reload              bool
	}{
		{"auto to CPU", -1, 0, 32, true},
		{"CPU to auto", 0, -1, 32, true},
		{"smaller context", -1, -1, 16, true},
		{"larger context", -1, -1, 64, true},
		{"same placement", -1, 12, 32, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			model := &Model{ManifestDigest: "mlx-child"}
			model.Config.ModelFormat = "safetensors"
			opts := api.DefaultOptions()
			opts.NumGPU, opts.NumCtx = test.oldGPU, 32
			runner := withModel(&runnerRef{llama: &mockLlm{}, Options: &opts}, model)
			req := &LlmRequest{model: model, opts: opts}
			req.opts.NumGPU, req.opts.NumCtx = test.newGPU, test.ctx
			req.opts.NumBatch++ // GGUF-only settings must not force an MLX reload
			if got := runner.needsReload(t.Context(), req); got != test.reload {
				t.Fatalf("reload=%v want %v", got, test.reload)
			}
		})
	}
}

func TestSchedulerReloadsChatTemplateMode(t *testing.T) {
	for _, rendered := range []bool{true, false} {
		s := InitScheduler(t.Context())
		scenario := newScenarioRequest(t, t.Context(), "shared-weights", 1, nil, nil)
		defer scenario.ctxDone()
		if rendered {
			scenario.req.model.Config.Renderer = "qwen3.5"
		}
		s.newServerFn = scenario.newServer
		s.load(scenario.req, getSystemInfoFn(), nil, false)
		select {
		case <-scenario.req.successCh:
		case err := <-scenario.req.errCh:
			t.Fatal(err)
		case <-time.After(time.Second):
			t.Fatal("mock load blocked")
		}
		other := *scenario.req.model
		if rendered {
			other.Config.Renderer = ""
		} else {
			other.Config.Parser = "qwen3.5"
		}
		ready, failed := s.getRunner(t.Context(), &other, scenario.req.opts, nil, false, false, nil)
		if len(ready) != 0 || len(failed) != 0 || len(s.pendingReqCh) != 1 {
			t.Errorf("reused a runner with incompatible --no-jinja mode (original rendered=%v)", rendered)
		}
	}
}

type shutdownBlockingRunner struct {
	mockLlm
	stage   string
	started chan struct{}
}

func (r *shutdownBlockingRunner) block(ctx context.Context, stage string) error {
	if r.stage != stage {
		return nil
	}
	close(r.started)
	<-ctx.Done()
	return ctx.Err()
}

func (r *shutdownBlockingRunner) Ping(ctx context.Context) error { return r.block(ctx, "ping") }
func (r *shutdownBlockingRunner) Load(ctx context.Context, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) ([]ml.DeviceID, error) {
	return nil, r.block(ctx, "load")
}
func (r *shutdownBlockingRunner) WaitUntilRunning(ctx context.Context) error {
	return r.block(ctx, "ready")
}

func TestSchedulerCancelledConstructionClosesBeforeLoad(t *testing.T) {
	for _, reason := range []string{"request", "shutdown"} {
		t.Run(reason, func(t *testing.T) {
			ctx, stop := context.WithCancel(t.Context())
			defer stop()
			s := InitScheduler(ctx)
			defer s.unloadAllRunners()
			scenario := newScenarioRequest(t, t.Context(), "cancel", 1, nil, nil)
			defer scenario.ctxDone()
			req := scenario.req
			req.opts.NumGPU = 0
			backend := &shutdownBlockingRunner{mockLlm: mockLlm{modelPath: req.model.ModelPath}, stage: "load", started: make(chan struct{})}
			s.newServerFn = func(ml.SystemInfo, []ml.DeviceInfo, string, *gguf.Model, []string, []string, api.Options, int, llm.LlamaServerConfig) (llm.LlamaServer, error) {
				if reason == "request" {
					scenario.ctxDone()
				} else {
					stop()
				}
				return backend, nil
			}
			if s.load(req, ml.SystemInfo{}, nil, false) {
				t.Fatal("cancelled construction requested an eviction")
			}
			select {
			case <-backend.started:
				t.Error("called Load after cancellation during backend construction")
			default:
			}
			if !backend.closeCalled.Load() || len(s.loadedModels()) != 0 || len(req.successCh) != 0 {
				t.Fatal("cancelled backend not fully retired")
			}
			if reason == "shutdown" && (len(req.errCh) != 1 || !errors.Is(<-req.errCh, context.Canceled)) {
				t.Fatal("shutdown did not reject the live caller")
			}
		})
	}
}

func TestSchedulerShutdownInterruptsRunnerOperations(t *testing.T) {
	for _, stage := range []string{"ping", "load", "ready"} {
		t.Run(stage, func(t *testing.T) {
			ctx, stop := context.WithCancel(t.Context())
			defer stop()
			request, cancel := context.WithCancel(t.Context())
			defer cancel()
			s := InitScheduler(ctx)
			req := priorityFixture(request, "shutdown", false, time.Now())
			backend := &shutdownBlockingRunner{mockLlm: mockLlm{modelPath: req.model.ModelPath}, stage: stage, started: make(chan struct{})}
			done := make(chan error, 1)
			go func() {
				ready, failed := req.successCh, req.errCh
				if stage == "ping" {
					s.loaded[req.model.ModelPath] = withModel(&runnerRef{llama: backend, Options: &req.opts, contextShift: true}, req.model)
					s.publishLoadedSnapshotLocked()
					ready, failed = s.getRunner(request, req.model, req.opts, nil, false, false, nil)
				} else {
					s.activeLoading = backend
					s.load(req, ml.SystemInfo{}, nil, false)
				}
				select {
				case <-ready:
					done <- errors.New("shutdown published a runner")
				case err := <-failed:
					done <- err
				case <-request.Done():
					done <- request.Err()
				}
			}()
			select {
			case <-backend.started:
			case <-time.After(time.Second):
				t.Fatal("backend operation never started")
			}
			stop()
			select {
			case err := <-done:
				if !errors.Is(err, context.Canceled) || request.Err() != nil {
					t.Fatalf("shutdown result=%v, request=%v", err, request.Err())
				}
			case <-time.After(time.Second):
				t.Fatal("backend operation ignored scheduler shutdown")
			}
		})
	}
}

func TestRunnerReloadWaitHonorsCancellation(t *testing.T) {
	_, runner, req := acquireTestRunner(t)
	runner.refMu.Lock()
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan bool, 1)
	go func() { done <- runner.needsReload(ctx, req) }()
	cancel()
	select {
	case <-done:
	case <-time.After(time.Second):
		runner.refMu.Unlock()
		<-done
		t.Fatal("cancelled request blocked on a loading runner mutex")
	}
	runner.refMu.Unlock()
}

func TestLoadedRunnerRequestDeadlineDuringLongLoad(t *testing.T) {
	s, runner, req := acquireTestRunner(t)
	runner.refMu.Lock() // held across WaitUntilRunning by the real loader
	defer runner.refMu.Unlock()
	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Millisecond)
	defer cancel()
	done := make(chan error, 1)
	go func() {
		success, failed := s.getRunner(ctx, req.model, req.opts, nil, false, false, nil)
		select {
		case <-success:
			done <- errors.New("deadline request acquired loading runner")
		case err := <-failed:
			done <- err
		}
	}()
	select {
	case err := <-done:
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("error = %v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("deadline waited for model load to release its reference mutex")
	}
	if runner.refCount != 0 || len(s.pendingReqCh) != 0 {
		t.Fatal("timed out request left pending model work")
	}
}

func TestLoadedModelMetadataLookupDoesNotWaitForGlobalLoadMutex(t *testing.T) {
	s, _, req := acquireTestRunner(t)
	req.model.Name = "metadata-loaded-model"
	s.loadedMu.Lock()
	defer s.loadedMu.Unlock()
	done := make(chan []*Model, 1)
	go func() { done <- s.loadedModelsForName(model.ParseName(req.model.Name), "") }()
	select {
	case got := <-done:
		if len(got) != 1 || got[0] != req.model {
			t.Fatalf("models=%+v", got)
		}
	case <-time.After(time.Second):
		t.Fatal("metadata lookup blocked behind unrelated model construction")
	}
}

func TestLoadedRunnerLookupDoesNotWaitForOtherModelLoad(t *testing.T) {
	s, runner, req := acquireTestRunner(t)
	s.loadedMu.Lock()
	done := make(chan error, 1)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	go func() {
		ready, failed := s.getRunner(ctx, req.model, req.opts, nil, false, false, nil)
		select {
		case got := <-ready:
			if got != runner {
				done <- errors.New("wrong loaded runner")
				return
			}
			done <- nil
		case err := <-failed:
			done <- err
		case <-ctx.Done():
			done <- ctx.Err()
		}
	}()
	select {
	case err := <-done:
		s.loadedMu.Unlock()
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(time.Second):
		s.loadedMu.Unlock()
		cancel()
		<-done
		t.Fatal("ready model request blocked behind another model's loadedMu")
	}
}

type acquireBlockingPing struct {
	mockLlm
	started chan struct{}
	finish  chan struct{}
	once    sync.Once
}

func (r *acquireBlockingPing) Ping(ctx context.Context) error {
	r.once.Do(func() { close(r.started) })
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-r.finish:
		return nil
	}
}

func TestRunnerPingDoesNotHoldReferenceMutex(t *testing.T) {
	_, runner, req := acquireTestRunner(t)
	ping := &acquireBlockingPing{started: make(chan struct{}), finish: make(chan struct{})}
	runner.llama = ping
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan bool, 1)
	go func() { done <- runner.needsReload(ctx, req) }()
	<-ping.started
	locked := runner.refMu.TryLock()
	if locked {
		runner.refMu.Unlock()
	}
	cancel()
	<-done
	if !locked {
		t.Fatal("runner Ping holds refMu and blocks cancellation/unload/other requests")
	}
}

func TestCancelledRunnerRequestNeverQueuedOrReserved(t *testing.T) {
	for _, loaded := range []bool{false, true} {
		t.Run(map[bool]string{false: "cold", true: "loaded"}[loaded], func(t *testing.T) {
			s, runner, req := acquireTestRunner(t)
			if !loaded {
				delete(s.loaded, schedulerModelKey(req.model))
				s.publishLoadedSnapshotLocked()
			}
			ctx, cancel := context.WithCancel(t.Context())
			cancel()
			success, failure := s.getRunner(ctx, req.model, req.opts, nil, false, false, nil)
			select {
			case err := <-failure:
				if !errors.Is(err, context.Canceled) {
					t.Fatalf("error = %v", err)
				}
			default:
				t.Fatal("missing cancellation error")
			}
			if len(success) != 0 || len(s.pendingReqCh) != 0 || runner.refCount != 0 {
				t.Fatal("cancelled request reserved or queued model work")
			}
		})
	}
}

func TestRunnerUnloadedDuringPingIsNotReserved(t *testing.T) {
	s, runner, req := acquireTestRunner(t)
	ping := &acquireBlockingPing{started: make(chan struct{}), finish: make(chan struct{})}
	runner.llama = ping
	done := make(chan struct{})
	var success chan *runnerRef
	go func() {
		success, _ = s.getRunner(t.Context(), req.model, req.opts, nil, false, false, nil)
		close(done)
	}()
	<-ping.started
	runner.refMu.Lock()
	runner.unloaded = true
	runner.model.Store(nil)
	runner.Options = nil
	runner.refMu.Unlock()
	close(ping.finish)
	<-done
	if len(success) != 0 || runner.refCount != 0 || len(s.pendingReqCh) != 1 {
		t.Fatal("unloaded runner was reused after its in-flight health check")
	}
}

func TestRunnerReservationRevalidatesAfterHealthCheck(t *testing.T) {
	s, runner, req := acquireTestRunner(t)
	if runner.needsReload(t.Context(), req) {
		t.Fatal("healthy fixture needs reload")
	}
	runner.refMu.Lock()
	runner.unloaded = true
	runner.model.Store(nil)
	runner.Options = nil
	runner.refMu.Unlock()
	if req.useLoadedRunner(runner, s) || runner.refCount != 0 {
		t.Fatal("stale health check allowed reservation of an unloaded runner")
	}
}

func TestRunnerIdleWaitCancelsWhileLoadLockHeld(t *testing.T) {
	s, runner, _ := acquireTestRunner(t)
	runner.refMu.Lock()
	defer runner.refMu.Unlock()
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan bool, 1)
	go func() { _, ok := s.expireIdleRunner(t.Context(), ctx, runner); done <- ok }()
	cancel()
	select {
	case ok := <-done:
		if ok {
			t.Fatal("cancelled waiter expired runner")
		}
	case <-time.After(time.Second):
		t.Fatal("idle waiter stuck behind load mutex")
	}
}

func TestContextMutexConcurrentWaiters(t *testing.T) {
	var mutex contextMutex
	mutex.Lock()
	var wg sync.WaitGroup
	var protected int
	for range 32 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if !mutex.lockContext(t.Context(), t.Context()) {
				return
			}
			protected++
			mutex.Unlock()
		}()
	}
	mutex.Unlock()
	wg.Wait()
	if protected != 32 {
		t.Fatalf("only %d waiters completed", protected)
	}
}
