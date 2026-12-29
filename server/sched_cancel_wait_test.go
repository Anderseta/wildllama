package server

import (
	"context"
	"path/filepath"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/ml"
	"github.com/stretchr/testify/require"
)

func idleWaitStarted(t *testing.T, runner *runnerRef) {
	t.Helper()
	require.Eventually(t, func() bool {
		runner.refMu.Lock()
		defer runner.refMu.Unlock()
		return runner.idleCh != nil
	}, time.Second, time.Millisecond)
}

func idleFixture(t *testing.T, references uint) (*Scheduler, *runnerRef) {
	t.Helper()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	s := InitScheduler(t.Context())
	opts := api.DefaultOptions()
	runner := &runnerRef{modelKey: "active-A", modelPath: "active-A", refCount: references,
		sessionDuration: time.Hour, Options: &opts, llama: &mockLlm{modelPath: "active-A"}}
	runner.model.Store(&Model{ModelPath: "active-A"})
	s.loaded[runner.modelKey] = runner
	return s, runner
}

func TestSchedulerCancelledEvictionDoesNotBlockNextLoad(t *testing.T) {
	testSchedulerCancelledEviction(t, false)
}

func TestSchedulerEvictsFirstAvailableRunner(t *testing.T) {
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "2")
	s, busy := idleFixture(t, 1)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	opts := api.DefaultOptions()
	opts.NumGPU = 0
	other := &runnerRef{modelKey: "other-B", modelPath: "other-B", refCount: 1,
		sessionDuration: 2 * time.Hour, Options: &opts, llama: &mockLlm{modelPath: "other-B"}}
	other.model.Store(&Model{ModelPath: other.modelPath})
	s.loaded[other.modelKey] = other
	s.getSystemInfoFn = func() ml.SystemInfo { return ml.SystemInfo{} }
	loaded := make(chan struct{}, 1)
	s.loadFn = func(*LlmRequest, ml.SystemInfo, []ml.DeviceInfo, bool) bool {
		loaded <- struct{}{}
		return false
	}
	pendingDone, completedDone := make(chan struct{}), make(chan struct{})
	go func() { defer close(pendingDone); s.processPending(ctx) }()
	go func() { defer close(completedDone); s.processCompleted(ctx) }()
	defer func() { cancel(); <-pendingDone; <-completedDone; s.unloadAllRunners() }()
	s.pendingReqCh <- &LlmRequest{ctx: ctx, model: &Model{ModelPath: "next-C"}, opts: opts, errCh: make(chan error, 1)}
	idleWaitStarted(t, busy)
	// The longer keep-alive finishes first. The short one is still streaming.
	s.finishedReqCh <- &LlmRequest{assigned: other}
	select {
	case <-loaded:
	case <-time.After(time.Second):
		t.Fatal("pending model stuck behind a busy stream despite an idle alternative")
	}
	require.False(t, busy.llama.(*mockLlm).closeCalled.Load())
	require.True(t, other.llama.(*mockLlm).closeCalled.Load())
}

func TestSchedulerRechecksEvictionAtQueueHandoff(t *testing.T) {
	for _, change := range []string{"reacquired", "slot freed", "still idle"} {
		t.Run(change, func(t *testing.T) {
			t.Setenv("OLLAMA_MAX_LOADED_MODELS", "2")
			synctest.Test(t, func(t *testing.T) {
				s, preferred := idleFixture(t, 0)
				other := &runnerRef{modelKey: "other-B", llama: &mockLlm{}, sessionDuration: 2 * time.Hour}
				s.loaded[other.modelKey] = other
				s.expiredCh = make(chan *runnerRef, 1)
				s.expiredCh <- &runnerRef{} // The consumer is busy with an earlier expiration.
				s.getSystemInfoFn = func() ml.SystemInfo { return ml.SystemInfo{} }
				loaded := make(chan struct{}, 1)
				s.loadFn = func(*LlmRequest, ml.SystemInfo, []ml.DeviceInfo, bool) bool {
					loaded <- struct{}{}
					return false
				}
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				s.pendingReqCh <- priorityFixture(ctx, "next-C", false, time.Now())
				go s.processPending(ctx)
				synctest.Wait()
				require.Empty(t, s.pendingReqCh)
				require.False(t, preferred.evicting)
				switch change {
				case "reacquired":
					preferred.refMu.Lock()
					preferred.refCount++
					preferred.refMu.Unlock()
				case "slot freed":
					s.unloadExpiredRunner(other)
				}
				<-s.expiredCh
				time.Sleep(20 * time.Millisecond) // advance the blocked enqueue retry
				synctest.Wait()
				switch change {
				case "slot freed":
					require.Empty(t, s.expiredCh, "a slot is already free")
					require.Len(t, loaded, 1)
				case "reacquired":
					require.Len(t, s.expiredCh, 1, "the idle alternative must not wait for a new stream")
					require.Same(t, other, <-s.expiredCh)
				default:
					require.Len(t, s.expiredCh, 1)
					require.Same(t, preferred, <-s.expiredCh)
					return
				}
				require.False(t, preferred.evicting)
				require.Equal(t, time.Hour, preferred.sessionDuration)
			})
		})
	}
}

func TestSchedulerSelectsIdleRunnerDuringStartup(t *testing.T) {
	s, starting := idleFixture(t, 0)
	starting.loading = true
	starting.publishStatusLocked()
	starting.refMu.Lock() // held by WaitUntilRunning
	defer starting.refMu.Unlock()
	idle := &runnerRef{modelKey: "idle", sessionDuration: 2 * time.Hour}
	s.loaded[idle.modelKey] = idle
	ctx, cancel := context.WithTimeout(t.Context(), 250*time.Millisecond)
	defer cancel()
	require.Same(t, idle, s.availableRunnerToUnload(ctx, ctx, 2))
}

func TestSchedulerFirstIdleAfterConcurrentStartups(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s, slow := idleFixture(t, 0)
		fast := &runnerRef{modelKey: "fast", sessionDuration: 2 * time.Hour}
		s.loaded[fast.modelKey] = fast
		for _, r := range []*runnerRef{slow, fast} {
			r.loading = true
			r.publishStatusLocked()
			r.refMu.Lock()
		}
		defer slow.refMu.Unlock()
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		selected := make(chan *runnerRef, 1)
		go func() { selected <- s.availableRunnerToUnload(ctx, ctx, 2) }()
		synctest.Wait()
		require.Empty(t, selected)
		fast.loading = false
		fast.publishStatusLocked()
		fast.refMu.Unlock()
		s.idleChanged <- struct{}{}
		synctest.Wait()
		require.Len(t, selected, 1)
		require.Same(t, fast, <-selected)
	})
}

func TestSchedulerPlacementHandoffCancellation(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		s, runner := idleFixture(t, 0)
		s.loadedMu.Lock() // a different runner is being removed
		defer s.loadedMu.Unlock()
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		done := make(chan bool, 1)
		go func() {
			_, ok := s.claimExpiration(t.Context(), ctx, runner, 1)
			done <- ok
		}()
		synctest.Wait()
		require.True(t, runner.refMu.TryLock(), "blocked handoff must not block resident requests")
		runner.refMu.Unlock()
		cancel()
		synctest.Wait()
		require.Len(t, done, 1)
		require.False(t, <-done)
		require.Empty(t, s.expiredCh)
		require.False(t, runner.evicting)
		require.Equal(t, time.Hour, runner.sessionDuration)
	})
}

func TestSchedulerReconsidersPlacementAfterConcurrentUnload(t *testing.T) {
	s, busy := idleFixture(t, 1)
	// Another runner expires after victim selection while the loop is waiting.
	other := &runnerRef{modelKey: "other-B", refCount: 1, sessionDuration: 2 * time.Hour}
	s.loaded[other.modelKey] = other
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	picked := make(chan *runnerRef, 1)
	go func() { picked <- s.availableRunnerToUnload(ctx, ctx, 2) }()
	idleWaitStarted(t, busy)
	s.loadedMu.Lock()
	delete(s.loaded, other.modelKey)
	s.loadedMu.Unlock()
	s.unloadedCh <- struct{}{}
	select {
	case runner := <-picked:
		require.Nil(t, runner)
	case <-time.After(time.Second):
		t.Fatal("the pending loop missed an already freed model slot")
	}
}

func TestSchedulerRetryPolicyFailureReleasesLoader(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	s := InitScheduler(t.Context())
	loader := &mockLlm{modelPath: "retry-A"}
	s.activeLoading = loader
	s.activeStatus = &loadedModel{loading: true}
	s.publishLoadedSnapshotLocked()
	opts := api.DefaultOptions()
	exclusive := true
	opts.GPUExclusive = &exclusive
	opts.NumCtx = 4096
	req := &LlmRequest{ctx: t.Context(), model: &Model{ModelPath: loader.modelPath}, opts: opts, errCh: make(chan error, 1)}
	// The new device scan failed after a previous load requested eviction.
	require.False(t, s.load(req, ml.SystemInfo{}, nil, false))
	require.Len(t, req.errCh, 1)
	require.True(t, loader.closeCalled.Load())
	require.Nil(t, s.activeLoading)
	require.Nil(t, s.activeStatus)
	require.Empty(t, s.loadedModels())
}

func TestSchedulerOrphanedLoaderCannotCrashOrServeNextRequest(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("OLLAMA_MODELS", dir)
	for _, samePath := range []bool{false, true} {
		s := InitScheduler(t.Context())
		next := filepath.Join(dir, "missing.gguf")
		previous := filepath.Join(dir, "orphan.gguf")
		if samePath {
			previous = next
		}
		loader := &mockLlm{modelPath: previous}
		s.activeLoading = loader
		s.activeStatus = &loadedModel{loading: true, model: &Model{ModelPath: previous}}
		s.publishLoadedSnapshotLocked()
		req := &LlmRequest{ctx: t.Context(), model: &Model{ModelPath: next}, opts: api.DefaultOptions(),
			errCh: make(chan error, 1), successCh: make(chan *runnerRef, 1)}
		require.False(t, s.load(req, ml.SystemInfo{}, nil, false))
		require.True(t, loader.closeCalled.Load())
		require.Nil(t, s.activeLoading)
		require.Empty(t, s.loadedModels())
		require.Empty(t, req.successCh)
		require.Len(t, req.errCh, 1)
		require.ErrorContains(t, <-req.errCh, "missing.gguf")
	}
}

func TestSchedulerProfileChangeFencesNewReservationsUntilCancelled(t *testing.T) {
	t.Setenv("OLLAMA_MAX_QUEUE", "4")
	s, runner, req := acquireTestRunner(t)
	runner.refCount = 1
	runner.sessionDuration = time.Hour
	changeCtx, cancelChange := context.WithCancel(t.Context())
	defer cancelChange()
	change := req.opts
	change.NumBatch++
	s.getRunner(changeCtx, req.model, change, nil, false, false, nil)
	ctx, stop := context.WithCancel(t.Context())
	done := make(chan struct{})
	go func() { defer close(done); s.processPending(ctx) }()
	defer func() {
		stop()
		select {
		case <-done:
		case <-time.After(time.Second):
			t.Error("pending loop did not stop")
		}
	}()
	idleWaitStarted(t, runner)

	// A probe which started before the change must still recheck on grant.
	req.successCh = make(chan *runnerRef, 1)
	require.False(t, req.useLoadedRunner(runner, s))
	// Repeated hits on the old profile must not keep refCount positive forever.
	success, failure := s.getRunner(ctx, req.model, req.opts, nil, false, false, nil)
	require.Empty(t, success, "a later request overtook the waiting profile change")
	require.Empty(t, failure)
	require.Equal(t, int64(1), s.pendingOwned.Load())
	cancelChange()
	select {
	case got := <-success:
		require.Same(t, runner, got)
	case err := <-failure:
		t.Fatal(err)
	case <-time.After(time.Second):
		t.Fatal("cancelling the profile change left the runner blocked")
	}
	runner.refMu.Lock()
	defer runner.refMu.Unlock()
	require.Equal(t, uint(2), runner.refCount)
	require.Equal(t, time.Hour, runner.sessionDuration)
	require.False(t, runner.evicting)
	require.Empty(t, s.expiredCh)
	require.Zero(t, s.pendingOwned.Load())
}

func TestSchedulerCancelledReloadDoesNotPrioritizeAnotherReload(t *testing.T) {
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "2")
	t.Setenv("OLLAMA_MAX_QUEUE", "4")
	synctest.Test(t, func(t *testing.T) {
		s, runner, req := acquireTestRunner(t)
		runner.refCount = 1
		ctx, stop := context.WithCancel(t.Context())
		defer stop()
		s.getSystemInfoFn = func() ml.SystemInfo { return ml.SystemInfo{} }
		loads := make(chan string, 1)
		s.loadFn = func(r *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
			loads <- r.model.ModelPath
			return false
		}
		reload := func(ctx context.Context) *LlmRequest {
			r := priorityFixture(ctx, req.model.ModelPath, false, time.Now())
			r.opts.NumBatch++
			return r
		}
		first, cancel := context.WithCancel(ctx)
		defer cancel()
		s.pendingReqCh <- reload(first)
		go s.processPending(ctx)
		synctest.Wait()
		require.Same(t, runner, s.pendingReload.Load())
		// The older request fits alongside this busy model. A second
		// profile change cannot use that model without evicting it first.
		s.pendingReqCh <- priorityFixture(ctx, "older", false, time.Now())
		s.pendingReqCh <- reload(ctx)
		cancel()
		synctest.Wait()
		require.Len(t, loads, 1, "a cancelled reload granted priority to a second incompatible request")
		require.Equal(t, "older", <-loads)
	})
}

func TestSchedulerShutdownRejectsDequeuedRequest(t *testing.T) {
	for _, stage := range []string{"ping", "busy", "unload"} {
		t.Run(stage, func(t *testing.T) {
			t.Setenv("OLLAMA_MAX_QUEUE", "2")
			s, runner, req := acquireTestRunner(t)
			ctx, stop := context.WithCancel(t.Context())
			defer stop()
			s.stopping = ctx.Done()
			req.successCh = make(chan *runnerRef, 1)
			req.errCh = make(chan error, 1)
			ping := &acquireBlockingPing{started: make(chan struct{}), finish: make(chan struct{})}
			defer close(ping.finish)
			runner.llama = ping
			if stage != "ping" {
				req.opts.NumCtx++ // force a reload of the same model
			}
			if stage == "busy" {
				runner.refCount = 1
			}
			before := runner.refCount
			require.True(t, s.reservePendingSlot(req))
			s.pendingReqCh <- req
			done := make(chan struct{})
			go func() { defer close(done); s.processPending(ctx) }()
			switch stage {
			case "ping":
				select {
				case <-ping.started:
				case <-time.After(time.Second):
					t.Fatal("pending health check never started")
				}
			case "busy":
				idleWaitStarted(t, runner)
			case "unload":
				select {
				case <-s.expiredCh:
				case <-time.After(time.Second):
					t.Fatal("pending unload never started")
				}
			}
			stop()
			select {
			case <-done:
			case <-time.After(time.Second):
				t.Fatal("pending loop did not stop")
			}
			require.NoError(t, req.ctx.Err(), "the HTTP request is still live")
			require.Len(t, req.errCh, 1)
			require.ErrorIs(t, <-req.errCh, context.Canceled)
			require.Empty(t, req.successCh)
			require.Zero(t, s.pendingOwned.Load())
			require.Equal(t, before, runner.refCount)
		})
	}
}

func TestSchedulerCancelledOOMEvictionDoesNotBlockNextLoad(t *testing.T) {
	testSchedulerCancelledEviction(t, true)
}

func testSchedulerCancelledEviction(t *testing.T, oom bool) {
	t.Helper()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "2")
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	s := InitScheduler(ctx)
	s.getSystemInfoFn = func() ml.SystemInfo { return ml.SystemInfo{} }
	opts := api.DefaultOptions()
	opts.NumGPU = 0
	active := &runnerRef{modelKey: "active-A", modelPath: "active-A", refCount: 1,
		sessionDuration: time.Hour, Options: &opts}
	s.loaded[active.modelKey] = active
	makeRequest := func(requestCtx context.Context, path string) *LlmRequest {
		return &LlmRequest{ctx: requestCtx, model: &Model{ModelPath: path}, opts: opts,
			successCh: make(chan *runnerRef, 1), errCh: make(chan error, 1)}
	}
	firstCtx, cancelFirst := context.WithCancel(ctx)
	defer cancelFirst()
	first := makeRequest(firstCtx, "pending-B")
	first.oomRetryAttempted = oom
	next := makeRequest(ctx, "pending-C")
	loadedNext := make(chan struct{}, 1)
	s.loadFn = func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
		if req == first {
			return true // B needs A's memory, which cannot unload while active.
		}
		if req == next {
			loadedNext <- struct{}{}
		}
		return false // C fits alongside A and does not need an unload.
	}
	done := make(chan struct{})
	go func() { defer close(done); s.processPending(ctx) }()
	t.Cleanup(func() {
		cancel()
		select {
		case <-done:
		case <-time.After(time.Second):
			t.Error("scheduler did not stop")
		}
	})
	s.pendingReqCh <- first
	idleWaitStarted(t, active)
	cancelFirst()
	s.pendingReqCh <- next
	select {
	case <-loadedNext:
	case <-time.After(250 * time.Millisecond):
		t.Fatal("cancelled eviction request blocked a later model that fits without eviction")
	}
	active.refMu.Lock()
	require.Equal(t, time.Hour, active.sessionDuration)
	active.refMu.Unlock()
	require.Empty(t, s.expiredCh)
}

func TestSchedulerCancellationWinsBeforeIdleExpiration(t *testing.T) {
	s, runner := idleFixture(t, 1)
	requestCtx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan bool, 1)
	go func() { _, ok := s.expireIdleRunner(t.Context(), requestCtx, runner); done <- ok }()
	idleWaitStarted(t, runner)
	runner.refMu.Lock()
	runner.refCount = 0
	runner.notifyIdleLocked()
	cancel()
	runner.refMu.Unlock()
	select {
	case ok := <-done:
		require.False(t, ok)
	case <-time.After(time.Second):
		t.Fatal("idle/cancel race did not stop")
	}
	require.Equal(t, time.Hour, runner.sessionDuration)
	require.Empty(t, s.expiredCh)
}

func TestSchedulerCancelledLoaderCleanupPreservesOtherModel(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	s := InitScheduler(t.Context())
	loader := &mockLlm{modelPath: "other-A"}
	s.activeLoading = loader
	s.discardPendingLoading(&LlmRequest{model: &Model{ModelPath: "cancelled-B"}})
	require.Same(t, loader, s.activeLoading)
	require.False(t, loader.closeCalled.Load())
}

func TestSchedulerCancellationDuringPlacement(t *testing.T) {
	for _, phase := range []string{"memory accounting", "eviction selection"} {
		t.Run(phase, func(t *testing.T) {
			s, runner := idleFixture(t, 0)
			runner.refMu.Lock() // an unrelated runner is still loading
			defer runner.refMu.Unlock()
			requestCtx, cancel := context.WithCancel(t.Context())
			defer cancel()
			done := make(chan struct{})
			go func() {
				defer close(done)
				if phase == "memory accounting" {
					s.updateFreeSpace(t.Context(), requestCtx, []ml.DeviceInfo{{}})
				} else if got := s.findRunnerToUnload(t.Context(), requestCtx); got != nil {
					t.Errorf("cancelled placement selected a runner")
				}
			}()
			require.Eventually(t, func() bool {
				runner.refMu.waitMu.Lock()
				defer runner.refMu.waitMu.Unlock()
				return runner.refMu.waitCh != nil
			}, time.Second, time.Millisecond)
			cancel()
			select {
			case <-done:
			case <-time.After(time.Second):
				t.Fatal("cancelled placement still blocked on a loading runner")
			}
		})
	}
}

func TestSchedulerCancellationDuringDiscoveryDoesNotStartLoading(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "2")
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	requestCtx, cancelRequest := context.WithCancel(ctx)
	defer cancelRequest()
	s := InitScheduler(ctx)
	s.getSystemInfoFn = func() ml.SystemInfo { return ml.SystemInfo{} }
	discovered := make(chan struct{})
	s.getGpuFn = func(scanCtx context.Context, _ []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		close(discovered)
		<-scanCtx.Done()
		return nil
	}
	loads := make(chan struct{}, 1)
	s.loadFn = func(*LlmRequest, ml.SystemInfo, []ml.DeviceInfo, bool) bool {
		loads <- struct{}{}
		return false
	}
	done := make(chan struct{})
	go func() { defer close(done); s.processPending(ctx) }()
	opts := api.DefaultOptions()
	s.pendingReqCh <- &LlmRequest{ctx: requestCtx, model: &Model{ModelPath: "cancelled-A"}, opts: opts}
	select {
	case <-discovered:
	case <-time.After(time.Second):
		t.Fatal("discovery did not start")
	}
	cancelRequest()
	// A marker request passes the loop only after the cancelled request was skipped.
	s.pendingReqCh <- &LlmRequest{ctx: ctx, model: &Model{ModelPath: "marker-B"}, opts: api.Options{Runner: api.Runner{NumGPU: 0}}}
	select {
	case <-loads:
	case <-time.After(time.Second):
		t.Fatal("next request did not proceed")
	}
	cancel()
	<-done
	require.Empty(t, loads, "cancelled discovery started a model load")
}

func TestSchedulerCancelledWaitPreservesUpdatedAndExplicitUnloadPolicy(t *testing.T) {
	for _, duration := range []time.Duration{3 * time.Hour, 0} {
		t.Run(duration.String(), func(t *testing.T) {
			s, runner := idleFixture(t, 1)
			requestCtx, cancel := context.WithCancel(t.Context())
			defer cancel()
			done := make(chan bool, 1)
			go func() { _, ok := s.expireIdleRunner(t.Context(), requestCtx, runner); done <- ok }()
			idleWaitStarted(t, runner)
			if duration == 0 {
				s.expireRunner(runner.model.Load())
			} else {
				runner.refMu.Lock()
				runner.sessionDuration = duration
				runner.refMu.Unlock()
			}
			cancel()
			select {
			case ok := <-done:
				require.False(t, ok)
			case <-time.After(time.Second):
				t.Fatal("cancelled wait did not stop")
			}
			runner.refMu.Lock()
			require.Equal(t, duration, runner.sessionDuration)
			runner.refMu.Unlock()
			require.Empty(t, s.expiredCh)
		})
	}
}

func TestSchedulerIdleWaitObservesBothRequestAndServerDeadline(t *testing.T) {
	for _, server := range []bool{false, true} {
		t.Run(map[bool]string{false: "request", true: "server"}[server], func(t *testing.T) {
			s, runner := idleFixture(t, 1)
			deadline, cancel := context.WithTimeout(t.Context(), 20*time.Millisecond)
			defer cancel()
			ctx, requestCtx := context.Context(t.Context()), context.Context(t.Context())
			if server {
				ctx = deadline
			} else {
				requestCtx = deadline
			}
			enqueued, ok := s.expireIdleRunner(ctx, requestCtx, runner)
			require.False(t, enqueued)
			require.False(t, ok)
			require.Equal(t, time.Hour, runner.sessionDuration)
			require.Empty(t, s.expiredCh)
		})
	}
}

func TestSchedulerIdleWaitRechecksNewReferenceBeforeExpiration(t *testing.T) {
	s, runner := idleFixture(t, 1)
	done := make(chan bool, 1)
	go func() { enqueued, ok := s.expireIdleRunner(t.Context(), t.Context(), runner); done <- enqueued && ok }()
	idleWaitStarted(t, runner)
	runner.refMu.Lock()
	runner.refCount = 0
	runner.notifyIdleLocked()
	runner.refCount = 1 // A new request acquired A before the waiting request resumes.
	runner.refMu.Unlock()
	idleWaitStarted(t, runner)
	require.Empty(t, s.expiredCh)
	runner.refMu.Lock()
	require.Equal(t, time.Hour, runner.sessionDuration)
	runner.refCount = 0
	runner.notifyIdleLocked()
	runner.refMu.Unlock()
	select {
	case ok := <-done:
		require.True(t, ok)
	case <-time.After(time.Second):
		t.Fatal("idle model was never expired")
	}
	require.Len(t, s.expiredCh, 1)
}

func TestSchedulerCancelledFullExpirationQueueDoesNotChangePolicyOrHoldLock(t *testing.T) {
	s, runner := idleFixture(t, 0)
	s.expiredCh = make(chan *runnerRef, 1)
	s.expiredCh <- &runnerRef{}
	runner.expireTimer = time.NewTimer(time.Hour)
	defer runner.expireTimer.Stop()
	original := runner.expireTimer
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Millisecond)
	defer cancel()
	done := make(chan bool, 1)
	go func() { _, ok := s.expireIdleRunner(t.Context(), ctx, runner); done <- ok }()
	runner.refMu.Lock()
	require.Equal(t, time.Hour, runner.sessionDuration)
	runner.refMu.Unlock()
	select {
	case ok := <-done:
		require.False(t, ok)
	case <-time.After(time.Second):
		t.Fatal("full queue did not observe cancellation")
	}
	require.Equal(t, time.Hour, runner.sessionDuration)
	require.Same(t, original, runner.expireTimer)
}

func TestSchedulerCompletedReferencesNotifyIdleOnceAndUnloadNormally(t *testing.T) {
	s, runner := idleFixture(t, 2)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	completed := make(chan struct{})
	go func() { defer close(completed); s.processCompleted(ctx) }()
	t.Cleanup(func() { cancel(); <-completed })
	done := make(chan bool, 1)
	go func() { enqueued, ok := s.expireIdleRunner(ctx, t.Context(), runner); done <- enqueued && ok }()
	idleWaitStarted(t, runner)
	s.finishedReqCh <- &LlmRequest{model: runner.model.Load(), assigned: runner}
	require.Eventually(t, func() bool { runner.refMu.Lock(); defer runner.refMu.Unlock(); return runner.refCount == 1 }, time.Second, time.Millisecond)
	require.Empty(t, done)
	s.finishedReqCh <- &LlmRequest{model: runner.model.Load(), assigned: runner}
	select {
	case ok := <-done:
		require.True(t, ok)
	case <-time.After(time.Second):
		t.Fatal("idle notification was lost")
	}
	select {
	case <-s.unloadedCh:
	case <-time.After(time.Second):
		t.Fatal("idle model was not unloaded")
	}
	runner.refMu.Lock()
	require.True(t, runner.unloaded)
	require.Nil(t, runner.idleCh)
	runner.refMu.Unlock()
	require.True(t, runner.llama.(*mockLlm).closeCalled.Load())
}

func TestSchedulerBulkCancellationPreservesBusyAndIdleModels(t *testing.T) {
	s, busy := idleFixture(t, 1)
	opts := api.DefaultOptions()
	idle := &runnerRef{modelKey: "idle-B", Options: &opts, sessionDuration: 2 * time.Hour}
	s.loaded[idle.modelKey] = idle
	requestCtx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan bool, 1)
	go func() { done <- s.evictAllAndWait(t.Context(), requestCtx, "new-C") }()
	idleWaitStarted(t, busy)
	cancel()
	select {
	case ok := <-done:
		require.False(t, ok)
	case <-time.After(time.Second):
		t.Fatal("bulk wait ignored cancellation")
	}
	require.Equal(t, time.Hour, busy.sessionDuration)
	require.Equal(t, 2*time.Hour, idle.sessionDuration)
	require.Empty(t, s.expiredCh)
}

func TestSchedulerCancelledRetryClosesOnlyItsPendingLoader(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	s := InitScheduler(ctx)
	s.getSystemInfoFn = func() ml.SystemInfo { return ml.SystemInfo{} }
	requestCtx, cancelRequest := context.WithCancel(ctx)
	loader := &mockLlm{modelPath: "cancelled-A"}
	nextSeen := make(chan struct{}, 1)
	loads := 0
	s.loadFn = func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
		if req.model.ModelPath == "cancelled-A" {
			loads++
			s.loadedMu.Lock()
			s.activeLoading = loader
			s.loadedMu.Unlock()
			cancelRequest()
			return true
		}
		nextSeen <- struct{}{}
		return false
	}
	done := make(chan struct{})
	go func() { defer close(done); s.processPending(ctx) }()
	t.Cleanup(func() { cancel(); <-done })
	opts := api.DefaultOptions()
	opts.NumGPU = 0
	s.pendingReqCh <- &LlmRequest{ctx: requestCtx, model: &Model{ModelPath: "cancelled-A"}, opts: opts}
	s.pendingReqCh <- &LlmRequest{ctx: ctx, model: &Model{ModelPath: "next-B"}, opts: opts}
	select {
	case <-nextSeen:
	case <-time.After(time.Second):
		t.Fatal("cancelled load retry blocked next request")
	}
	require.Equal(t, 1, loads)
	require.True(t, loader.closeCalled.Load())
	s.loadedMu.Lock()
	require.Nil(t, s.activeLoading)
	s.loadedMu.Unlock()
}
