package server

import (
	"context"
	"testing"
	"time"

	"github.com/ollama/ollama/ml"
	"github.com/stretchr/testify/require"
)

func TestFreeSpaceIgnoresRunnerRetiredAfterSnapshot(t *testing.T) {
	dev := ml.DeviceID{Library: "CUDA", ID: "1"}
	gpus := []ml.DeviceInfo{{DeviceID: dev, TotalMemory: 1000, FreeMemory: 950}}
	s, runner := idleFixture(t, 0)
	runner.llama = &mockLlm{vramByGPU: map[ml.DeviceID]uint64{dev: 800}}
	runner.refMu.Lock()
	done := make(chan struct{})
	go func() {
		defer close(done)
		s.updateFreeSpace(t.Context(), t.Context(), gpus)
	}()
	func() {
		defer runner.refMu.Unlock()
		// The calculation has copied the registry but cannot read the runner yet.
		require.Eventually(t, func() bool {
			runner.refMu.waitMu.Lock()
			defer runner.refMu.waitMu.Unlock()
			return runner.refMu.waitCh != nil
		}, time.Second, time.Millisecond)
		s.loadedMu.Lock()
		runner.unload()
		delete(s.loaded, runner.modelKey)
		s.loadedMu.Unlock()
	}()
	<-done
	require.Equal(t, uint64(950), gpus[0].FreeMemory)
}

func TestSchedulerCPUOnlyDefersAutomaticGPUDiscovery(t *testing.T) {
	type placement struct {
		scans, devices int
		limit          uint64
	}
	for _, tc := range []struct {
		limit    string
		cpu, gpu uint64
	}{{"0", 3, 6}, {"2", 2, 2}} {
		t.Run(tc.limit, func(t *testing.T) {
			t.Setenv("OLLAMA_MAX_LOADED_MODELS", tc.limit)
			ctx, cancel := context.WithCancel(t.Context())
			s := InitScheduler(ctx)
			scans := 0
			s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
				scans++
				return []ml.DeviceInfo{{}, {}}
			}
			s.getSystemInfoFn = func() ml.SystemInfo { return ml.SystemInfo{} }
			loaded := make(chan placement, 1)
			s.loadFn = func(_ *LlmRequest, _ ml.SystemInfo, gpus []ml.DeviceInfo, _ bool) bool {
				loaded <- placement{scans, len(gpus), s.runnerLimit.Load()}
				return false
			}
			done := make(chan struct{})
			go func() { defer close(done); s.processPending(ctx) }()
			defer func() { cancel(); <-done }()
			check := func(name string, numGPU int, want placement) {
				t.Helper()
				req := priorityFixture(ctx, name, false, time.Now())
				req.opts.NumGPU = numGPU
				s.pendingReqCh <- req
				select {
				case got := <-loaded:
					require.Equal(t, want, got)
				case <-time.After(time.Second):
					t.Fatal("placement stalled")
				}
			}
			check("cpu", 0, placement{0, 0, tc.cpu})
			check("gpu", -1, placement{1, 2, tc.gpu})
			check("cpu-again", 0, placement{1, 0, tc.gpu})
		})
	}
}

func TestSchedulerCPUOnlyPreservesAutomaticCapacity(t *testing.T) {
	for _, numGPU := range []int{0, -1} {
		t.Setenv("OLLAMA_MAX_LOADED_MODELS", "0")
		s, old := idleFixture(t, 0)
		for _, name := range []string{"second", "third"} {
			s.loaded[name] = &runnerRef{modelKey: name, Options: old.Options, llama: &mockLlm{}}
		}
		s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
			if numGPU == 0 {
				t.Error("CPU-only placement called GPU discovery")
			}
			return []ml.DeviceInfo{{}}
		}
		s.getSystemInfoFn = func() ml.SystemInfo { return ml.SystemInfo{} }
		loaded := make(chan struct{}, 1)
		s.loadFn = func(*LlmRequest, ml.SystemInfo, []ml.DeviceInfo, bool) bool {
			loaded <- struct{}{}
			return false
		}
		ctx, cancel := context.WithCancel(t.Context())
		done := make(chan struct{})
		go func() { defer close(done); s.processPending(ctx) }()
		req := priorityFixture(ctx, "fourth", false, time.Now())
		req.opts.NumGPU = numGPU
		s.pendingReqCh <- req
		select {
		case <-s.expiredCh:
		case <-loaded:
			t.Error("admitted a fourth runner before freeing a slot")
		case <-time.After(time.Second):
			t.Error("placement stalled")
		}
		cancel()
		<-done
	}
}

func TestSchedulerAdmissionDuringDriverRecovery(t *testing.T) {
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "2")
	s, old := idleFixture(t, 0)
	device := ml.DeviceID{Library: "CUDA", ID: "0"}
	old.discreteGPUs, old.gpus, old.vramSize = true, []ml.DeviceID{device}, 800
	parked, release := make(chan struct{}), make(chan struct{})
	ctx, stop := context.WithCancel(t.Context())
	defer stop()
	s.lifetime, s.stopping = ctx, ctx.Done()
	s.getSystemInfoFn = func() ml.SystemInfo { return ml.SystemInfo{} }
	s.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		// The baseline still sees the resident runner. Hold the driver's
		// recovery sample after removal until the test releases it.
		if len(runners) != 0 && old.llama.(*mockLlm).closeCalled.Load() {
			close(parked)
			select {
			case <-ctx.Done():
			case <-release:
			}
		}
		free := uint64(100)
		select {
		case <-release:
			free = 900
		default:
		}
		return []ml.DeviceInfo{{DeviceID: device, TotalMemory: 1000, FreeMemory: free}}
	}
	loaded := make(chan string, 3)
	s.loadFn = func(req *LlmRequest, _ ml.SystemInfo, gpus []ml.DeviceInfo, _ bool) bool {
		if len(gpus) != 0 && gpus[0].FreeMemory != 900 {
			t.Errorf("admitted model with stale GPU memory: %d", gpus[0].FreeMemory)
		}
		loaded <- req.model.ModelPath
		return false
	}
	removed, done := make(chan struct{}), make(chan struct{})
	go func() { defer close(removed); s.unloadExpiredRunner(old) }()
	go func() { defer close(done); s.processPending(ctx) }()
	defer func() { stop(); <-removed; <-done }()
	select {
	case <-parked:
	case <-time.After(2 * time.Second):
		t.Fatal("driver recovery did not start")
	}

	request, cancel := context.WithCancel(ctx)
	defer cancel()
	next := priorityFixture(request, "cancel", false, time.Now())
	next.opts.NumGPU = -1
	s.pendingReqCh <- next
	select {
	case name := <-loaded:
		t.Fatalf("started %s before driver recovery", name)
	case <-time.After(40 * time.Millisecond):
	}
	cancel()
	s.pendingReqCh <- priorityFixture(ctx, "cpu", false, time.Now())
	select {
	case name := <-loaded:
		require.Equal(t, "cpu", name)
	case <-time.After(time.Second):
		t.Fatal("cancelled GPU placement blocked CPU work")
	}
	next = priorityFixture(ctx, "gpu", false, time.Now())
	next.opts.NumGPU = -1
	s.pendingReqCh <- next
	select {
	case name := <-loaded:
		t.Fatalf("started %s before driver recovery", name)
	case <-time.After(40 * time.Millisecond):
	}
	close(release)
	select {
	case name := <-loaded:
		require.Equal(t, "gpu", name)
	case <-time.After(time.Second):
		t.Fatal("placement remained blocked after driver recovery")
	}
}

func TestSchedulerRefreshesPlacementAfterConcurrentUnload(t *testing.T) {
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "3")
	for _, duringScan := range []bool{true, false} {
		s, old := idleFixture(t, 0)
		survivor := &runnerRef{modelKey: "survivor", llama: &mockLlm{}}
		s.loaded[survivor.modelKey] = survivor
		ctx, stop := context.WithCancel(t.Context())
		defer stop()
		s.getSystemInfoFn = func() ml.SystemInfo { return ml.SystemInfo{} }
		s.getGpuFn = func(_ context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
			free := uint64(900)
			if len(runners) == 2 {
				free = 100
				if duringScan {
					s.unloadExpiredRunner(old)
				}
			}
			return []ml.DeviceInfo{{TotalMemory: 1000, FreeMemory: free}}
		}
		loaded := make(chan uint64, 1)
		s.loadFn = func(_ *LlmRequest, _ ml.SystemInfo, gpus []ml.DeviceInfo, _ bool) bool {
			if !duringScan && gpus[0].FreeMemory == 100 {
				s.unloadExpiredRunner(old)
				return true // the old estimate suggested another eviction
			}
			loaded <- gpus[0].FreeMemory
			return false
		}
		done := make(chan struct{})
		go func() { defer close(done); s.processPending(ctx) }()
		next := priorityFixture(ctx, "gpu", false, time.Now())
		next.opts.NumGPU = -1
		s.pendingReqCh <- next
		select {
		case free := <-loaded:
			require.Equal(t, uint64(900), free)
		case <-s.expiredCh:
			t.Fatal("attempted redundant eviction after the other runner already unloaded")
		case <-time.After(time.Second):
			t.Fatal("pending request stalled")
		}
		stop()
		<-done
	}
}

func TestSchedulerRechecksPlacementBeforeConstruction(t *testing.T) {
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "2")
	s, old := idleFixture(t, 0)
	ctx, stop := context.WithCancel(t.Context())
	defer stop()
	next := newScenarioRequest(t, ctx, "new-model", 1, nil, nil)
	defer next.ctxDone()
	next.req.opts.NumGPU = -1
	s.getSystemInfoFn, s.newServerFn = getSystemInfoFn, next.newServer
	s.getGpuFn = func(_ context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		device := ml.DeviceID{Library: "CUDA", ID: "freed"}
		if len(runners) != 0 {
			device.ID = "old-sample"
		}
		return []ml.DeviceInfo{{DeviceID: device, TotalMemory: 1000, FreeMemory: 900}}
	}
	s.loadFn = func(req *LlmRequest, sys ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) bool {
		// Expiration wins the registry lock just before construction.
		if requireFull {
			s.unloadExpiredRunner(old)
		}
		return s.load(req, sys, gpus, requireFull)
	}
	done := make(chan struct{})
	go func() { defer close(done); s.processPending(ctx) }()
	defer func() { stop(); <-done; s.unloadAllRunners() }()
	s.pendingReqCh <- next.req
	select {
	case got := <-next.req.successCh:
		require.Len(t, got.gpus, 1)
		require.Equal(t, "freed", got.gpus[0].ID)
	case err := <-next.req.errCh:
		t.Fatal(err)
	case <-time.After(2 * time.Second):
		t.Fatal("placement failed to retry after a concurrent unload")
	}
}

func TestDiscoveryDeviceIDsDuringUnload(t *testing.T) {
	dev := ml.DeviceID{Library: "CUDA", ID: "1"}
	runner := &runnerRef{gpus: []ml.DeviceID{dev}}
	runner.model.Store(&Model{ModelPath: "resident"})
	if ids := runner.GetActiveDeviceIDs(); len(ids) != 1 || ids[0] != dev {
		t.Fatalf("resident devices = %v", ids)
	}
	// Discovery retains a snapshot of runner pointers past registry unlock.
	// It also calls this accessor inside the unload path while refMu is held.
	start, done := make(chan struct{}), make(chan struct{})
	go func() {
		<-start
		ids := runner.GetActiveDeviceIDs()
		if len(ids) > 0 && ids[0] != dev {
			t.Errorf("invalid device snapshot: %v", ids)
		}
		close(done)
	}()
	runner.refMu.Lock()
	close(start)
	runner.unload()
	runner.refMu.Unlock()
	<-done
	if ids := runner.GetActiveDeviceIDs(); len(ids) != 0 {
		t.Fatalf("retired runner still advertises devices: %v", ids)
	}
}

func TestGPUFreeMemoryForDevices(t *testing.T) {
	a := ml.DeviceID{Library: "CUDA", ID: "0"}
	b := ml.DeviceID{Library: "CUDA", ID: "1"}
	c := ml.DeviceID{Library: "ROCm", ID: "0"}
	gpus := []ml.DeviceInfo{
		{DeviceID: a, FreeMemory: 100},
		{DeviceID: b, FreeMemory: 10000},
		{DeviceID: c, FreeMemory: 200},
	}
	for _, test := range []struct {
		name     string
		devices  []ml.DeviceID
		want     uint64
		complete bool
	}{
		{"only runner device", []ml.DeviceID{a}, 100, true},
		{"multiple backends", []ml.DeviceID{a, c}, 300, true},
		{"missing device", []ml.DeviceID{a, {Library: "CUDA", ID: "2"}}, 0, false},
		{"empty devices", nil, 0, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			got, complete := gpuFreeMemoryForDevices(gpus, test.devices)
			if got != test.want || complete != test.complete {
				t.Fatalf("free = %d, complete = %v; want %d, %v", got, complete, test.want, test.complete)
			}
		})
	}
}

func startRecoveryProbe(s *Scheduler, runner *runnerRef) <-chan struct{} {
	wait := s.prepareVRAMRecovery(runner, nil)
	done := make(chan struct{})
	go func() { defer close(done); wait() }()
	return done
}

func TestVRAMRecoveryRejectsDecreaseAndUnrelatedGPU(t *testing.T) {
	a := ml.DeviceID{Library: "CUDA", ID: "0"}
	b := ml.DeviceID{Library: "CUDA", ID: "1"}
	queries := make(chan int, 4)
	proceed := make(chan struct{})
	defer close(proceed)
	s := &Scheduler{waitForRecovery: 5 * time.Second}
	call := 0
	s.getGpuFn = func(ctx context.Context, _ []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		call++
		queries <- call
		if call == 1 {
			return []ml.DeviceInfo{{DeviceID: a, FreeMemory: 1000}, {DeviceID: b, FreeMemory: 0}}
		}
		if call == 2 {
			// Less free memory on the active GPU must not wrap to a huge recovery.
			return []ml.DeviceInfo{{DeviceID: a, FreeMemory: 900}, {DeviceID: b, FreeMemory: 10000}}
		}
		select {
		case <-proceed:
		case <-ctx.Done():
		}
		return []ml.DeviceInfo{{DeviceID: a, FreeMemory: 1800}, {DeviceID: b, FreeMemory: 10000}}
	}
	runner := &runnerRef{gpus: []ml.DeviceID{a}, discreteGPUs: true, vramSize: 1000}
	finished := startRecoveryProbe(s, runner)
	for want := 1; want <= 3; want++ {
		select {
		case got := <-queries:
			if got != want {
				t.Fatalf("query = %d, want %d", got, want)
			}
		case <-finished:
			t.Fatal("declared recovery before the active GPU recovered")
		case <-time.After(2 * time.Second):
			t.Fatalf("did not reach query %d", want)
		}
	}
	proceed <- struct{}{}
	select {
	case <-finished:
	case <-time.After(2 * time.Second):
		t.Fatal("did not recognize actual VRAM recovery")
	}
}

func TestVRAMRecoveryBaselineUsesTimeout(t *testing.T) {
	s := &Scheduler{waitForRecovery: 20 * time.Millisecond}
	s.getGpuFn = func(ctx context.Context, _ []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		if _, ok := ctx.Deadline(); !ok {
			t.Fatal("baseline discovery has no deadline")
		}
		<-ctx.Done()
		return nil
	}
	runner := &runnerRef{gpus: []ml.DeviceID{{Library: "CUDA", ID: "0"}}, discreteGPUs: true, vramSize: 1000}
	finished := startRecoveryProbe(s, runner)
	select {
	case <-finished:
	case <-time.After(time.Second):
		t.Fatal("baseline discovery exceeded the recovery timeout")
	}
}

func TestRecoveryWaitsForLiveGPUAllocation(t *testing.T) {
	a, b := ml.DeviceID{Library: "CUDA", ID: "0"}, ml.DeviceID{Library: "CUDA", ID: "1"}
	for _, tc := range []struct {
		name               string
		devices            []ml.DeviceID
		loaded, live       uint64
		perGPU             map[ml.DeviceID]uint64
		partialA, partialB uint64
	}{
		{"cache grew", []ml.DeviceID{a}, 100, 1000, nil, 120, 0},
		{"other card freed memory", []ml.DeviceID{a, b}, 1000, 1000, map[ml.DeviceID]uint64{a: 800, b: 200}, 100, 900},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			s := InitScheduler(ctx)
			s.waitForRecovery = 4 * time.Second
			probes := 0
			s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
				probes++
				x, y := uint64(100), uint64(100)
				if probes == 2 {
					x += tc.partialA
					y += tc.partialB
				} else if probes > 2 {
					x, y = 1100, 1100
				}
				return []ml.DeviceInfo{{DeviceID: a, FreeMemory: x}, {DeviceID: b, FreeMemory: y}}
			}
			r := &runnerRef{llama: &mockLlm{vramSize: tc.live, vramByGPU: tc.perGPU}, vramSize: tc.loaded, discreteGPUs: true, gpus: tc.devices}
			<-startRecoveryProbe(s, r)
			if probes != 3 {
				t.Fatalf("expected full release on third sample, got %d samples", probes)
			}
		})
	}
}

func TestVRAMRecoveryStopsAtShutdown(t *testing.T) {
	ctx, stop := context.WithCancel(t.Context())
	defer stop()
	s := InitScheduler(ctx)
	s.waitForRecovery = 2 * time.Second
	s.getGpuFn = func(ctx context.Context, _ []ml.FilteredRunnerDiscovery) []ml.DeviceInfo { return nil }
	finished := startRecoveryProbe(s, &runnerRef{gpus: []ml.DeviceID{{ID: "0", Library: "CUDA"}}, discreteGPUs: true, vramSize: 10})
	stop()
	select {
	case <-finished:
	case <-time.After(500 * time.Millisecond):
		t.Fatal("shutdown left a VRAM recovery probe running")
	}
}

func TestUnloadAllRetiresRunnerState(t *testing.T) {
	s, r, req := acquireTestRunner(t)
	r.idleCh = make(chan struct{})
	idle := r.idleCh
	r.expireTimer = time.AfterFunc(time.Hour, func() {})
	defer r.expireTimer.Stop()
	r.publishStatusLocked()
	s.unloadAllRunners()
	if len(s.loadedModels()) != 0 || len(s.loaded) != 0 || r.model.Load() != nil || r.Options != nil || r.status.Load() != nil || r.expireTimer != nil || !r.unloaded {
		t.Error("shutdown retained a live runner or its timer")
	}
	if !r.needsReload(t.Context(), req) {
		t.Error("closed runner remained reusable")
	}
	select {
	case <-idle:
	default:
		t.Error("idle waiter was not released")
	}
}
