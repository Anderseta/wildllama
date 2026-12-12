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
	finished := s.waitForVRAMRecovery(runner, nil)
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
	finished := s.waitForVRAMRecovery(runner, nil)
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
			<-s.waitForVRAMRecovery(r, nil)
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
	finished := s.waitForVRAMRecovery(&runnerRef{gpus: []ml.DeviceID{{ID: "0", Library: "CUDA"}}, discreteGPUs: true, vramSize: 10}, nil)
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
