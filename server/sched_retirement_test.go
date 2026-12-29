package server

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/ollama/ollama/ml"
	"github.com/stretchr/testify/require"
)

type delayedCloseBackend struct {
	*mockLlm
	closing chan struct{}
	release chan struct{}
}

func (r *delayedCloseBackend) Close() error {
	close(r.closing)
	<-r.release
	return r.mockLlm.Close()
}

func slowRetirement(t *testing.T) (*Scheduler, *runnerRef, *delayedCloseBackend, func()) {
	t.Helper()
	s, old := idleFixture(t, 0)
	backend := &delayedCloseBackend{old.llama.(*mockLlm), make(chan struct{}), make(chan struct{})}
	old.llama = backend
	s.publishLoadedSnapshotLocked()
	release := sync.OnceFunc(func() { close(backend.release) })
	t.Cleanup(release)
	return s, old, backend, release
}

func TestRecoverySamplesOnlyAfterBackendHasClosed(t *testing.T) {
	s, old, backend, release := slowRetirement(t)
	dev := ml.DeviceID{Library: "CUDA", ID: "0"}
	old.discreteGPUs, old.gpus, old.vramSize = true, []ml.DeviceID{dev}, 800
	s.waitForRecovery = 2 * time.Second
	samples := make(chan bool, 8)
	baseline := true
	s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		closed := backend.closeCalled.Load()
		samples <- closed
		// Another program can release memory while our checkpoint is saving.
		free := uint64(900)
		if baseline {
			baseline, free = false, 100
		}
		return []ml.DeviceInfo{{DeviceID: dev, FreeMemory: free}}
	}
	done := make(chan struct{})
	go func() { defer close(done); s.unloadExpiredRunner(old) }()
	defer func() { release(); <-done }()
	select {
	case <-backend.closing:
	case <-time.After(2 * time.Second):
		t.Fatal("backend never began shutdown")
	}
	require.False(t, <-samples, "expected a baseline before closing")
	select {
	case <-samples:
		t.Fatal("queried device while runner was still saving its state")
	case <-time.After(350 * time.Millisecond):
	}
	release()
	select {
	case closed := <-samples:
		require.True(t, closed)
	case <-time.After(time.Second):
		t.Fatal("missing post-close device sample")
	}
}

func TestShutdownWaitsForDetachedBackend(t *testing.T) {
	s, old, backend, release := slowRetirement(t)
	retired := make(chan struct{})
	go func() { defer close(retired); s.unloadExpiredRunner(old) }()
	defer func() { release(); <-retired }()
	select {
	case <-backend.closing:
	case <-time.After(2 * time.Second):
		t.Fatal("backend never began shutdown")
	}
	done := make(chan struct{})
	go func() { defer close(done); s.unloadAllRunners() }()
	select {
	case <-done:
		t.Fatal("shutdown missed a backend being retired")
	case <-time.After(25 * time.Millisecond):
	}
	release()
	select {
	case <-done:
		require.True(t, backend.closeCalled.Load())
	case <-time.After(time.Second):
		t.Fatal("shutdown did not finish after close")
	}
}

func TestShutdownWaitsForCancelledRetryClose(t *testing.T) {
	ctx, stop := context.WithCancel(t.Context())
	defer stop()
	s := InitScheduler(ctx)
	request, cancel := context.WithCancel(ctx)
	defer cancel()
	req := priorityFixture(request, "retry", false, time.Now())
	backend := &delayedCloseBackend{&mockLlm{modelPath: req.model.ModelPath}, make(chan struct{}), make(chan struct{})}
	release := sync.OnceFunc(func() { close(backend.release) })
	s.getSystemInfoFn = func() ml.SystemInfo { return ml.SystemInfo{} }
	s.loadFn = func(*LlmRequest, ml.SystemInfo, []ml.DeviceInfo, bool) bool {
		s.loadedMu.Lock()
		s.activeLoading = backend
		s.loadedMu.Unlock()
		cancel()
		return true
	}
	s.pendingReqCh <- req
	pending := make(chan struct{})
	go func() { defer close(pending); s.processPending(ctx) }()
	defer func() { stop(); release(); <-pending }()
	select {
	case <-backend.closing:
	case <-time.After(time.Second):
		t.Fatal("cancelled retry did not close its loader")
	}
	require.True(t, s.loadedMu.TryLock(), "closing the loader blocked the registry")
	s.loadedMu.Unlock()
	stop()
	done := make(chan struct{})
	go func() { defer close(done); s.unloadAllRunners() }()
	select {
	case <-done:
		t.Fatal("shutdown returned while a cancelled retry was still closing")
	case <-time.After(25 * time.Millisecond):
	}
	release()
	select {
	case <-done:
		require.True(t, backend.closeCalled.Load())
	case <-time.After(time.Second):
		t.Fatal("shutdown did not finish after loader close")
	}
}

func TestRetiringBackendAllowsCancellationWithoutAdmittingAnotherLoad(t *testing.T) {
	s, old, backend, release := slowRetirement(t)
	removed := make(chan struct{})
	go func() { defer close(removed); s.unloadExpiredRunner(old) }()
	defer func() { release(); <-removed }()
	select {
	case <-backend.closing:
	case <-time.After(2 * time.Second):
		t.Fatal("backend never began shutdown")
	}
	require.True(t, s.loadedMu.TryLock(), "blocking Close held the registry mutex")
	s.loadedMu.Unlock()
	loads := make(chan string, 2)
	s.loadFn = func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
		loads <- req.model.ModelPath
		return false
	}
	s.getSystemInfoFn = func() ml.SystemInfo { return ml.SystemInfo{} }
	ctx, stop := context.WithCancel(t.Context())
	done := make(chan struct{})
	go func() { defer close(done); s.processPending(ctx) }()
	defer func() { stop(); release(); <-done }()
	first, cancel := context.WithCancel(ctx)
	defer cancel()
	s.pendingReqCh <- priorityFixture(first, "cancelled", false, time.Now())
	require.Eventually(t, func() bool { return len(s.pendingReqCh) == 0 }, time.Second, time.Millisecond)
	cancel()
	s.pendingReqCh <- priorityFixture(ctx, "live", false, time.Now())
	require.Eventually(t, func() bool { return len(s.pendingReqCh) == 0 }, time.Second, time.Millisecond)
	select {
	case name := <-loads:
		t.Fatalf("started %s while old backend still owned memory", name)
	case <-time.After(25 * time.Millisecond):
	}
	release()
	select {
	case name := <-loads:
		require.Equal(t, "live", name)
	case <-time.After(time.Second):
		t.Fatal("pending CPU request did not resume")
	}
}
