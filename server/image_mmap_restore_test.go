package server

import (
	"context"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/ml"
	"github.com/stretchr/testify/require"
)

type cancellingImageHandoff struct {
	mockLlm
	cancel context.CancelFunc
}

func (r *cancellingImageHandoff) SaveImageHandoff(context.Context) { r.cancel() }

func TestImageHandoffDoesNotReviveRetiringRunner(t *testing.T) {
	s, runner, _ := acquireTestRunner(t)
	runner.modelKey = schedulerModelKey(runner.model.Load())
	// An aborted startup has already requested its own cleanup. It can
	// still have a nonzero keepalive while the expiration event is queued.
	runner.evicting = true
	runner.sessionDuration = time.Hour
	ctx, cancel := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer cancel()
	states, err := (&schedulerImageText{server: &Server{sched: s}}).Suspend(ctx)
	require.ErrorIs(t, err, context.DeadlineExceeded, "must still wait for the original unload")
	require.Empty(t, states, "never restart a runner which the image operation did not evict")
}

func TestImageHandoffWaitsForDriverAccounting(t *testing.T) {
	s, runner, _ := acquireTestRunner(t)
	runner.modelKey = schedulerModelKey(runner.model.Load())
	dev := ml.DeviceID{Library: "CUDA", ID: "mock"}
	runner.gpus = []ml.DeviceID{dev}
	runner.discreteGPUs = true
	runner.vramSize = 100
	s.waitForRecovery = time.Second
	// An unchanged free-memory reading keeps recovery pending until cancellation.
	s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		return []ml.DeviceInfo{{DeviceID: dev, FreeMemory: 200}}
	}
	lifetime, stop := context.WithCancel(t.Context())
	s.lifetime = lifetime
	done := make(chan struct{})
	go func() {
		defer close(done)
		s.unloadExpiredRunner(runner)
	}()
	defer func() { stop(); <-done }()
	require.Eventually(t, func() bool {
		return len(s.loadedSnapshot.Load().runners) == 0
	}, time.Second, time.Millisecond)
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()
	require.ErrorIs(t, waitForImageTextLoaders(ctx, s), context.DeadlineExceeded)
	stop()
	<-done
	require.NoError(t, waitForImageTextLoaders(t.Context(), s))
}

func TestSuspendPreservesRecoveredProfile(t *testing.T) {
	for _, tc := range []string{"host cache", "smaller microbatch", "reused PID", "zero keepalive"} {
		t.Run(tc, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), time.Second)
			defer cancel()
			s, runner, _ := acquireTestRunner(t)
			runner.sessionDuration = time.Hour
			runner.Options.RunnerEnv = map[string]string{"WILDLLAMA_KV_HOST_MIB": "512"}
			switch tc {
			case "host cache":
				runner.Options.HostKVRecovery = true
			case "smaller microbatch":
				original := 512
				runner.Options.OriginalUbatch = &original
				runner.Options.NumUbatch = 64
			case "zero keepalive":
				runner.sessionDuration = 0
				runner.llama = &cancellingImageHandoff{cancel: cancel}
			}
			m := runner.model.Load()
			key := schedulerModelKey(m)
			runner.modelKey = key
			done := make(chan struct{})
			go func() {
				defer close(done)
				select {
				case <-s.expiredCh:
					s.loadedMu.Lock()
					delete(s.loaded, key)
					if tc == "reused PID" {
						s.loaded[key] = withModel(&runnerRef{modelKey: key, pid: runner.pid, llama: &mockLlm{}}, m)
					}
					s.publishLoadedSnapshotLocked()
					s.loadedMu.Unlock()
				case <-ctx.Done():
				}
			}()
			backend := &schedulerImageText{server: &Server{sched: s}}
			states, err := backend.Suspend(ctx)
			<-done
			require.NoError(t, err)
			require.Len(t, states, 1)
			require.Equal(t, *runner.Options, states[0].options)
			runner.Options.RunnerEnv["WILDLLAMA_KV_HOST_MIB"] = "0"
			require.Equal(t, "512", states[0].options.RunnerEnv["WILDLLAMA_KV_HOST_MIB"])
		})
	}
}

func TestCancelledImageHandoffKeepsResidentExpiration(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	s := InitScheduler(t.Context())
	s.expiredCh = make(chan *runnerRef, 1)
	s.expiredCh <- &runnerRef{}
	timer := time.AfterFunc(time.Hour, func() {})
	defer timer.Stop()
	model := &Model{Name: "keep-resident", ModelPath: "keep-resident"}
	options := api.DefaultOptions()
	runner := withModel(&runnerRef{
		modelKey: model.ModelPath, modelPath: model.ModelPath, Options: &options,
		llama: &cancellingImageHandoff{cancel: cancel}, sessionDuration: time.Hour, expireTimer: timer,
	}, model)
	s.loaded[model.ModelPath] = runner
	s.publishLoadedSnapshotLocked()
	backend := &schedulerImageText{server: &Server{sched: s}}
	saved, err := backend.Suspend(ctx)
	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, time.Hour, runner.sessionDuration)
	require.Same(t, timer, runner.expireTimer)
	require.False(t, runner.evicting)
	require.Empty(t, saved, "the runner never left the text scheduler")
}

func TestImageHandoffPreservesAutomaticMmapWithoutReloadingNextTurn(t *testing.T) {
	for _, test := range []struct {
		name             string
		automatic, value bool
	}{{"automatic-enabled", true, true}, {"automatic-disabled", true, false}, {"explicit-disabled", false, false}} {
		t.Run(test.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			scheduler := InitScheduler(ctx)
			options := api.DefaultOptions()
			options.NumCtx = 32
			options.NumGPU = 0
			value := test.value
			options.UseMMap = &value
			model := &Model{Name: "mmap-handoff", ModelPath: "mmap-handoff"}
			original := withModel(&runnerRef{modelKey: model.ModelPath, modelPath: model.ModelPath, Options: &options, llama: &mockLlm{}, contextShift: true, useMMapAuto: test.automatic, sessionDuration: time.Hour}, model)
			scheduler.loaded[model.ModelPath] = original
			scheduler.publishLoadedSnapshotLocked()
			unloaded := make(chan struct{})
			go func() {
				defer close(unloaded)
				select {
				case runner := <-scheduler.expiredCh:
					scheduler.loadedMu.Lock()
					delete(scheduler.loaded, runner.modelKey)
					scheduler.publishLoadedSnapshotLocked()
					scheduler.loadedMu.Unlock()
				case <-ctx.Done():
				}
			}()
			backend := &schedulerImageText{server: &Server{sched: scheduler}}
			states, err := backend.Suspend(ctx)
			require.NoError(t, err)
			require.Len(t, states, 1)
			require.Equal(t, test.automatic, states[0].useMMapAuto)
			<-unloaded
			restored := make(chan []string, 1)
			go func() { restored <- backend.Restore(ctx, states) }()
			var request *LlmRequest
			select {
			case request = <-scheduler.pendingReqCh:
			case <-time.After(time.Second):
				t.Fatal("restoration was not scheduled")
			}
			scheduler.releasePendingSlot(request)
			require.Equal(t, test.automatic, request.useMMapAuto)
			runner := withModel(&runnerRef{modelKey: model.ModelPath, modelPath: model.ModelPath, Options: &request.opts, llama: &mockLlm{}, contextShift: true, useMMapAuto: request.useMMapAuto, sessionDuration: time.Hour}, model)
			scheduler.loadedMu.Lock()
			scheduler.loaded[model.ModelPath] = runner
			scheduler.publishLoadedSnapshotLocked()
			scheduler.loadedMu.Unlock()
			require.True(t, request.useLoadedRunner(runner, scheduler))
			require.Empty(t, <-restored)
			next := options
			if test.automatic {
				next.UseMMap = nil
			}
			success, failed := scheduler.getRunner(ctx, model, next, nil, false, false, nil)
			require.Empty(t, failed)
			require.Same(t, runner, <-success)
			require.Empty(t, scheduler.pendingReqCh, "the first text turn must reuse the restored runner")
			if !test.automatic {
				req := &LlmRequest{ctx: ctx, model: model, opts: next, contextShift: true}
				req.opts.UseMMap = nil
				runner.refMu.Lock()
				matches := runner.matchesRequestLocked(req)
				runner.refMu.Unlock()
				require.False(t, matches, "explicit mmap must not be misclassified as automatic")
			}
		})
	}
}
