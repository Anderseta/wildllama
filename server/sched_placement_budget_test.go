package server

import (
	"context"
	"errors"
	"math"
	"strconv"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
	"github.com/stretchr/testify/require"
)

func TestSchedulerCPUBatchRespectsHostHeadroom(t *testing.T) {
	const gib = 1 << 30
	for _, tc := range []struct {
		name           string
		system         ml.SystemInfo
		explicit, want int
	}{
		{"no telemetry", ml.SystemInfo{}, 0, 2048},
		{"ample RAM", ml.SystemInfo{FreeMemory: 64 * gib}, 0, 2048},
		{"low RAM", ml.SystemInfo{FreeMemory: gib / 4, FreeSwap: 64 * gib}, 0, 512},
		{"exhausted RAM", ml.SystemInfo{TotalMemory: 64 * gib}, 0, 512},
		{"low commit", ml.SystemInfo{FreeMemory: 48 * gib, CommitLimit: 64 * gib, CommitAvailable: gib / 4}, 0, 512},
		{"exhausted commit", ml.SystemInfo{CommitLimit: 64 * gib}, 0, 512},
		{"explicit batch", ml.SystemInfo{TotalMemory: 64 * gib}, 1024, 1024},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := InitScheduler(t.Context())
			stop := errors.New("stop before loading")
			var batch int
			s.newServerFn = func(_ ml.SystemInfo, _ []ml.DeviceInfo, _ string, _ *gguf.Model, _, _ []string, opts api.Options, _ int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
				batch = opts.NumBatch
				return nil, stop
			}
			scenario := newScenarioRequestWithContext(t, t.Context(), "cpu", 0, nil, nil, 65536)
			defer scenario.ctxDone()
			req := scenario.req
			req.opts.NumCtx, req.opts.NumGPU = 65536, 0
			req.numBatchAuto = tc.explicit == 0
			if !req.numBatchAuto {
				req.opts.NumBatch = tc.explicit
			}
			require.False(t, s.load(req, tc.system, nil, false))
			require.Len(t, req.errCh, 1)
			require.ErrorIs(t, <-req.errCh, stop)
			require.Equal(t, tc.want, batch)
		})
	}
}

func TestSchedulerPlacementReservesConfiguredVRAM(t *testing.T) {
	const gib = 1 << 30
	gpus := []ml.DeviceInfo{
		{FreeMemory: 5 * gib},
		{FreeMemory: 2 * gib, Integrated: true},
		{FreeMemory: 8 * gib, Integrated: true},
	}
	system := ml.SystemInfo{FreeMemory: 6 * gib}
	t.Setenv("OLLAMA_GPU_OVERHEAD", strconv.FormatUint(3*gib, 10))
	// The two shared devices have 6 GiB in total after the system cap.
	// Keep 2 + 3 GiB of that memory in reserve, plus 3 GiB on the dGPU.
	available, reported, limited := availableMemoryForLoad(system, gpus)
	require.Equal(t, uint64(3*gib), available)
	require.Equal(t, uint64(15*gib), reported)
	require.True(t, limited)
	for index, want := range []uint64{2 * gib, 0, 3 * gib} {
		opts := api.Options{Runner: api.Runner{MainGPU: &index}}
		n, raw, limited := availableMemoryForPlacement(system, gpus, opts)
		require.Equal(t, want, n)
		require.Equal(t, want, availableMemoryForGPU(system, gpus[index]))
		require.Equal(t, gpus[index].FreeMemory, raw)
		require.Equal(t, index == 2, limited)
	}
	t.Setenv("OLLAMA_GPU_OVERHEAD", strconv.FormatUint(math.MaxUint64, 10))
	available, reported, _ = availableMemoryForLoad(system, gpus)
	require.Zero(t, available)
	require.Equal(t, uint64(15*gib), reported)
}

func TestSchedulerSharedMemoryHonorsCommitLimit(t *testing.T) {
	const gib = 1 << 30
	t.Setenv("OLLAMA_GPU_OVERHEAD", strconv.FormatUint(gib, 10))
	gpus := []ml.DeviceInfo{
		{FreeMemory: 5 * gib, Integrated: true},
		{FreeMemory: 6 * gib, Integrated: true},
		{FreeMemory: 7 * gib},
	}
	system := ml.SystemInfo{FreeMemory: 20 * gib, CommitLimit: 32 * gib, CommitAvailable: 4 * gib}
	available, reported, limited := availableMemoryForLoad(system, gpus)
	require.Equal(t, uint64(8*gib), available)
	require.Equal(t, uint64(18*gib), reported)
	require.True(t, limited)
	system.CommitAvailable = 0
	available, _, limited = availableMemoryForLoad(system, gpus)
	require.Equal(t, uint64(6*gib), available)
	require.True(t, limited)
	system.CommitLimit = 0
	available, _, limited = availableMemoryForLoad(system, gpus)
	require.Equal(t, uint64(15*gib), available)
	require.False(t, limited)
}

func TestSchedulerBatchBudgetHonorsCUDAAllocationLimit(t *testing.T) {
	const gib = 1 << 30
	t.Setenv("OLLAMA_GPU_OVERHEAD", strconv.FormatUint(gib, 10))
	gpus := []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{Library: "CUDA"}, FreeMemory: 14 * gib},
		{DeviceID: ml.DeviceID{Library: "CUDA"}, FreeMemory: 2 * gib},
	}
	limit := 2048
	opts := api.Options{Runner: api.Runner{GPUVRAMLimitMiB: &limit}}
	system := ml.SystemInfo{}
	require.Equal(t, uint64(2*gib), availableMemoryForBatch(system, gpus, opts))
	// The cap cannot be recovered by evicting other models.
	physical, raw, _ := availableMemoryForPlacement(system, gpus, opts)
	require.Equal(t, uint64(14*gib), physical)
	require.Equal(t, uint64(16*gib), raw)
	index := 0
	opts.MainGPU = &index
	budget := availableMemoryForBatch(system, gpus, opts)
	require.Equal(t, uint64(2*gib), budget)
	require.Equal(t, 512, automaticGenerationBatch(65536, 0, 3*gib, budget, ml.FlashAttentionEnabled, gpus))
	require.Equal(t, 1024, automaticGenerationBatch(65536, 0, 0, budget, ml.FlashAttentionEnabled, gpus))
	limit = 0
	require.Equal(t, uint64(13*gib), availableMemoryForBatch(system, gpus, opts))
	limit = 2048
	gpus[0].FreeMemory = 0
	require.Equal(t, uint64(2*gib), availableMemoryForBatch(system, gpus, opts))
	gpus[0].TotalMemory = 14 * gib
	require.Zero(t, availableMemoryForBatch(system, gpus, opts))
	gpus[0].FreeMemory = 14 * gib
	gpus[0].Library = "ROCm"
	require.Equal(t, uint64(13*gib), availableMemoryForBatch(system, gpus, opts))
}

func TestSchedulerBatchUsesEffectiveBudgetWithoutFlash(t *testing.T) {
	const gib = 1 << 30
	for _, test := range []struct {
		name                 string
		free, total, reserve uint64
		limit, ctx, want     int
	}{
		{"profile limit", 14 * gib, 16 * gib, 0, 6144, 8192, 256},
		{"profile without telemetry", 0, 0, 0, 8192, 8192, 256},
		{"reserve", 10 * gib, 16 * gib, 2 * gib, 0, 8192, 256},
		{"fully reserved", 10 * gib, 16 * gib, 10 * gib, 0, 8192, 256},
		{"unknown", 0, 0, 0, 0, 8192, 512},
		{"short context", 14 * gib, 16 * gib, 0, 6144, 4096, 512},
		{"ample", 14 * gib, 16 * gib, 0, 12288, 8192, 512},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Setenv("OLLAMA_GPU_OVERHEAD", strconv.FormatUint(test.reserve, 10))
			gpus := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, FreeMemory: test.free, TotalMemory: test.total}}
			req := &LlmRequest{numBatchAuto: true}
			req.opts.GPUVRAMLimitMiB = &test.limit
			req.opts.RunnerEnv = map[string]string{"OLLAMA_FLASH_ATTENTION": "0"}
			req.applyAutomaticGenerationBatch(true, test.ctx, 0, ml.SystemInfo{}, gpus, req.opts)
			require.Equal(t, test.want, req.opts.NumBatch)
		})
	}
}

func TestSchedulerAutomaticBatchBudgetsPhysicalScratch(t *testing.T) {
	req := &LlmRequest{numBatchAuto: true}
	req.opts.NumUbatch = 256
	req.applyAutomaticGenerationBatch(true, 65536, 1<<30, ml.SystemInfo{FreeMemory: 3 << 30}, nil, req.opts)
	require.Equal(t, 2048, req.opts.NumBatch)
	require.Equal(t, 256, req.opts.NumUbatch)
	req.opts.NumUbatch = 2048
	req.applyAutomaticGenerationBatch(true, 65536, 1<<30, ml.SystemInfo{FreeMemory: 3 << 30}, nil, req.opts)
	require.Equal(t, 1024, req.opts.NumBatch)
}

func TestSchedulerFreeSpaceUsesOnePredictionPerDeviceWithKnownCapacity(t *testing.T) {
	s, runner := idleFixture(t, 0)
	id := ml.DeviceID{Library: "CUDA", ID: "1"}
	runner.llama = &mockLlm{vramByGPU: map[ml.DeviceID]uint64{id: 200}}
	gpus := []ml.DeviceInfo{
		{DeviceID: id, TotalMemory: 1000, FreeMemory: 950},
		{DeviceID: id, TotalMemory: 1000, FreeMemory: 750},
		{DeviceID: ml.DeviceID{Library: "CUDA", ID: "2"}, FreeMemory: 700},
	}
	s.updateFreeSpace(t.Context(), t.Context(), gpus)
	require.Equal(t, uint64(800), gpus[0].FreeMemory)
	require.Equal(t, uint64(750), gpus[1].FreeMemory)
	require.Equal(t, uint64(700), gpus[2].FreeMemory)
}

func TestSchedulerResidentExclusiveDoesNotClampContext(t *testing.T) {
	for _, queued := range []bool{false, true} {
		s, runner := idleFixture(t, 0)
		opts := api.DefaultOptions()
		exclusive := true
		opts.GPUExclusive = &exclusive
		opts.NumCtx = 4096
		opts, _, err := api.NormalizeGPUExecution(opts)
		require.NoError(t, err)
		runner.Options = &opts
		runner.trainContext = 4096
		runner.contextShift = true
		if !queued {
			s.publishLoadedSnapshotLocked()
		}
		req := opts
		req.NumCtx = 8192
		success, failure := s.getRunner(t.Context(), runner.model.Load(), req, nil, false, false, nil)
		if queued {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			go s.processPending(ctx)
		}
		select {
		case <-success:
			t.Fatal("exclusive runner silently shortened the requested context")
		case err := <-failure:
			require.ErrorContains(t, err, "above model training context")
		case <-time.After(time.Second):
			t.Fatal("exclusive request did not fail promptly")
		}
		require.Empty(t, s.expiredCh)
		require.Empty(t, s.pendingReqCh)
	}
}

func TestSchedulerCUDAQuotaRequiresOneCompatibleDevice(t *testing.T) {
	const gib = 1 << 30
	t.Setenv("OLLAMA_GPU_OVERHEAD", "0")
	t.Setenv("OLLAMA_SCHED_SPREAD", "1")
	gpus := []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{Library: "Vulkan", ID: "0"}, FreeMemory: 24 * gib},
		{DeviceID: ml.DeviceID{Library: "CUDA", ID: "A"}, FreeMemory: 5 * gib},
		{DeviceID: ml.DeviceID{Library: "CUDA", ID: "B"}, FreeMemory: 9 * gib},
	}
	opts := api.DefaultOptions()
	limit, index := 4096, 1
	opts.GPUVRAMLimitMiB = &limit
	opts.NumGPU = 3 // an allocation limit still permits partial offload
	selected, launch, err := selectBudgetCUDADevice(ml.SystemInfo{}, gpus, opts)
	require.NoError(t, err)
	require.Equal(t, gpus[2:], selected)
	require.Equal(t, 3, launch.NumGPU)
	require.Nil(t, opts.MainGPU)
	opts.MainGPU = &index
	selected, launch, err = selectBudgetCUDADevice(ml.SystemInfo{}, gpus, opts)
	require.NoError(t, err)
	require.Equal(t, gpus[2:], selected)
	require.Zero(t, *launch.MainGPU)
	require.Equal(t, 1, *opts.MainGPU)
	gpus[2].LibraryPath = []string{"other-plugin"}
	_, _, err = selectBudgetCUDADevice(ml.SystemInfo{}, gpus, opts)
	require.ErrorContains(t, err, "main_gpu")
	opts.MainGPU = nil
	_, _, err = selectBudgetCUDADevice(ml.SystemInfo{}, gpus[:1], opts)
	require.ErrorContains(t, err, "CUDA")
	opts.NumGPU = 0
	_, _, err = selectBudgetCUDADevice(ml.SystemInfo{}, gpus, opts)
	require.ErrorContains(t, err, "num_gpu")
}

func TestSchedulerCannotCombineDifferentCUDAPlugins(t *testing.T) {
	const gib = 1 << 30
	t.Setenv("OLLAMA_GPU_OVERHEAD", "0")
	t.Setenv("OLLAMA_SCHED_SPREAD", "1")
	gpus := []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"}, LibraryPath: []string{"lib", "cuda_v12"}, TotalMemory: 8 * gib, FreeMemory: 7 * gib},
		{DeviceID: ml.DeviceID{Library: "CUDA", ID: "1"}, LibraryPath: []string{"lib", "cuda_v13"}, TotalMemory: 16 * gib, FreeMemory: 11 * gib},
		{DeviceID: ml.DeviceID{Library: "CUDA", ID: "2"}, LibraryPath: []string{"lib", "cuda_v13"}, TotalMemory: 16 * gib, FreeMemory: 8 * gib},
	}
	group, _ := selectLlamaServerPlacement(ml.SystemInfo{}, gpus, 21*gib, api.DefaultOptions())
	require.Equal(t, gpus[1:], group)
	available, _, _ := availableMemoryForLoad(ml.SystemInfo{}, group)
	require.Equal(t, uint64(19*gib), available)

	gpus[1].FreeMemory = 0
	require.Equal(t, 256, automaticGenerationBatch(8192, 0, 1, 0, ml.FlashAttentionDisabled, gpus[1:2]))
	gpus[0].FreeMemory = 16 * gib
	require.Equal(t, uint64(8*gib), availableMemoryForGPU(ml.SystemInfo{}, gpus[0]))
}

func TestSchedulerGGUFPlacementBudgetsBeforeCompaction(t *testing.T) {
	const gib = 1 << 30
	t.Setenv("OLLAMA_NUM_PARALLEL", "1")
	t.Setenv("OLLAMA_SCHED_SPREAD", "0")
	t.Setenv("LLAMA_ARG_FIT_TARGET", "512")
	gpus := []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"}, TotalMemory: 4 * gib, FreeMemory: 2 * gib},
		{DeviceID: ml.DeviceID{Library: "CUDA", ID: "1"}, TotalMemory: 4 * gib, FreeMemory: 2 * gib},
	}
	for _, tc := range []struct {
		name       string
		ubatch     int
		reserve    uint64
		first, pin bool
		wantGPUs   int // zero means the model needs an eviction
	}{
		{name: "small physical batch still compacts", ubatch: 256, wantGPUs: 1},
		{name: "physical batch needs both cards", ubatch: 2048, wantGPUs: 2},
		{name: "first load avoids false single card fit", ubatch: 2048, first: true, wantGPUs: 2},
		{name: "explicit main GPU stays pinned", ubatch: 2048, pin: true},
		{name: "reserve needs both cards", ubatch: 1024, reserve: gib, wantGPUs: 2},
		{name: "reserve leaves no room", ubatch: 256, reserve: 2 * gib},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("OLLAMA_GPU_OVERHEAD", strconv.FormatUint(tc.reserve, 10))
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			s := InitScheduler(ctx)
			defer s.unloadAllRunners()
			if !tc.first {
				s.loaded["resident"] = &runnerRef{modelKey: "resident", llama: &mockLlm{}}
			}
			next := newScenarioRequestWithContext(t, ctx, "placement", 1, nil, nil, 4096)
			defer next.ctxDone()
			next.req.opts.NumCtx = 4096
			next.req.opts.NumGPU = -1
			next.req.opts.NumBatch = 2048
			next.req.opts.NumUbatch = tc.ubatch
			next.req.opts.RunnerEnv = map[string]string{"LLAMA_ARG_FIT_TARGET": "1024"}
			if tc.pin {
				next.req.opts.MainGPU = testIntPtr(1)
			}
			var launched []ml.DeviceInfo
			var launchOpts api.Options
			s.newServerFn = func(_ ml.SystemInfo, selected []ml.DeviceInfo, path string, _ *gguf.Model, _, _ []string, options api.Options, _ int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
				launched = selected
				launchOpts = options
				next.srv.modelPath = path
				return next.srv, nil
			}
			evict := s.load(next.req, getSystemInfoFn(), gpus, !tc.first)
			require.Equal(t, tc.wantGPUs == 0, evict)
			require.Len(t, launched, tc.wantGPUs)
			if !evict {
				require.Equal(t, 4096, launchOpts.NumCtx)
				require.Equal(t, 2048, launchOpts.NumBatch)
				require.Equal(t, tc.ubatch, launchOpts.NumUbatch)
				require.Equal(t, "1024", launchOpts.RunnerEnv["LLAMA_ARG_FIT_TARGET"])
				for _, device := range launched {
					require.Equal(t, uint64(2*gib), device.FreeMemory)
				}
				select {
				case <-next.req.successCh:
				case err := <-next.req.errCh:
					t.Fatal(err)
				case <-time.After(time.Second):
					t.Fatal("mock admission did not finish")
				}
			}
			for _, device := range gpus {
				require.Equal(t, uint64(2*gib), device.FreeMemory, "placement changed a driver measurement")
			}
		})
	}
}
