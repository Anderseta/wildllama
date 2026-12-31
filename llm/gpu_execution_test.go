package llm

import (
	"errors"
	"io"
	"reflect"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/ml"
)

func gpuExclusiveOptions(t *testing.T) api.Options {
	t.Helper()
	for _, key := range []string{"OLLAMA_GPU_EXCLUSIVE", "OLLAMA_GPU_DIAGNOSTICS", "OLLAMA_GPU_VRAM_LIMIT_MIB", "LLAMA_ARG_GPU_EXCLUSIVE", "LLAMA_ARG_GPU_DIAGNOSTICS", "LLAMA_ARG_GPU_VRAM_LIMIT_MIB", "LLAMA_ARG_N_GPU_LAYERS", "LLAMA_ARG_CPU_MOE", "LLAMA_ARG_MOE_CACHE_MIB", "LLAMA_ARG_FLASH_ATTN", "OLLAMA_FLASH_ATTENTION", "LLAMA_ARG_NO_WARMUP"} {
		t.Setenv(key, "")
	}
	opts := api.DefaultOptions()
	enabled := true
	opts.GPUExclusive = &enabled
	return opts
}

func TestGPUExclusiveBackendAndPlacementValidation(t *testing.T) {
	cuda := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "CUDA"}, ComputeMajor: 8}
	for _, name := range []string{"no CUDA", "other backend", "CPU request", "partial layers", "partial environment", "unsupported FA", "uncached CPU experts", "cached CPU experts", "automatic expert cache", "normal", "all", "explicit layers override CPU default"} {
		t.Run(name, func(t *testing.T) {
			opts := gpuExclusiveOptions(t)
			gpus := []ml.DeviceInfo{cuda}
			failure := true
			switch name {
			case "no CUDA":
				gpus = nil
			case "other backend":
				gpus[0].Library = "Vulkan"
			case "CPU request":
				opts.NumGPU = 0
			case "partial layers":
				opts.NumGPU = 1
			case "partial environment":
				opts.RunnerEnv = map[string]string{"LLAMA_ARG_N_GPU_LAYERS": "1"}
			case "unsupported FA":
				gpus[0].ComputeMajor = 5
				opts.RunnerEnv = map[string]string{"LLAMA_ARG_FLASH_ATTN": "on"}
			case "uncached CPU experts":
				opts.RunnerEnv = map[string]string{"LLAMA_ARG_CPU_MOE": "1", "LLAMA_ARG_MOE_CACHE_MIB": "0"}
			case "cached CPU experts":
				opts.RunnerEnv = map[string]string{"LLAMA_ARG_CPU_MOE": "1", "LLAMA_ARG_MOE_CACHE_MIB": "1024"}
				failure = false
			case "normal":
				opts.RunnerEnv = map[string]string{"LLAMA_ARG_MOE_CACHE_MIB": "auto"}
				opts.GPUExclusive = nil
				gpus = nil
				failure = false
			case "automatic expert cache":
				opts.RunnerEnv = map[string]string{"LLAMA_ARG_MOE_CACHE_MIB": "auto"}
			case "explicit layers override CPU default":
				opts.NumGPU = 4
				t.Setenv("LLAMA_ARG_N_GPU_LAYERS", "0")
				failure = false
			case "all":
				failure = false
			}
			if err := ValidateGPUExecution(opts, gpus, 4); (err != nil) != failure {
				t.Fatalf("error %v; expected failure %v", err, failure)
			}
		})
	}
}

func TestGPUExclusiveNativeArgumentsAndWarmup(t *testing.T) {
	opts := gpuExclusiveOptions(t)
	limit, enabled := 12288, true
	opts.GPUVRAMLimitMiB, opts.GPUDiagnostics = &limit, &enabled
	got, err := appendGPUExecutionArgs(nil, opts)
	want := []string{"--gpu-exclusive", "-ngl", "all", "--fit", "off", "--gpu-vram-limit-mib", "12288", "--gpu-diagnostics"}
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("args %v %v", got, err)
	}
	for _, raw := range []string{"", "0", "1"} {
		opts.RunnerEnv = map[string]string{"LLAMA_ARG_NO_WARMUP": raw}
		got, err := appendRunnerWarmupArgs(nil, opts)
		if err != nil {
			t.Fatal(err)
		}
		if raw == "" && len(got) != 0 {
			t.Fatal("implicit warmup defeats lazy GPU mode")
		}
		if raw == "0" && !reflect.DeepEqual(got, []string{"--warmup"}) {
			t.Fatal("explicit warmup not preserved")
		}
		if raw == "1" && !reflect.DeepEqual(got, []string{"--no-warmup"}) {
			t.Fatal("explicit no-warmup not preserved")
		}
	}
	runner := &llamaServerRunner{launch: llamaServerLaunchConfig{opts: opts, projectors: []string{"projector"}}}
	if runner.shouldRetryMMProjCPUOffload(errors.New("out of memory")) {
		t.Fatal("exclusive mode retried with projector on CPU")
	}
	if !runner.launch.requiresMMProjGPUOffload() {
		t.Fatal("exclusive projector not kept on GPU")
	}
}

func TestHostExpertLayerPlacement(t *testing.T) {
	_, model := writeTestGGUF(t, gguftest.KV{
		"general.architecture": "llama", "llama.block_count": uint32(3), "llama.expert_count": uint32(2),
	}, []*gguftest.Tensor{
		testGGUFTensor("blk.0.ffn_up.weight", gguf.TensorTypeF32, []uint64{2, 2}),
		testGGUFTensor("blk.1.ffn_up_exps.weight", gguf.TensorTypeF32, []uint64{2, 2, 2}),
	})
	gpus := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, ComputeMajor: 8}}
	t.Setenv("OLLAMA_MOE_RAM_LIMIT_MIB", "")
	t.Setenv("LLAMA_ARG_MOE_RAM_LIMIT_MIB", "")
	for _, tc := range []struct {
		name, all, layers string
		host              bool
	}{
		{"all experts", "1", "", true},
		{"first expert block", "0", "2", true},
		{"dense prefix", "0", "1", false},
		{"explicit zero", "0", "0", false},
		{"cleared", "", "", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := gpuExclusiveOptions(t)
			t.Setenv("LLAMA_ARG_N_CPU_MOE", "3")
			opts.RunnerEnv = map[string]string{"LLAMA_ARG_CPU_MOE": tc.all, "LLAMA_ARG_N_CPU_MOE": tc.layers}
			host := explicitHostExperts(opts, model.KV())
			if host != tc.host {
				t.Fatalf("host expert selection = %t", host)
			}
			if err := validateGPUExecution(opts, gpus, 4, host); (err != nil) != tc.host {
				t.Fatalf("exclusive without cache: %v", err)
			}
			opts.RunnerEnv["LLAMA_ARG_MOE_CACHE_MIB"] = "512"
			if err := validateGPUExecution(opts, gpus, 4, host); err != nil {
				t.Fatal(err)
			}

			// In ordinary mode there need not be a GPU expert cache. A host
			// embedding alone still doesn't prove partial text placement.
			runner, w := kvRuntimeFixture()
			w.hostExpertOverride = host
			_, _ = io.WriteString(w, "load_tensors: offloaded 4/4 layers to GPU\n"+
				"load_tensors: CUDA0 model buffer size = 512.00 MiB\n"+
				"load_tensors: CUDA_Host model buffer size = 128.00 MiB\n")
			want, placement := uint64(512<<20), "gpu"
			if tc.host {
				want, placement = 640<<20, "offload"
			}
			if total, gpu := runner.MemorySize(); total != want || gpu != 512<<20 {
				t.Errorf("memory = %d/%d MiB", total>>20, gpu>>20)
			}
			if got := runner.RuntimeMemory(); got.Placement != placement || got.WeightStreaming {
				t.Errorf("placement = %+v", got)
			}
		})
	}
}

func TestHostExpertPlacementFromWeightLimit(t *testing.T) {
	opts := gpuExclusiveOptions(t)
	t.Setenv("OLLAMA_MOE_RAM_LIMIT_MIB", "4096")
	t.Setenv("LLAMA_ARG_N_CPU_MOE", "")
	experts := func(arch string) *gguf.Metadata {
		t.Helper()
		_, m := writeTestGGUF(t, gguftest.KV{
			"general.architecture": arch, arch + ".block_count": uint32(3), arch + ".expert_count": uint32(2),
		}, []*gguftest.Tensor{testGGUFTensor("blk.1.ffn_gate_up_exps.weight", gguf.TensorTypeF32, []uint64{2, 2, 2})})
		return m.KV()
	}
	target := experts("qwen4exp")
	if explicitHostExperts(opts, experts(NemoChonkArchitecture)) {
		t.Fatal("native weight override leaked to companion")
	}
	gpus := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, ComputeMajor: 8}}
	check := func(wantHost bool) {
		t.Helper()
		host := explicitHostExperts(opts, target)
		if host != wantHost {
			t.Fatalf("host experts=%v, want %v", host, wantHost)
		}
		if err := validateGPUExecution(opts, gpus, 4, host); (err != nil) != wantHost {
			t.Fatalf("exclusive execution without a GPU cache, got %v", err)
		}
	}
	check(true)
	opts.RunnerEnv = map[string]string{"LLAMA_ARG_MOE_RAM_LIMIT_MIB": ""}
	check(false)
	opts.RunnerEnv["LLAMA_ARG_MOE_RAM_LIMIT_MIB"] = "1024"
	check(true)
	opts.RunnerEnv["LLAMA_ARG_N_CPU_MOE"] = "0"
	check(false)
	opts.RunnerEnv["LLAMA_ARG_N_CPU_MOE"] = "1" // dense prefix
	check(false)
	opts.RunnerEnv["LLAMA_ARG_N_CPU_MOE"] = ""
	check(true)
	zero := 0
	opts.MoeRAMLimitMiB = &zero
	check(false)
}

func TestGPUVRAMLimitWithoutExclusiveMode(t *testing.T) {
	opts := gpuExclusiveOptions(t)
	enabled, limit := false, 12288
	opts.GPUExclusive, opts.GPUVRAMLimitMiB = &enabled, &limit
	got, err := appendGPUExecutionArgs(nil, opts)
	if err != nil || !reflect.DeepEqual(got, []string{"--gpu-vram-limit-mib", "12288"}) {
		t.Fatalf("VRAM limit silently ignored: %v %v", got, err)
	}
}
