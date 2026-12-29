package llm

import (
	"fmt"
	"io"
	"os"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/ml"
)

func TestObservedPlacementChecksEveryModelFile(t *testing.T) {
	t.Setenv("OLLAMA_KV_CACHE_INITIAL_TOKENS", "0")
	t.Setenv("WILDLLAMA_COMPUTE_GROWTH", "0")
	opts := api.DefaultOptions()
	devices := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA", ID: "split-fixture"}, TotalMemory: 16 << 30}}
	part := func(name string) string {
		path, _ := writeTestGGUF(t, gguftest.KV{"general.architecture": "llama"}, []*gguftest.Tensor{
			testGGUFTensor(name, gguf.TensorTypeF32, []uint64{1}),
		})
		return path
	}
	first, second := part("one"), part("two")
	var cache gguf.BlobCache
	read := func() *gguf.Model {
		m, err := cache.ReadModel(first, 0, second)
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	runner := &llamaServerRunner{modelPath: first, metadata: read(), memGPU: 4 << 30, totalLayers: 8, gpuLayers: 8,
		launch: llamaServerLaunchConfig{numParallel: 1, opts: opts, gpus: devices}}
	runner.rememberPlacement()
	if _, ok := ObservedServerVRAM(first, read(), opts, devices, 1, LlamaServerConfig{}); !ok {
		t.Fatal("unchanged split model lost its placement")
	}
	for path, name := range map[string]string{second: "new", first: "alt"} {
		old, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		replacement := part(name)
		if err := os.Chtimes(replacement, old.ModTime(), old.ModTime()); err != nil {
			t.Fatal(err)
		}
		if err := os.Rename(replacement, path); err != nil {
			t.Fatal(err)
		}
		runner.metadata = read()
		if _, ok := ObservedServerVRAM(first, runner.metadata, opts, devices, 1, LlamaServerConfig{}); ok {
			t.Fatal("same-size replacement reused the previous placement", path)
		}
		runner.rememberPlacement()
	}
}

func TestObservedPlacementExcludesHostContextAndIncludesAllocator(t *testing.T) {
	t.Setenv("OLLAMA_KV_CACHE_INITIAL_TOKENS", "0")
	t.Setenv("WILDLLAMA_COMPUTE_GROWTH", "0")
	model := loadTestGGUF(t, map[string]any{"general.architecture": "llama"})
	opts := api.DefaultOptions()
	devices := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA", ID: "fixture"}, TotalMemory: 16 << 30}}
	for index, log := range []string{
		"llama_kv_cache: CPU KV buffer size = 100.00 MiB\n",
		"llama_memory_recurrent: CPU RS buffer size = 100.00 MiB\n",
		"impl: CUDA0 MoE cache size = 32.00 MiB for 256.00 MiB of host experts\n",
		"wildllama_activity {\"kind\":\"kv_memory\",\"scope\":\"target\",\"gpu_bytes\":0,\"host_bytes\":1234,\"capacity_bytes\":1234}\n",
		"llama_kv_cache: CUDA0 KV buffer size = 32.00 MiB\nKV growth: 2048 initial cells, 65536 logical cells, 1024.00 MiB virtual capacity\n",
		"wildllama_activity {\"kind\":\"kv_memory\",\"scope\":\"target\",\"gpu_bytes\":1024,\"host_bytes\":0,\"capacity_bytes\":4096}\n",
		"",
	} {
		runner, writer := kvRuntimeFixture()
		runner.status = NewStatusWriter(io.Discard)
		writer.inner = runner.status
		runner.metadata = model
		runner.modelPath = fmt.Sprintf("fixture-host-context-%d", index)
		runner.launch = llamaServerLaunchConfig{numParallel: 1, opts: opts, gpus: devices}
		_, _ = io.WriteString(writer, "load_tensors: offloaded 33/33 layers to GPU\n"+
			"load_tensors: CUDA0 model buffer size = 1000.00 MiB\n"+
			"wildllama_activity {\"kind\":\"memory\",\"stage\":\"cuda\",\"memory\":{\"vram_bytes\":2147483648}}\n"+log)
		runner.rememberPlacement()
		bytes, ok := ObservedServerVRAM(runner.modelPath, model, opts, devices, 1, LlamaServerConfig{})
		if log != "" && ok {
			t.Errorf("partial context became a full GPU placement: %q", log)
		}
		if log == "" && (!ok || bytes <= 2<<30) {
			t.Fatalf("placement missed observed allocator usage and headroom: %d", bytes)
		}
	}
}

func TestObservedPlacementRequiresStableReservation(t *testing.T) {
	t.Setenv("OLLAMA_KV_CACHE_INITIAL_TOKENS", "0")
	t.Setenv("WILDLLAMA_COMPUTE_GROWTH", "0")
	t.Setenv("WILDLLAMA_COMPACT_ATTN_MASK", "1")
	model := loadTestGGUF(t, gguftest.KV{"general.architecture": "llama"})
	opts := api.DefaultOptions()
	devices := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA", ID: "fixture-reservation"}, TotalMemory: 16 << 30}}
	runner, writer := kvRuntimeFixture()
	runner.modelPath, runner.metadata = "fixture-reservation", model
	runner.launch = llamaServerLaunchConfig{numParallel: 1, opts: opts, gpus: devices}
	_, _ = io.WriteString(writer, "load_tensors: offloaded 33/33 layers to GPU\n"+
		"load_tensors: CUDA0 model buffer size = 1024.00 MiB\n"+
		"wildllama_activity {\"kind\":\"kv_memory\",\"scope\":\"target\",\"gpu_bytes\":2147483648,\"host_bytes\":0,\"capacity_bytes\":2147483648}\n")
	runner.rememberPlacement()
	observed := func() (uint64, bool) {
		return ObservedServerVRAM(runner.modelPath, model, runner.launch.opts, devices, 1, runner.launch.config)
	}
	if bytes, ok := observed(); !ok || bytes < 3<<30 {
		t.Errorf("missing committed GPU cache: bytes=%d hit=%t", bytes, ok)
	}
	t.Setenv("WILDLLAMA_COMPACT_ATTN_MASK", "0")
	if _, ok := observed(); ok {
		t.Error("reused compact attention mask allocation for a full mask")
	}
	t.Setenv("WILDLLAMA_COMPACT_ATTN_MASK", "1")
	t.Setenv("WILDLLAMA_COMPUTE_GROWTH", "1")
	if _, ok := observed(); ok {
		t.Error("reused placement after enabling compute growth")
	}
	runner.launch.opts.RunnerEnv = map[string]string{"WILDLLAMA_COMPUTE_GROWTH": "1"}
	runner.rememberPlacement()
	if _, ok := observed(); ok {
		t.Error("initial compute buffer size was cached as a full reservation")
	}
	runner.launch.opts.RunnerEnv["WILDLLAMA_COMPUTE_GROWTH"] = "0"
	runner.rememberPlacement()
	if _, ok := observed(); !ok {
		t.Error("runner override disabling compute growth was ignored")
	}
}

func TestObservedPlacementUsesExactRunnerAndDeviceSignature(t *testing.T) {
	t.Setenv("OLLAMA_KV_CACHE_INITIAL_TOKENS", "0")
	t.Setenv("WILDLLAMA_COMPUTE_GROWTH", "0")
	model := loadTestGGUF(t, map[string]any{"general.architecture": "llama"})
	opts := api.DefaultOptions()
	opts.NumCtx = 4096
	devices := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA", ID: "fixture"}, LibraryPath: []string{"cuda_v12"}, TotalMemory: 16 << 30}}
	runner := &llamaServerRunner{modelPath: "fixture-observed", metadata: model, memGPU: 4 << 30, totalLayers: 8, gpuLayers: 8,
		launch: llamaServerLaunchConfig{numParallel: 1, opts: opts, gpus: devices}}
	runner.rememberPlacement()
	bytes, ok := ObservedServerVRAM(runner.modelPath, model, opts, devices, 1, LlamaServerConfig{})
	if !ok || bytes <= 4<<30 {
		t.Fatal("observed scratch/allocator headroom was not retained")
	}
	opts.NumUbatch = 128
	if _, ok := ObservedServerVRAM(runner.modelPath, model, opts, devices, 1, LlamaServerConfig{}); ok {
		t.Fatal("microbatch changed without invalidating observation")
	}
	opts.NumUbatch = 0
	devices[0].LibraryPath[0] = "cuda_v13"
	if _, ok := ObservedServerVRAM(runner.modelPath, model, opts, devices, 1, LlamaServerConfig{}); ok {
		t.Fatal("backend build changed without invalidating observation")
	}
	devices[0].LibraryPath[0] = "cuda_v12"
	devices[0].DriverMinor++
	if _, ok := ObservedServerVRAM(runner.modelPath, model, opts, devices, 1, LlamaServerConfig{}); ok {
		t.Fatal("driver changed without invalidating observation")
	}
}

func TestObservedPlacementSkipsNativeDraftDetection(t *testing.T) {
	model := loadTestGGUF(t, map[string]any{"general.architecture": "llama"})
	opts := api.DefaultOptions()
	devices := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA", ID: "draft-fixture"}, TotalMemory: 16 << 30}}
	cfg := LlamaServerConfig{DraftModelPath: "native-detection.gguf"}
	runner := &llamaServerRunner{modelPath: "fixture-native-draft", metadata: model, memGPU: 4 << 30, totalLayers: 8, gpuLayers: 8,
		launch: llamaServerLaunchConfig{numParallel: 1, opts: opts, gpus: devices, config: cfg}}
	runner.rememberPlacement()
	if _, ok := ObservedServerVRAM(runner.modelPath, model, opts, devices, 1, cfg); ok {
		t.Fatal("sidecar with native algorithm detection reused a placement")
	}
	key := placementKey(runner.modelPath, model, opts, devices, 1, cfg)
	placements.Lock()
	defer placements.Unlock()
	if _, ok := placements.entries[key]; ok {
		t.Fatal("sidecar with native algorithm detection saved a placement")
	}
}
