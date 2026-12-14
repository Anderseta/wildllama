package llm

import (
	"fmt"
	"io"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/ml"
)

func TestObservedPlacementExcludesHostContextAndIncludesAllocator(t *testing.T) {
	t.Setenv("OLLAMA_KV_CACHE_INITIAL_TOKENS", "0")
	model := loadTestGGUF(t, map[string]any{"general.architecture": "llama"})
	opts := api.DefaultOptions()
	devices := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA", ID: "fixture"}, TotalMemory: 16 << 30}}
	for index, log := range []string{
		"llama_kv_cache: CPU KV buffer size = 100.00 MiB\n",
		"llama_memory_recurrent: CPU RS buffer size = 100.00 MiB\n",
		"impl: CUDA0 MoE cache size = 32.00 MiB for 256.00 MiB of host experts\n",
		"wildllama_activity {\"kind\":\"kv_memory\",\"scope\":\"target\",\"gpu_bytes\":0,\"host_bytes\":1234,\"capacity_bytes\":1234}\n",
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
			t.Fatalf("host context became a full GPU placement: %q", log)
		}
		if log == "" && (!ok || bytes <= 2<<30) {
			t.Fatalf("placement missed observed allocator usage and headroom: %d", bytes)
		}
	}
}

func TestObservedPlacementUsesExactRunnerAndDeviceSignature(t *testing.T) {
	model := loadTestGGUF(t, map[string]any{"general.architecture": "llama"})
	opts := api.DefaultOptions()
	opts.NumCtx = 4096
	devices := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA", ID: "fixture"}, TotalMemory: 16 << 30}}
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
