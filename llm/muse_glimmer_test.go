package llm

import (
	"os/exec"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/ml"
)

func TestMuseGlimmerDraftAndWindowPlan(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	windows := make([]bool, 52)
	for i := range windows {
		windows[i] = i%4 != 3
	}
	meta := gguftest.KV{
		"general.architecture": "muse-glimmer", "muse-glimmer.block_count": uint32(52),
		"general.name": "Muse-Glimmer-1.5-30B", "muse-glimmer.embedding_length": uint32(64), "muse-glimmer.context_length": uint32(1048576),
		"muse-glimmer.attention.head_count": uint32(32), "muse-glimmer.attention.head_count_kv": uint32(2),
		"muse-glimmer.attention.key_length": uint32(128), "muse-glimmer.attention.value_length": uint32(128),
		"muse-glimmer.attention.sliding_window": uint32(2048), "muse-glimmer.attention.sliding_window_pattern": windows,
	}
	target := loadTestGGUF(t, meta)
	dmeta := gguftest.KV{
		"general.architecture": "dflash", "general.name": "Muse-Glimmer-1.5-30B", "dflash.selector_rank": uint32(16), "dflash.embedding_length": uint32(64),
		"dflash.block_count": uint32(5), "dflash.block_size": uint32(16), "dflash.selector_top_k": uint32(16),
		"dflash.attention.head_count": uint32(32), "dflash.attention.head_count_kv": uint32(8),
		"dflash.attention.key_length": uint32(128), "dflash.attention.value_length": uint32(128),
		"dflash.attention.sliding_window": uint32(2048), "dflash.attention.sliding_window_pattern": []bool{true, true, true, true, true},
		"dflash.target_layers": []uint32{2, 14, 26, 38, 50},
	}
	head := func() []*gguftest.Tensor {
		return []*gguftest.Tensor{
			testGGUFTensor("selector_hidden.weight", gguf.TensorTypeF32, []uint64{64, 16}),
			testGGUFTensor("fc.weight", gguf.TensorTypeF32, []uint64{320, 64}),
		}
	}
	path, _ := writeTestGGUF(t, dmeta, head())
	if kind, err := ExternalDraftType(path); err != nil || kind != draftTypeDFlash2 {
		t.Fatalf("kind %s: %v", kind, err)
	}
	cfg := LlamaServerConfig{DraftModelPath: path}
	opts := api.DefaultOptions()
	initial := 8192
	opts.NumCtx, opts.NumBatch, opts.NumUbatch, opts.KVCacheInitialTokens = 131072, 512, 256, &initial
	opts.RunnerEnv = map[string]string{"OLLAMA_KV_CACHE_TYPE": "f8_e4m3"}
	opts.SpeculativeType, opts.DraftNumPredict = draftTypeDFlash2, 15
	plan, err := cfg.PrepareDraft(target, opts)
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("WILDLLAMA_MUSE_LOOKUP", "")
	if got := appendDraftArgs(nil, plan.kind, path, opts, 1); !slices.Equal(got, []string{"--spec-type", "ngram-simple,draft-dflash2", "--spec-ngram-simple-size-n", "12", "--spec-ngram-simple-size-m", "127", "--spec-draft-n-max", "15", "--spec-draft-model", path}) {
		t.Fatalf("lookup arguments: %v", got)
	}
	if got := appendDraftArgs(nil, plan.kind, path, opts, 2); !slices.Equal(got, []string{"--spec-type", "draft-dflash2", "--spec-draft-n-max", "15", "--spec-draft-model", path}) {
		t.Fatalf("arguments: %v", got)
	}
	estimate := plan.EstimateServerVRAM("", target, opts, 1)
	const expected = (13*131072+39*2304)*2*128*2 + 5*2304*8*128*2*2
	if !estimate.Valid || estimate.KV != expected || estimate.InitialKV != expected {
		t.Fatalf("bad window plan: %+v want %d", estimate, expected)
	}
	opts.NumUbatch = 512
	if other := plan.EstimateServerVRAM("", target, opts, 1); other.KV != expected+39*256*2*128*2 {
		t.Fatalf("target batch leaked into DFlash-2 cache: %+v", other)
	}
	for _, kind := range []string{"draft-dflash", "draft-mtp", "draft-eagle3"} {
		opts.SpeculativeType = kind
		if _, err := cfg.PrepareDraft(target, opts); err == nil {
			t.Errorf("accepted %s", kind)
		}
	}
	opts.SpeculativeType, opts.DraftNumPredict = draftTypeDFlash2, 16
	if _, err := cfg.PrepareDraft(target, opts); err == nil {
		t.Fatal("accepted a proposal longer than the noise block")
	}
	opts.DraftNumPredict = 15
	if _, err := cfg.PrepareDraft(loadTestGGUF(t, gguftest.KV{"general.architecture": "llama"}), opts); err == nil {
		t.Fatal("accepted a different target")
	}
	for key, invalid := range map[string]any{
		"general.name":         "Muse Glimmer 1.0 30B",
		"dflash.selector_rank": uint32(128),
		"dflash.target_layers": []uint32{2, 14, 14, 38, 50},
	} {
		valid := dmeta[key]
		dmeta[key] = invalid
		cfg.DraftModelPath, _ = writeTestGGUF(t, dmeta, head())
		if _, err := cfg.PrepareDraft(target, opts); err == nil {
			t.Fatalf("accepted incompatible %s", key)
		}
		dmeta[key] = valid
	}
	dmeta["dflash.target_layers"] = []uint32{2, 14, 26, 38, 52}
	cfg.DraftModelPath, _ = writeTestGGUF(t, dmeta, head())
	if _, err := cfg.PrepareDraft(target, opts); err == nil {
		t.Fatal("out of range feature capture")
	}
	dmeta["general.name"] = "dflash2"
	cfg.DraftModelPath, _ = writeTestGGUF(t, dmeta, head())
	if kind, err := ExternalDraftType(cfg.DraftModelPath); err != nil || kind != draftTypeDFlash {
		t.Fatal("changed Qwen's native contract", kind, err)
	}
	if _, err := cfg.PrepareDraft(target, opts); err == nil {
		t.Fatal("accepted a different selector")
	}
	opts.SpeculativeType = "none"
	if p, err := cfg.PrepareDraft(target, opts); err != nil || p.model != nil || cfg.DraftModelPath != "" {
		t.Fatal("disabled draft retained", err)
	}
}

func TestMuseGlimmerIsolatesNativeDiscovery(t *testing.T) {
	t.Setenv("GGML_BACKEND_PATH", "unrelated-backend")
	t.Setenv("LLAMA_ARG_BATCH", "32")
	t.Setenv("LLAMA_ARG_UBATCH", "16")
	launch := llamaServerLaunchConfig{opts: api.Options{Runner: api.Runner{NumBatch: 512, NumUbatch: 256}}}
	env := map[string]string{"GGML_BACKEND_PATH": "", "LLAMA_ARG_BATCH": "512", "LLAMA_ARG_UBATCH": "256"}
	launch.setMuseEnvironment(env)
	cmd := &exec.Cmd{}
	SetupLlamaServerCommandEnv(cmd, "llama-server", nil, env)
	for _, entry := range cmd.Env {
		key, _, _ := strings.Cut(entry, "=")
		switch strings.ToUpper(key) {
		case "GGML_BACKEND_PATH", "LLAMA_ARG_BATCH", "LLAMA_ARG_UBATCH":
			t.Fatalf("unexpected override %q", entry)
		}
	}
	if got := appendBatchArgs(nil, launch.opts, false, 1); !slices.Equal(got, []string{"-b", "512", "-ub", "256"}) {
		t.Fatal(got)
	}
	launch.opts.NumBatch, launch.opts.NumUbatch = 0, 0
	env = map[string]string{"LLAMA_ARG_BATCH": "128", "LLAMA_ARG_UBATCH": "64"}
	launch.setMuseEnvironment(env)
	if env["LLAMA_ARG_BATCH"] != "128" || env["LLAMA_ARG_UBATCH"] != "64" {
		t.Fatal("lost profile fallback", env)
	}
}

func TestMuseGlimmerNativeControls(t *testing.T) {
	if nativeEngineDirectory(MuseGlimmerArchitecture) != "nemochonk" || !MuseGlimmerEffort(MuseGlimmerArchitecture, "reasoning_effort xhigh") ||
		MuseGlimmerEffort("qwen4exp", "reasoning_effort xhigh") || MuseGlimmerEffort(MuseGlimmerArchitecture, "older template") {
		t.Fatal("architecture or effort detection")
	}
	for _, key := range []string{"LLAMA_ARG_SPEC_DRAFT_SAMPLING", "LLAMA_ARG_N_GPU_LAYERS_DRAFT", "LLAMA_ARG_SPEC_DRAFT_N_UBATCH", "LLAMA_ARG_CTX_CHECKPOINTS", "WILDLLAMA_MUSE_TOPK", "WILDLLAMA_MUSE_GRID"} {
		t.Setenv(key, "")
	}
	launch := llamaServerLaunchConfig{opts: api.DefaultOptions(), modelArch: MuseGlimmerArchitecture, draftType: draftTypeDFlash2, museDraftBytes: 1573620736,
		gpus: []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}}}, config: LlamaServerConfig{DraftModelPath: "assistant"}}
	env := map[string]string{"LLAMA_ARG_FIT_TARGET": "192"}
	launch.setMuseEnvironment(env)
	if env["WILDLLAMA_MUSE_DRAFT_RESERVED"] != "1" || env["WILDLLAMA_MUSE_TOPK"] != "1" || env["WILDLLAMA_MUSE_GRID"] != "1" || env["LLAMA_ARG_CTX_CHECKPOINTS"] != "8" || env["LLAMA_ARG_SPEC_DRAFT_SAMPLING"] != "probabilistic" || env["LLAMA_ARG_FIT_TARGET"] != "2141" || env["LLAMA_ARG_N_GPU_LAYERS_DRAFT"] != "all" || env["LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K"] != "" {
		t.Fatalf("draft setup %v", env)
	}
	env = map[string]string{"WILDLLAMA_MUSE_GRID": "0"}
	launch.setMuseEnvironment(env)
	if env["WILDLLAMA_MUSE_GRID"] != "0" {
		t.Fatal("explicit grid preference was overwritten")
	}
	launch.opts.NumGPU = 0
	env = map[string]string{"LLAMA_ARG_FIT_TARGET": "192"}
	launch.setMuseEnvironment(env)
	if env["LLAMA_ARG_FIT_TARGET"] != "192" || env["LLAMA_ARG_N_GPU_LAYERS_DRAFT"] != "" {
		t.Fatal("CPU path changed", env)
	}
}

func TestMuseDFlashFastPath(t *testing.T) {
	keys := []string{"OMP_WAIT_POLICY", "WILDLLAMA_MUSE_BLOCKING", "WILDLLAMA_MUSE_TREE", "WILDLLAMA_MUSE_PACK"}
	for _, key := range append(keys, "WILDLLAMA_MUSE_TOPK") {
		t.Setenv(key, "")
	}
	launch := llamaServerLaunchConfig{
		opts: api.DefaultOptions(), draftType: draftTypeDFlash2, museDraftBytes: 1573620736,
		gpus: []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}}}, numParallel: 1,
		config: LlamaServerConfig{DraftModelPath: "assistant"},
	}
	launch.opts.DraftNumPredict = 15
	resolve := func() map[string]string {
		env := map[string]string{"LLAMA_ARG_FIT_TARGET": "192"}
		launch.setMuseEnvironment(env)
		return env
	}
	env := resolve()
	if env["OMP_WAIT_POLICY"] != "PASSIVE" || env["WILDLLAMA_MUSE_BLOCKING"] != "1" ||
		env["WILDLLAMA_MUSE_TREE"] != "1" || env["WILDLLAMA_MUSE_PACK"] != "1" ||
		env["LLAMA_ARG_FIT_TARGET"] != "2157" {
		t.Fatal("missing accelerator or VRAM reservation", env)
	}
	launch.opts.RunnerEnv = map[string]string{"OMP_WAIT_POLICY": "ACTIVE", "WILDLLAMA_MUSE_TREE": "0",
		"WILDLLAMA_MUSE_PACK": "0", "WILDLLAMA_MUSE_BLOCKING": "0"}
	env = resolve()
	for _, key := range keys {
		if env[key] != "" {
			t.Fatal("overrode explicit environment", env)
		}
	}
	if env["LLAMA_ARG_FIT_TARGET"] != "2141" {
		t.Fatal("unexpected logits reservation", env)
	}
	launch.opts.RunnerEnv = nil
	launch.numParallel = 2
	env = resolve()
	for _, key := range keys {
		if env[key] != "" {
			t.Fatal("single-slot path enabled for parallel requests", env)
		}
	}
	launch.numParallel = 1
	launch.opts.NumGPU = 0
	env = resolve()
	for _, key := range keys {
		if env[key] != "" {
			t.Fatal("GPU path enabled for CPU", env)
		}
	}
}
