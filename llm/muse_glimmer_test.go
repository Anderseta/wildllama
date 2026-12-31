package llm

import (
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/ml"
)

func TestMuseGlimmerDraftAndWindowPlan(t *testing.T) {
	t.Setenv("OLLAMA_GPU_OVERHEAD", "0")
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
			testGGUFTensor("selector_predecessor.weight", gguf.TensorTypeF32, []uint64{16, 32}),
			testGGUFTensor("selector_successor.weight", gguf.TensorTypeF32, []uint64{16, 32}),
		}
	}
	t.Run("incomplete selector with metadata-only target", func(t *testing.T) {
		for _, parts := range [][]*gguftest.Tensor{head()[:2], head()[:3], append(head()[:3],
			testGGUFTensor("selector_successor.weight", gguf.TensorTypeF32, []uint64{16, 31}))} {
			_, draft := writeTestGGUF(t, dmeta, parts)
			if err := ValidateMuseAssistant(target.KV(), draft, 15); err == nil {
				t.Errorf("accepted inconsistent draft with %d tensors", len(parts))
			}
		}
	})
	t.Run("token count must match shared vocabulary", func(t *testing.T) {
		_, draft := writeTestGGUF(t, dmeta, head())
		m := loadTestGGUF(t, gguftest.KV{
			"general.architecture": "muse-glimmer", "muse-glimmer.block_count": uint32(52),
			"muse-glimmer.embedding_length": uint32(64), "tokenizer.ggml.tokens": make([]string, 33),
		})
		if err := ValidateMuseAssistant(m.KV(), draft, 15); err == nil {
			t.Fatal("accepted selector with fewer rows than target tokens")
		}
	})
	path, _ := writeTestGGUF(t, dmeta, head())
	t.Run("packed target only admits automatic speculation with space", func(t *testing.T) {
		_, packed := writeTestGGUF(t, meta, []*gguftest.Tensor{
			testGGUFTensor("blk.0.attn_q.weight", gguf.TensorTypeTQ1_G, []uint64{256, 1}),
		})
		opts := api.DefaultOptions()
		opts.NumCtx, opts.NumBatch, opts.DraftNumPredict = 32768, 512, 15
		for _, tc := range []struct {
			mode string
			free uint64
			use  bool
		}{
			{"auto", 1, false}, {"", 1, false}, {"auto", 14 << 30, true},
			{draftTypeDFlash2, 1, true}, {"none", 14 << 30, false},
		} {
			opts.SpeculativeType = tc.mode
			cfg := LlamaServerConfig{DraftModelPath: path, DraftRevision: "test"}
			gpus := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, FreeMemory: tc.free}}
			plan, err := cfg.PrepareDraftForDevices(packed, opts, gpus, 1)
			if err != nil || (plan.kind == draftTypeDFlash2) != tc.use || (plan.model != nil) != tc.use ||
				(cfg.DraftModelPath != "") != tc.use || (cfg.DraftRevision != "") != tc.use {
				t.Fatalf("test %+v: path %q, type %q: %v", tc, cfg.DraftModelPath, plan.kind, err)
			}
		}
	})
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
	for _, kind := range []string{"draft-dflash", "draft-mtp", "draft-eagle3", "draft-simple"} {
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

func TestMuseAssistantMatchesPackedTarget(t *testing.T) {
	for _, tc := range []struct {
		name, revision           string
		width, depth, candidates uint32
		markov, valid            bool
	}{
		{"compatible", "1.5", 64, 1, 16, false, true},
		{"different version", "1.4", 64, 1, 16, false, false},
		{"inconsistent embedding", "1.5", 32, 1, 16, false, false},
		{"stacked matrices", "1.5", 64, 2, 16, false, false},
		{"too many candidates", "1.5", 64, 1, 33, false, false},
		{"Markov head", "1.5", 64, 1, 16, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			main := gguftest.KV{"general.architecture": "muse-glimmer", "general.name": "Muse-Glimmer-1.5-30B",
				"muse-glimmer.block_count": uint32(4), "muse-glimmer.embedding_length": uint32(64)}
			_, target := writeTestGGUF(t, main, []*gguftest.Tensor{
				testGGUFTensor("token_embd.weight", gguf.TensorTypeF32, []uint64{uint64(tc.width), 32}),
			})
			meta := gguftest.KV{"general.architecture": "dflash", "general.name": "DFlash2_Muse_Glimmer_v" + tc.revision + "_Q4_0",
				"dflash.embedding_length": uint32(64), "dflash.block_count": uint32(2), "dflash.block_size": uint32(16),
				"dflash.selector_top_k": tc.candidates, "dflash.selector_rank": uint32(8), "dflash.target_layers": []uint32{1, 3}}
			parts := []*gguftest.Tensor{
				testGGUFTensor("selector_hidden.weight", gguf.TensorTypeF32, []uint64{64, 8, uint64(tc.depth), 1}),
				testGGUFTensor("fc.weight", gguf.TensorTypeF32, []uint64{128, 64}),
				testGGUFTensor("selector_predecessor.weight", gguf.TensorTypeF32, []uint64{8, 32}),
				testGGUFTensor("selector_successor.weight", gguf.TensorTypeF32, []uint64{8, 32}),
			}
			if tc.markov {
				parts = append(parts, testGGUFTensor("markov_w1.weight", gguf.TensorTypeF32, []uint64{8, 8}))
			}
			_, draft := writeTestGGUF(t, meta, parts)
			if err := ValidateMuseAssistant(target.KV(), draft, 15); (err == nil) != tc.valid {
				t.Fatalf("valid=%t error=%v", tc.valid, err)
			}
			if tc.valid {
				for _, vocab := range []uint64{32, 31} {
					_, untied := writeTestGGUF(t, main, []*gguftest.Tensor{
						testGGUFTensor("token_embd.weight", gguf.TensorTypeF32, []uint64{64, 32}),
						testGGUFTensor("output.weight", gguf.TensorTypeF32, []uint64{64, vocab, 1}),
					})
					if err := ValidateMuseAssistant(untied.KV(), draft, 15); (err == nil) != (vocab == 32) {
						t.Fatalf("output vocab=%d error=%v", vocab, err)
					}
				}
			}
		})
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
	if env["LLAMA_ARG_FIT_TARGET"] != "192" || env["LLAMA_ARG_N_GPU_LAYERS_DRAFT"] != "0" {
		t.Fatal("CPU path changed", env)
	}
}

func TestMuseProfileOwnsNativeInputs(t *testing.T) {
	stale := []string{
		"LLAMA_ARG_MODEL", "LLAMA_ARG_MODEL_URL", "LLAMA_ARG_HF_REPO", "LLAMA_ARG_HF_FILE", "LLAMA_ARG_SHARD",
		"LLAMA_ARG_MMPROJ", "LLAMA_ARG_MMPROJ_URL", "LLAMA_ARG_SPEC_TYPE", "LLAMA_ARG_SPEC_DRAFT_MODEL",
		"LLAMA_ARG_SPEC_DRAFT_HF_REPO", "LLAMA_ARG_DRAFT_MAX", "LLAMA_ARG_DRAFT_MIN", "WILDLLAMA_MUSE_DRAFT_RESERVED",
		"LLAMA_ARG_MOE_CACHE_MIB", "LLAMA_ARG_MOE_CACHE_FIT", "LLAMA_ARG_MOE_CACHE_CPU_SHARE",
		"LLAMA_ARG_N_CPU_MOE", "LLAMA_ARG_CPU_MOE",
	}
	for _, key := range stale {
		t.Setenv(key, "1")
	}
	t.Setenv("LLAMA_ARG_N_GPU_LAYERS_DRAFT", "all")
	t.Setenv("LLAMA_ARG_IMAGE_MAX_TOKENS", "1536")
	t.Setenv("LLAMA_ARG_CTX_CHECKPOINTS", "3")
	opts := api.DefaultOptions()
	opts.RunnerEnv = map[string]string{"LLAMA_ARG_MOE_CACHE_MIB": "auto", "LLAMA_ARG_FIT_TARGET": "256"}
	opts.NumGPU = 0
	launch := llamaServerLaunchConfig{modelArch: MuseGlimmerArchitecture, opts: opts, numParallel: 1}
	child := func() map[string]string {
		env := cloneStringMap(launch.opts.RunnerEnv)
		launch.setMuseEnvironment(env)
		launch.setBackendEnvironment(env)
		cmd := &exec.Cmd{}
		SetupLlamaServerCommandEnv(cmd, "llama-server", nil, env)
		result := map[string]string{}
		for _, entry := range cmd.Env {
			key, value, _ := strings.Cut(entry, "=")
			result[strings.ToUpper(key)] = value
		}
		for _, key := range stale {
			if _, ok := result[key]; ok {
				t.Errorf("inherited stale %s", key)
			}
		}
		if result["LLAMA_ARG_IMAGE_MAX_TOKENS"] != "1536" || result["LLAMA_ARG_CTX_CHECKPOINTS"] != "3" || result["LLAMA_ARG_FIT_TARGET"] != "256" {
			t.Error("valid memory controls changed")
		}
		return result
	}
	child() // no companion or projector selected
	launch.draftType, launch.config.DraftModelPath, launch.opts.DraftNumPredict = draftTypeDFlash2, "assistant.gguf", 15
	launch.projectors = []string{"vision.gguf"}
	if env := child(); env["LLAMA_ARG_N_GPU_LAYERS_DRAFT"] != "0" {
		t.Fatal("draft escaped explicit CPU placement")
	}
	params := appendMMProjArgs(nil, launch)
	params = appendDraftArgs(params, launch.draftType, launch.config.DraftModelPath, launch.opts, 1)
	if !slices.Equal(params, []string{"--mmproj", "vision.gguf", "--no-mmproj-offload", "--spec-type", draftTypeDFlash2, "--spec-draft-n-max", "15", "--spec-draft-model", "assistant.gguf"}) {
		t.Fatal(params)
	}
}

func TestMuseCompanionSkipsUnsupportedPolicies(t *testing.T) {
	exe, backend := tuningTestPayload(t)
	previousPath, read := ml.LibOllamaPath, nativeRuntimeFeatures.read
	t.Cleanup(func() { ml.LibOllamaPath, nativeRuntimeFeatures.read = previousPath, read })
	ml.LibOllamaPath = filepath.Dir(exe)
	base := llamaCppBinaryName("llama-server", runtime.GOOS)
	for _, dir := range []string{"nemochonk", "inkling2"} {
		if err := os.Mkdir(filepath.Join(ml.LibOllamaPath, dir), 0700); err != nil {
			t.Fatal(err)
		}
	}
	for _, dir := range []string{"", "nemochonk", "inkling2"} {
		if err := os.WriteFile(filepath.Join(ml.LibOllamaPath, dir, base), []byte("launcher"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	queries := 0
	nativeRuntimeFeatures.read = func(string, []string) ([]byte, error) {
		queries++
		return []byte(`{"schema":1,"environment":["WILDLLAMA_PREFIX_RAM_ADAPTIVE"]}`), nil
	}
	t.Setenv("WILDLLAMA_CUDA_TUNING_DIR", t.TempDir())
	t.Setenv(handoffBudgetEnv, "32")
	launch := llamaServerLaunchConfig{
		numParallel: 1, config: LlamaServerConfig{ManifestDigest: "manifest"},
		gpus: []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "cuda"}}}, gpuLibs: []string{filepath.Dir(backend)},
	}
	launch.opts.RunnerEnv = map[string]string{"LLAMA_ARG_CACHE_RAM": "64"}
	payloads := func() int {
		count := 0
		tuningPayloadDigests.Range(func(_, _ any) bool { count++; return true })
		return count
	}
	before := payloads()
	for _, arch := range []string{MuseGlimmerArchitecture, NemoChonkArchitecture, inkling2Architecture} {
		launch.modelArch = arch
		if h := newImageHandoff(launch, false); h != nil {
			t.Fatalf("unexpected handoff for %s", arch)
		}
		env := map[string]string{adaptivePrefixCacheEnvironment: "1", "WILDLLAMA_SLOT_RAM_ADAPTIVE": "1",
			"GGML_CUDA_TUNING_CACHE": "policy", "GGML_CUDA_TUNING_FINGERPRINT": "digest"}
		launch.setRuntimePolicies(env, exe)
		for k, v := range env {
			if v != "" {
				t.Fatalf("%s inherited %s", arch, k)
			}
		}
		if queries != 0 || payloads() != before {
			t.Fatalf("unsupported runtime query or hash for %s", arch)
		}
	}
	launch.modelArch = "qwen4exp"
	env := map[string]string{}
	launch.setRuntimePolicies(env, exe)
	if queries != 1 || payloads() != before+1 || env[adaptivePrefixCacheEnvironment] != "1" || env["WILDLLAMA_SLOT_RAM_ADAPTIVE"] != "1" {
		t.Fatal("primary runner did not query capabilities and hash its payload")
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

func TestMusePackedTernaryDispatch(t *testing.T) {
	for _, tc := range []struct {
		kind gguf.TensorType
		want bool
	}{{gguf.TensorTypeF32, false}, {gguf.TensorTypeTQ1_G, true}} {
		_, f := writeTestGGUF(t, gguftest.KV{"general.architecture": MuseGlimmerArchitecture}, []*gguftest.Tensor{
			testGGUFTensor("token_embd.weight", gguf.TensorTypeF32, []uint64{256, 1}),
			testGGUFTensor("blk.0.attn_q.weight", tc.kind, []uint64{256, 1}),
		})
		if hasTernaryGains(f.KV()) != tc.want {
			t.Fatal("tensor dispatch", tc.kind)
		}
	}
	for _, tc := range []struct {
		name         string
		major, minor int
		tq           bool
		graph        string
	}{
		{"Pascal", 6, 1, true, "1"}, {"other Pascal", 6, 0, true, ""}, {"Blackwell", 12, 0, true, ""}, {"original Muse", 6, 1, false, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			gpu := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "CUDA"}, ComputeMajor: tc.major, ComputeMinor: tc.minor}
			env := map[string]string{"WILDLLAMA_TQ1G_GRAPHS": "1"}
			launch := llamaServerLaunchConfig{ternaryGains: tc.tq, opts: api.DefaultOptions(), gpus: []ml.DeviceInfo{gpu}}
			launch.setMuseEnvironment(env)
			if env["WILDLLAMA_TQ1G_GRAPHS"] != tc.graph {
				t.Error("unexpected Pascal graph override", env)
			}
			launch.opts.NumGPU = 0
			launch.setMuseEnvironment(env)
			if env["WILDLLAMA_TQ1G_GRAPHS"] != "" {
				t.Fatal("CPU graph override")
			}
		})
	}
}

func TestTernaryAssistantFits(t *testing.T) {
	t.Setenv("OLLAMA_GPU_OVERHEAD", "0")
	estimate := ServerVRAMEstimate{Weights: 8750 << 20, KV: 320 << 20, Auxiliary: 500 << 20, Valid: true}
	opts := api.DefaultOptions()
	opts.NumBatch, opts.NumCtx = 512, 32768
	for _, tc := range []struct {
		free             uint64
		numGPU, parallel int
		fit              bool
	}{
		{7448, -1, 1, false}, {14800, -1, 1, true}, {14800, 53, 1, true},
		{14800, 52, 1, false}, {14800, 0, 1, false}, {14800, -1, 2, false},
	} {
		gpus := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, FreeMemory: tc.free << 20}}
		opts.NumGPU = tc.numGPU
		if got := ternaryAssistantFits(estimate, gpus, opts, tc.parallel, 53); got != tc.fit {
			t.Errorf("fit %v for %+v", got, tc)
		}
	}
}

func TestTernaryDeviceHeadroom(t *testing.T) {
	const mib = 1 << 20
	opts := api.DefaultOptions()
	opts.NumBatch, opts.NumGPU = 512, -1
	opts.RunnerEnv = map[string]string{"LLAMA_ARG_UBATCH": ""}
	estimate := ServerVRAMEstimate{Weights: 7000 * mib, Auxiliary: 256 * mib, Valid: true}
	for _, tc := range []struct {
		name                 string
		total, free, reserve uint64
		fit                  bool
		ubatch               int
	}{
		{"exact fit", 8192, 8192, 424, true, 0},
		{"below fit", 8192, 8192, 425, false, 0},
		{"scratch limited", 8192, 8192, 1024, false, 384},
		{"free exceeds total", 7168, 8192, 128, false, 256},
		{"reserve exceeds free", 8192, 8192, 9000, false, 256},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("OLLAMA_GPU_OVERHEAD", strconv.FormatUint(tc.reserve*mib, 10))
			devices := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, TotalMemory: tc.total * mib, FreeMemory: tc.free * mib}}
			if got := ternaryAssistantFits(estimate, devices, opts, 1, 53); got != tc.fit {
				t.Errorf("assistant fit = %t, want %t", got, tc.fit)
			}
			if got := ternaryLaunchOptions(opts, devices, estimate.Weights); got.NumUbatch != tc.ubatch {
				t.Errorf("physical batch = %d, want %d", got.NumUbatch, tc.ubatch)
			}
		})
	}
}

func TestTernaryRunnerVRAMLimit(t *testing.T) {
	const mib = 1 << 20
	t.Setenv("OLLAMA_GPU_OVERHEAD", strconv.Itoa(256*mib))
	devices := []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, TotalMemory: 16384 * mib, FreeMemory: 12288 * mib}}
	estimate := ServerVRAMEstimate{Weights: 7000 * mib, Auxiliary: 256 * mib, Valid: true}
	for _, tc := range []struct {
		limit, batch int
		fit          bool
	}{
		{0, 0, true}, {7768, 0, true}, {7767, 0, false},
		{7200, 384, false}, {7050, 256, false},
	} {
		opts := api.DefaultOptions()
		opts.NumBatch, opts.NumGPU = 512, -1
		opts.RunnerEnv = map[string]string{"LLAMA_ARG_UBATCH": ""}
		opts.GPUVRAMLimitMiB = &tc.limit
		if got := ternaryAssistantFits(estimate, devices, opts, 1, 53); got != tc.fit {
			t.Errorf("limit %d MiB: assistant fit %t, want %t", tc.limit, got, tc.fit)
		}
		if got := ternaryLaunchOptions(opts, devices, estimate.Weights); got.NumUbatch != tc.batch {
			t.Errorf("limit %d MiB: microbatch %d, want %d", tc.limit, got.NumUbatch, tc.batch)
		}
	}
}

func TestTernaryPhysicalBatch(t *testing.T) {
	t.Setenv("OLLAMA_GPU_OVERHEAD", "0")
	const packed = 7251 << 20
	t.Setenv("LLAMA_ARG_UBATCH", "")
	t.Setenv("LLAMA_ARG_BATCH", "")
	for _, tc := range []struct {
		name                string
		free                uint64
		batch, ub, expected int
		env                 string
	}{
		{"tight", 7240, 512, 0, 256, ""},
		{"room", 7450, 512, 0, 384, ""},
		{"larger GPU", 14800, 512, 0, 0, ""},
		{"auto", 7130, 0, 0, 256, ""},
		{"explicit", 7210, 512, 416, 416, ""},
		{"profile", 7210, 512, 0, 0, "320"},
		{"logical bound", 7110, 128, 0, 128, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := api.DefaultOptions()
			opts.NumBatch = tc.batch
			opts.NumUbatch = tc.ub
			opts.NumCtx = 32768
			opts.RunnerEnv = map[string]string{"LLAMA_ARG_UBATCH": tc.env}
			gpu := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "CUDA"}, FreeMemory: tc.free << 20}
			got := ternaryLaunchOptions(opts, []ml.DeviceInfo{gpu}, packed)
			if got.NumUbatch != tc.expected || got.NumCtx != opts.NumCtx || got.NumBatch != opts.NumBatch || got.NumGPU != opts.NumGPU {
				t.Fatalf("batch %d / %d, ctx %d, GPU layers %d", got.NumBatch, got.NumUbatch, got.NumCtx, got.NumGPU)
			}
			if cpu := ternaryLaunchOptions(opts, nil, packed); cpu.NumUbatch != tc.ub {
				t.Error("CPU settings changed")
			}
		})
	}
}
