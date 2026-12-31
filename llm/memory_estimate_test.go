package llm

import (
	"math"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
)

func qwen35MemoryMetadata() gguftest.KV {
	return gguftest.KV{
		"general.architecture": "qwen35", "qwen35.block_count": uint32(32),
		"qwen35.context_length": uint32(262144), "qwen35.embedding_length": uint32(4096),
		"qwen35.attention.head_count": uint32(16), "qwen35.attention.head_count_kv": uint32(4),
		"qwen35.attention.key_length": uint32(256), "qwen35.attention.value_length": uint32(256),
		"qwen35.full_attention_interval": uint32(4), "qwen35.ssm.conv_kernel": uint32(4),
		"qwen35.ssm.inner_size": uint32(6144), "qwen35.ssm.state_size": uint32(128),
		"qwen35.ssm.group_count": uint32(16),
	}
}

func clearEstimateCacheEnvironment(t *testing.T) {
	t.Helper()
	for _, key := range []string{"OLLAMA_KV_CACHE_TYPE", "LLAMA_ARG_CACHE_TYPE_K", "LLAMA_ARG_CACHE_TYPE_V", "OLLAMA_KV_CACHE_INITIAL_TOKENS", "LLAMA_ARG_SWA_FULL", "LLAMA_ARG_KV_UNIFIED", "LLAMA_ARG_BATCH", "LLAMA_ARG_UBATCH"} {
		t.Setenv(key, "")
	}
}

func qwen4MemoryMetadata() gguftest.KV {
	recurrent, ratios := make([]bool, 41), make([]uint32, 41)
	for i := range recurrent {
		recurrent[i] = i < 40 && (i+1)%4 != 0
		if !recurrent[i] {
			ratios[i] = 4
		}
	}
	return gguftest.KV{
		"general.architecture": "qwen4exp", "qwen4exp.block_count": uint32(41),
		"qwen4exp.nextn_predict_layers": uint32(1), "qwen4exp.expert_count": uint32(256),
		"qwen4exp.context_length": uint32(1048576), "qwen4exp.embedding_length": uint32(2048),
		"qwen4exp.attention.head_count": uint32(16), "qwen4exp.attention.head_count_kv": uint32(2),
		"qwen4exp.attention.key_length": uint32(256), "qwen4exp.attention.value_length": uint32(256),
		"qwen4exp.attention.recurrent_layers": recurrent, "qwen4exp.attention.compress_ratios": ratios,
		"qwen4exp.attention.indexer.key_length": uint32(128), "qwen4exp.attention.indexer.top_k": uint32(2048),
		"qwen4exp.ssm.conv_kernel": uint32(4), "qwen4exp.ssm.inner_size": uint32(4096),
		"qwen4exp.ssm.state_size": uint32(128), "qwen4exp.ssm.group_count": uint32(16),
		"qwen4exp.ple.layers": []uint32{1}, "qwen4exp.ple.conv_kernel": uint32(4),
		"qwen4exp.ple.ngram_size": uint32(3), "qwen4exp.hyper_connection.count": uint32(4),
	}
}

func TestEstimateServerVRAMQwen4IndexAndLoop(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	kv := qwen4MemoryMetadata()
	model := loadTestGGUF(t, kv)
	opts := api.DefaultOptions()
	initial := 4096
	opts.NumCtx, opts.KVCacheInitialTokens, opts.DraftNumPredict = 81920, &initial, 0
	opts.RunnerEnv = map[string]string{"OLLAMA_KV_CACHE_TYPE": "f8_e4m3", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K": "f16", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V": "f16"}
	const layer = uint64((2*256*2 + 2*128) * 81920)
	const rs = uint64((3*(4096+2*16*128) + 128*4096) * 4)
	const ple = uint64(3 * 3 * 4 * 2048 * 4)
	base := EstimateServerVRAM("", model, opts, 1)
	if !base.Valid || base.KV != 1000<<20 || base.InitialKV != 50<<20 || base.Recurrent != 30*rs+ple {
		t.Fatalf("Qwen4: %+v", base)
	}
	opts.RunnerEnv["WILDLLAMA_QWEN4_LOOP"] = "t3"
	loop := EstimateServerVRAM("", model, opts, 1)
	if !loop.Valid || loop.Weights != base.Weights || loop.KV != 18*layer || loop.Recurrent != 54*rs+ple {
		t.Fatalf("T3: %+v", loop)
	}
	delete(opts.RunnerEnv, "WILDLLAMA_QWEN4_LOOP")
	opts.DraftNumPredict = 2
	opts.SpeculativeType = "draft-mtp"
	mtp := EstimateServerVRAM("", model, opts, 1)
	if !mtp.Valid || mtp.KV != base.KV+2*layer || mtp.InitialKV != base.InitialKV+2*layer || mtp.Recurrent != 3*base.Recurrent {
		t.Fatalf("MTP: %+v", mtp)
	}
	opts.SpeculativeType = "none"
	delete(kv, "qwen4exp.attention.recurrent_layers")
	delete(kv, "qwen4exp.attention.compress_ratios")
	raw := EstimateServerVRAM("", loadTestGGUF(t, kv), opts, 2)
	if !raw.Valid || raw.KV != 1800<<20 || raw.Recurrent != 2*base.Recurrent {
		t.Fatalf("unpooled: %+v", raw)
	}
	for _, bad := range []any{uint32(1), uint32(3), []uint32{4}, []uint32{0, 4, 8}} {
		kv["qwen4exp.attention.compress_ratios"] = bad
		if EstimateServerVRAM("", loadTestGGUF(t, kv), opts, 1).Valid {
			t.Fatalf("bad pool: %v", bad)
		}
	}
}

func TestEstimateServerVRAMQwen4UnalignedIndex(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	kv := qwen4MemoryMetadata()
	kv["qwen4exp.attention.indexer.key_length"] = uint32(80)
	opts := api.DefaultOptions()
	opts.NumCtx, opts.DraftNumPredict = 4096, 0
	for _, tc := range []struct {
		kind string
		row  uint64
	}{
		{"q8_0", 32*34 + 2*80*2}, // 80 values cannot form whole Q8 blocks
		{"f8_e4m3", 1024 + 2*80},
	} {
		opts.RunnerEnv = map[string]string{"OLLAMA_KV_CACHE_TYPE": tc.kind}
		estimate := EstimateServerVRAM("", loadTestGGUF(t, kv), opts, 1)
		if !estimate.Valid || estimate.KV != tc.row*10*4096 {
			t.Fatalf("%s: %+v", tc.kind, estimate)
		}
	}
}

func TestEstimateServerVRAMQwen4ExternalDraft(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	kv := qwen4MemoryMetadata()
	delete(kv, "qwen4exp.nextn_predict_layers")
	kv["qwen4exp.block_count"] = uint32(40)
	kv["qwen4exp.attention.recurrent_layers"] = kv["qwen4exp.attention.recurrent_layers"].([]bool)[:40]
	kv["qwen4exp.attention.compress_ratios"] = kv["qwen4exp.attention.compress_ratios"].([]uint32)[:40]
	target := loadTestGGUF(t, kv)
	path, mtp := writeTestGGUF(t, qwen4MemoryMetadata(), nil)
	opts := api.DefaultOptions()
	initial := 2048
	opts.NumCtx, opts.NumBatch, opts.KVCacheInitialTokens = 65536, 512, &initial
	opts.SpeculativeType, opts.DraftNumPredict = "auto", 3
	opts.RunnerEnv = map[string]string{"OLLAMA_KV_CACHE_TYPE": "q8_0", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K": "F16", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V": "f16"}
	base := EstimateServerVRAM("", target, opts, 1)
	embedded := EstimateServerVRAM("", mtp, opts, 1)
	cfg := LlamaServerConfig{DraftModelPath: path}
	plan, err := cfg.PrepareDraft(target, opts)
	if err != nil {
		t.Fatal(err)
	}
	got := plan.EstimateServerVRAM("", target, opts, 1)
	if !base.Valid || !got.Valid || got.BatchDependent || got.Weights != base.Weights+mtp.FileSize() ||
		got.KV != base.KV+160<<20 || got.InitialKV != base.InitialKV+160<<20 || got.Recurrent != 4*base.Recurrent ||
		got.KV != embedded.KV || got.InitialKV != embedded.InitialKV || got.Recurrent != embedded.Recurrent {
		t.Fatalf("base %+v, embedded %+v, external %+v", base, embedded, got)
	}
	// A target with a bundled MTP head must not also allocate its cache
	// when another draft was selected. DFlash reads its own layer pattern.
	dfPath, df := writeTestGGUF(t, gguftest.KV{
		"general.architecture": "dflash", "dflash.block_count": uint32(5),
		"dflash.attention.head_count": uint32(16), "dflash.attention.head_count_kv": uint32(2),
		"dflash.attention.key_length": uint32(128), "dflash.attention.value_length": uint32(128),
		"dflash.attention.sliding_window":         uint32(2048),
		"dflash.attention.sliding_window_pattern": []bool{true, true, true, true, true},
	}, nil)
	cfg = LlamaServerConfig{DraftModelPath: dfPath}
	plan, err = cfg.PrepareDraft(mtp, opts)
	if err != nil {
		t.Fatal(err)
	}
	for _, batch := range []int{256, 512} {
		opts.NumBatch = batch
		got := plan.EstimateServerVRAM("", mtp, opts, 1)
		cache := uint64(2048+batch) * 1024 * 5
		if !got.Valid || !got.BatchDependent || got.Weights != mtp.FileSize()+df.FileSize() ||
			got.KV != base.KV+cache || got.InitialKV != base.InitialKV+cache || got.Recurrent != embedded.Recurrent {
			t.Fatalf("DFlash batch %d: %+v", batch, got)
		}
	}
	opts.SpeculativeType = "none"
	cfg.DraftModelPath = "unused-missing.gguf"
	plan, err = cfg.PrepareDraft(target, opts)
	if err != nil || plan.EstimateServerVRAM("", target, opts, 1) != base {
		t.Fatalf("disabled draft changed the estimate: %v", err)
	}
}

func TestEstimateQwen4StandaloneMTPHead(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	opts := api.DefaultOptions()
	opts.SpeculativeType, opts.DraftNumPredict, opts.NumCtx = draftTypeMTP, 2, 8192
	target := loadTestGGUF(t, qwen4MemoryMetadata())
	header := qwen4MemoryMetadata()
	header["qwen4exp.block_count"] = uint32(1)
	header["qwen4exp.attention.recurrent_layers"] = []bool{false}
	header["qwen4exp.attention.compress_ratios"] = []uint32{4}
	path, head := writeTestGGUF(t, header, nil)
	cfg := LlamaServerConfig{DraftModelPath: path}
	plan, err := cfg.PrepareDraft(target, opts)
	if err != nil {
		t.Fatal(err)
	}
	embedded := EstimateServerVRAM("", target, opts, 1)
	got := plan.EstimateServerVRAM("", target, opts, 1)
	if !embedded.Valid || !got.Valid || got.KV != embedded.KV || got.Recurrent != embedded.Recurrent {
		t.Errorf("the same head must cost the same cache: %+v vs %+v", embedded, got)
	}
	if EstimateServerVRAM("", head, opts, 1).Valid {
		t.Fatal("a standalone MTP head has no target trunk")
	}
	opts.SpeculativeType = draftTypeSimple
	if _, err := cfg.PrepareDraft(target, opts); err == nil {
		t.Fatal("a standalone MTP head cannot draft independently")
	}
}

func TestEstimateMoEWithAuxiliaryCache(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	kv := qwen4MemoryMetadata()
	delete(kv, "qwen4exp.nextn_predict_layers")
	kv["qwen4exp.expert_count"] = uint32(256)
	kv["qwen4exp.expert_used_count"] = uint32(8)
	target := loadTestGGUF(t, kv)
	opts := api.DefaultOptions()
	initial := 1024
	opts.NumCtx, opts.NumBatch, opts.KVCacheInitialTokens = 8192, 512, &initial
	opts.DraftNumPredict = 2
	opts.RunnerEnv = map[string]string{"OLLAMA_KV_CACHE_TYPE": "q8_0", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K": "f16", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V": "f16"}
	opts.SpeculativeType = "none"
	base := EstimateServerVRAM("", target, opts, 2)
	if !base.Valid || base.Recurrent == 0 {
		t.Fatalf("invalid target: %+v", base)
	}
	for _, tt := range []struct {
		arch, mode, detected string
		markov               bool
		rollback             uint64
	}{
		{"dflash", "auto", draftTypeDSpark, true, 3},
		{"dflash", draftTypeDSpark, draftTypeDSpark, true, 3},
		{"eagle3", "auto", draftTypeEagle3, false, 3},
		{"llama", "auto", "", false, 1},
		{"llama", "draft-simple", draftTypeSimple, false, 1},
		{"qwen35moe", "draft-simple", draftTypeSimple, false, 1},
	} {
		t.Run(tt.arch+"/"+tt.mode, func(t *testing.T) {
			var tensors []*gguftest.Tensor
			if tt.markov {
				tensors = []*gguftest.Tensor{testGGUFTensor("markov_w1.weight", gguf.TensorTypeF32, []uint64{1})}
			}
			header := gguftest.KV{
				"general.architecture": tt.arch, tt.arch + ".block_count": uint32(2),
				tt.arch + ".embedding_length": uint32(1024), tt.arch + ".attention.head_count": uint32(8),
				tt.arch + ".attention.head_count_kv": uint32(2),
			}
			if tt.arch == "qwen35moe" {
				header["qwen35moe.block_count"] = uint32(3)
				header["qwen35moe.nextn_predict_layers"] = uint32(1)
				header["qwen35moe.full_attention_interval"] = uint32(1)
			}
			path, aux := writeTestGGUF(t, header, tensors)
			cfg := LlamaServerConfig{DraftModelPath: path}
			opts.SpeculativeType = tt.mode
			plan, err := cfg.PrepareDraft(target, opts)
			if err != nil || plan.kind != tt.detected {
				t.Fatalf("kind=%q err=%v", plan.kind, err)
			}
			got := plan.EstimateServerVRAM("", target, opts, 2)
			const cache = 2 * 8192 * 2 * 2 * 128 * 4 // streams, context, layers, heads, width, K+V
			if !got.Valid || got.Weights != base.Weights+aux.FileSize() || got.KV != base.KV+cache ||
				got.InitialKV != base.InitialKV+cache || got.Recurrent != tt.rollback*base.Recurrent {
				t.Fatalf("base=%+v with draft=%+v", base, got)
			}
		})
	}
}

func TestEstimateMoEPlainDraftReplacesEmbeddedMTP(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	target := loadTestGGUF(t, qwen4MemoryMetadata())
	path, _ := writeTestGGUF(t, gguftest.KV{
		"general.architecture": "llama", "llama.block_count": uint32(2),
		"llama.embedding_length": uint32(512), "llama.attention.head_count": uint32(8),
	}, nil)
	opts := api.DefaultOptions()
	opts.NumCtx, opts.DraftNumPredict = 4096, 3
	estimate := func(mode string) ServerVRAMEstimate {
		t.Helper()
		cfg := LlamaServerConfig{DraftModelPath: path}
		opts.SpeculativeType = mode
		plan, err := cfg.PrepareDraft(target, opts)
		if err != nil {
			t.Fatal(err)
		}
		return plan.EstimateServerVRAM("", target, opts, 1)
	}
	want := estimate(draftTypeSimple)
	for _, mode := range []string{"", "auto"} {
		if got := estimate(mode); !got.Valid || got != want {
			t.Errorf("plain external draft %q retained embedded MTP rollback: got %+v, want %+v", mode, got, want)
		}
	}
}

func TestEstimateMoEPerLayerWidths(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	kv := gguftest.KV{
		"general.architecture": "qwen3moe", "qwen3moe.block_count": uint32(4),
		"qwen3moe.embedding_length": uint32(1024), "qwen3moe.attention.head_count": uint32(8),
		"qwen3moe.attention.head_count_kv": []uint32{1, 0, 2, 1},
		"qwen3moe.attention.key_length":    []uint32{128, 0, 64, 128},
		"qwen3moe.attention.value_length":  []uint32{128, 0, 128, 64},
	}
	opts := api.DefaultOptions()
	opts.NumCtx = 4096
	got := EstimateServerVRAM("", loadTestGGUF(t, kv), opts, 1)
	if !got.Valid || got.KV != (256+2*192+192)*2*4096 {
		t.Fatalf("varying heads and dimensions: %+v", got)
	}
	kv["qwen3moe.attention.value_length"] = []int32{128, 0, 128, -1}
	if EstimateServerVRAM("", loadTestGGUF(t, kv), opts, 1).Valid {
		t.Fatal("invalid final layer hidden by cached row")
	}
}

func TestCacheRowLayoutMixedPrecisionAndOverflow(t *testing.T) {
	for _, tc := range []struct {
		k, v             string
		key, value, want uint64
	}{
		{"q8_0", "q4_0", 33, 64, 2*34 + 2*18},
		{"f16", "f16", 128, 64, 384},
		{"q8_0", "f16", math.MaxUint64 - 1, 1, math.MaxUint64},
		{"f32", "f16", math.MaxUint64 / 2, 8, math.MaxUint64},
		{"f16", "unknown", 32, 32, math.MaxUint64},
	} {
		if got := newCacheRowLayout(tc.k, tc.v, 0, 0).bytes(1, tc.key, tc.value); got != tc.want {
			t.Errorf("%+v: got %d", tc, got)
		}
	}
}

func BenchmarkEstimateMoE(b *testing.B) {
	opts := api.DefaultOptions()
	opts.NumCtx = 65536
	opts.RunnerEnv = map[string]string{"OLLAMA_KV_CACHE_TYPE": "q8_0"}
	for _, name := range []string{"Qwen4", "Uniform", "LayerArrays"} {
		b.Run(name, func(b *testing.B) {
			kv := qwen4MemoryMetadata()
			if name == "Uniform" {
				kv = gguftest.KV{"general.architecture": "qwen3moe", "qwen3moe.block_count": uint32(128), "qwen3moe.embedding_length": uint32(4096), "qwen3moe.attention.head_count": uint32(32), "qwen3moe.attention.head_count_kv": uint32(4)}
			}
			if name == "LayerArrays" {
				heads := make([]uint32, 128)
				for i := range heads {
					heads[i] = uint32(2 + i%2)
				}
				kv = gguftest.KV{"general.architecture": "llama", "llama.block_count": uint32(len(heads)), "llama.embedding_length": uint32(2048), "llama.attention.head_count": uint32(16), "llama.attention.head_count_kv": heads}
			}
			model := loadTestGGUF(b, kv)
			b.ReportAllocs()
			for b.Loop() {
				if !EstimateServerVRAM("", model, opts, 1).Valid {
					b.Fatal("invalid estimate")
				}
			}
		})
	}
}

func TestEstimateServerVRAMSparkHybrid(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	pattern := make([]bool, 36)
	for i := range pattern {
		pattern[i] = (i+1)%4 != 0
	}
	metadata := gguftest.KV{
		"general.architecture": "spark2_5", "spark2_5.block_count": uint32(36),
		"spark2_5.context_length": uint32(1048576), "spark2_5.embedding_length": uint32(2560),
		"spark2_5.attention.head_count": uint32(16), "spark2_5.attention.head_count_kv": uint32(4),
		"spark2_5.attention.key_length": uint32(256), "spark2_5.attention.value_length": uint32(256),
		"spark2_5.attention.sliding_window": uint32(512), "spark2_5.attention.sliding_window_pattern": pattern,
	}
	opts := api.DefaultOptions()
	opts.NumCtx, opts.NumBatch = 256000, 512
	initial := 8192
	opts.KVCacheInitialTokens = &initial
	opts.RunnerEnv = map[string]string{"OLLAMA_KV_CACHE_TYPE": "q8_0"}
	f := loadTestGGUF(t, metadata)
	value := EstimateServerVRAM("", f, opts, 1)
	if !value.Valid || value.KV != 5073666048 || value.InitialKV != (9*8192+27*1024)*2176 {
		t.Fatalf("hybrid KV not sized by layer type: %+v", value)
	}
	if value := EstimateServerVRAM("", f, opts, 2); !value.Valid || value.KV != (9*512000+27*2048)*2176 {
		t.Fatalf("split streams: %+v", value)
	}
	opts.RunnerEnv["LLAMA_ARG_KV_UNIFIED"] = "1"
	if value := EstimateServerVRAM("", f, opts, 2); !value.Valid || value.KV != (9*512000+27*1536)*2176 {
		t.Fatalf("unified streams: %+v", value)
	}
	opts.RunnerEnv["LLAMA_ARG_SWA_FULL"] = "1"
	if value := EstimateServerVRAM("", f, opts, 1); !value.Valid || value.KV != 36*256000*2176 {
		t.Fatalf("explicit full SWA: %+v", value)
	}
	delete(opts.RunnerEnv, "LLAMA_ARG_SWA_FULL")
	opts.NumBatch, opts.NumUbatch = 2048, 128
	if value := EstimateServerVRAM("", f, opts, 1); !value.Valid || value.KV != (9*256000+27*768)*2176 {
		t.Fatalf("physical batch and padding: %+v", value)
	}
	metadata["spark2_5.attention.sliding_window_pattern"] = []bool{true}
	if value := EstimateServerVRAM("", loadTestGGUF(t, metadata), opts, 1); value.Valid {
		t.Fatal("accepted incomplete hybrid layer metadata")
	}
}

func TestEstimateServerVRAMQwen35Hybrid(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	f := loadTestGGUF(t, qwen35MemoryMetadata())
	opts := api.DefaultOptions()
	opts.NumCtx = 131072
	for _, item := range []struct {
		kind string
		kv   uint64
	}{{"q8_0", 2176 << 20}, {"f8_e4m3", 2 << 30}, {"f16", 4 << 30}, {"bf16", 4 << 30}} {
		t.Run(item.kind, func(t *testing.T) {
			opts.RunnerEnv = map[string]string{"OLLAMA_KV_CACHE_TYPE": item.kind}
			e := EstimateServerVRAM("", f, opts, 1)
			if !e.Valid || e.KV != item.kv || e.WorstCaseKV != item.kv || e.InitialKV != item.kv {
				t.Fatalf("KV estimate = %+v, want %d", e, item.kv)
			}
			// Matches llama_hparams::n_embd_r/s, F32 states, 24 GDN layers.
			wantRS := uint64(4 * (3*(6144+2*16*128) + 128*6144) * 24)
			if e.Recurrent != wantRS || e.Auxiliary < 256<<20 || e.Total() < e.Weights+e.KV+e.Recurrent+e.Auxiliary {
				t.Fatalf("recurrent/auxiliary buffers omitted: %+v", e)
			}
			two := EstimateServerVRAM("", f, opts, 2)
			if two.KV != 2*e.KV || two.Recurrent != 2*e.Recurrent || two.Weights != e.Weights {
				t.Fatalf("parallel cache sizing wrong: one=%+v two=%+v", e, two)
			}
		})
	}
	flags := make([]bool, 32)
	for i := range flags {
		flags[i] = (i+1)%4 != 0
	}
	metadata := qwen35MemoryMetadata()
	metadata["qwen35.attention.recurrent_layers"] = flags
	metadata["qwen35.full_attention_interval"] = uint32(1) // explicit flags win
	flagged := EstimateServerVRAM("", loadTestGGUF(t, metadata), opts, 1)
	if !flagged.Valid || flagged.KV != 4<<30 {
		t.Fatal("per-layer recurrence flags did not override the default interval")
	}
}

func TestEstimateServerVRAMTransformerAndHeadDimensions(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	base := gguftest.KV{
		"general.architecture": "llama", "llama.block_count": uint32(2),
		"llama.context_length": uint32(8192), "llama.embedding_length": uint32(512),
		"llama.attention.head_count": []uint32{8, 4}, "llama.attention.head_count_kv": []uint32{2, 1},
	}
	opts := api.DefaultOptions()
	opts.NumCtx = 4096
	e := EstimateServerVRAM("", loadTestGGUF(t, base), opts, 1)
	if !e.Valid || e.KV != 4<<20 || e.Recurrent != 0 {
		t.Fatalf("per-layer heads were collapsed to a min/max approximation: %+v", e)
	}
	base["llama.block_count"] = uint32(1)
	base["llama.attention.head_count"] = uint32(8)
	base["llama.attention.head_count_kv"] = uint32(2)
	base["llama.attention.key_length"] = uint32(128)
	base["llama.attention.value_length"] = uint32(64)
	opts.RunnerEnv = map[string]string{"LLAMA_ARG_CACHE_TYPE_K": "q8_0", "LLAMA_ARG_CACHE_TYPE_V": "q4_0", "WILDLLAMA_FP8_KV": "0"}
	e = EstimateServerVRAM("", loadTestGGUF(t, base), opts, 1)
	if !e.Valid || e.KV != (272+72)*4096 {
		t.Fatalf("explicit K/V dimensions, formats or block metadata ignored: %+v", e)
	}
	opts.RunnerEnv["WILDLLAMA_FP8_KV"] = "1"
	if e := EstimateServerVRAM("", loadTestGGUF(t, base), opts, 1); !e.Valid || e.KV != (272+72)*4096 {
		t.Fatalf("FP8 admission underestimated selected layout: %+v", e)
	}
	delete(base, "llama.attention.head_count_kv") // native default is MHA, not one KV head
	opts.RunnerEnv = nil
	e = EstimateServerVRAM("", loadTestGGUF(t, base), opts, 1)
	if !e.Valid || e.KV != (8*128*2+8*64*2)*4096 {
		t.Fatalf("missing GQA did not use attention head count: %+v", e)
	}
}

func TestEstimateServerVRAMAbsorbedMLA(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	opts := api.DefaultOptions()
	initial := 1024
	opts.NumCtx, opts.KVCacheInitialTokens = 8192, &initial
	opts.RunnerEnv = map[string]string{"LLAMA_ARG_CACHE_TYPE_K": "q8_0", "LLAMA_ARG_CACHE_TYPE_V": "f16"}
	for _, arch := range []string{"deepseek2", "glm4moelite"} {
		t.Run(arch, func(t *testing.T) {
			meta := gguftest.KV{
				"general.architecture": arch, arch + ".block_count": uint32(4),
				arch + ".attention.head_count": uint32(20), arch + ".attention.kv_lora_rank": uint32(512),
				arch + ".rope.dimension_count":    uint32(64),
				arch + ".attention.head_count_kv": uint32(1),
				arch + ".attention.key_length":    uint32(576), arch + ".attention.value_length": uint32(512),
				arch + ".attention.key_length_mla": uint32(256), arch + ".attention.value_length_mla": uint32(256),
			}
			if arch == "glm4moelite" {
				meta[arch+".attention.head_count_kv"] = uint32(20)
				meta[arch+".attention.key_length"], meta[arch+".attention.value_length"] = uint32(256), uint32(256)
				meta[arch+".attention.key_length_mla"], meta[arch+".attention.value_length_mla"] = uint32(576), uint32(512)
			}
			got := EstimateServerVRAM("", loadTestGGUF(t, meta), opts, 2)
			const row = (512 + 64) / 32 * 34
			if !got.Valid || got.KV != 2*4*8192*row || got.InitialKV != 2*4*1024*row {
				t.Fatalf("expected one absorbed K row per layer: %+v", got)
			}
			meta[arch+".nextn_predict_layers"] = uint32(1)
			mtp := opts
			mtp.SpeculativeType, mtp.DraftNumPredict = draftTypeMTP, 2
			mtp.RunnerEnv = map[string]string{"OLLAMA_KV_CACHE_TYPE": "q8_0", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K": "f16"}
			got = EstimateServerVRAM("", loadTestGGUF(t, meta), mtp, 2)
			const draft = 2 * 8192 * 576 * 2
			if !got.Valid || got.KV != 2*3*8192*row+draft || got.InitialKV != 2*3*1024*row+draft {
				t.Fatalf("expected a separately committed F16 MTP cache: %+v", got)
			}
			delete(meta, arch+".nextn_predict_layers")
			if arch == "deepseek2" {
				delete(meta, arch+".attention.key_length_mla")
				delete(meta, arch+".attention.value_length_mla")
				if got := EstimateServerVRAM("", loadTestGGUF(t, meta), opts, 2); !got.Valid || got.KV != 2*4*8192*(row+512*2) {
					t.Fatalf("non-MLA layout lost its V cache: %+v", got)
				}
			} else {
				meta[arch+".attention.kv_lora_rank"] = uint32(math.MaxUint32)
				if got := EstimateServerVRAM("", loadTestGGUF(t, meta), opts, 2); got.Valid {
					t.Fatalf("accepted overflowing translated width: %+v", got)
				}
			}
		})
	}
}

func TestEstimateServerVRAMCachePrecedenceAndContext(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	f := loadTestGGUF(t, qwen35MemoryMetadata())
	opts := api.DefaultOptions()
	opts.NumCtx = 131072
	t.Setenv("OLLAMA_KV_CACHE_TYPE", "q8_0")
	t.Setenv("LLAMA_ARG_CACHE_TYPE_K", "q4_0")
	t.Setenv("LLAMA_ARG_CACHE_TYPE_V", "q4_0")
	if e := EstimateServerVRAM("", f, opts, 1); e.KV != 2176<<20 {
		t.Fatal("common CLI cache type lost to separate inherited native environment")
	}
	opts.RunnerEnv = map[string]string{"OLLAMA_KV_CACHE_TYPE": "", "LLAMA_ARG_CACHE_TYPE_K": "f16", "LLAMA_ARG_CACHE_TYPE_V": ""}
	if e := EstimateServerVRAM("", f, opts, 1); e.KV != 4<<30 {
		t.Fatalf("cleared runner overrides did not remove inheritance: %+v", e)
	}
	opts.RunnerEnv = map[string]string{"OLLAMA_KV_CACHE_TYPE": "q8_0"}
	opts.NumCtx = 524288
	if e := EstimateServerVRAM("", f, opts, 1); e.KV != 4352<<20 {
		t.Fatal("estimate did not match the training-context clamp")
	}
	opts.NumCtx = 0
	if e := EstimateServerVRAM("", f, opts, 1); e.KV != 4352<<20 {
		t.Fatal("native -c 0 training-context default was not estimated")
	}
}

func TestEstimateServerVRAMInklingCacheOverrides(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	f := loadTestGGUF(t, gguftest.KV{
		"general.architecture": inkling2Architecture, "inkling2_loop.block_count": uint32(1),
		"inkling2_loop.embedding_length": uint32(256), "inkling2_loop.attention.head_count": uint32(4),
		"inkling2_loop.attention.head_count_kv": uint32(1),
	})
	opts := api.DefaultOptions()
	opts.NumCtx = 4096
	opts.RunnerEnv = map[string]string{
		"OLLAMA_KV_CACHE_TYPE": "q4_0", "LLAMA_ARG_CACHE_TYPE_K": "f16", "WILDLLAMA_FP8_KV": "0",
	}
	// The alternate runner gives each explicit bank precedence over the
	// common format. At 64 values per head that is 128 + 36 bytes per row.
	if e := EstimateServerVRAM("", f, opts, 1); !e.Valid || e.KV != (128+36)*4096 {
		t.Fatalf("estimate ignored Inkling K override: %+v", e)
	}
	opts.RunnerEnv["LLAMA_ARG_CACHE_TYPE_V"] = "bf16"
	if e := EstimateServerVRAM("", f, opts, 1); !e.Valid || e.KV != (128+128)*4096 {
		t.Fatalf("estimate ignored Inkling V override: %+v", e)
	}
}

func TestEstimateServerVRAMRejectsMalformedOptionalDimensions(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	opts := api.DefaultOptions()
	opts.NumCtx = 4096
	for _, key := range []string{"full_attention_interval", "nextn_predict_layers", "ssm.conv_kernel", "ssm.group_count"} {
		t.Run(key, func(t *testing.T) {
			metadata := qwen35MemoryMetadata()
			delete(metadata, "qwen35."+key)
			if e := EstimateServerVRAM("", loadTestGGUF(t, metadata), opts, 1); !e.Valid {
				t.Fatalf("absent optional dimension: %+v", e)
			}
			for _, bad := range []any{int32(-1), "bad"} {
				metadata["qwen35."+key] = bad
				if e := EstimateServerVRAM("", loadTestGGUF(t, metadata), opts, 1); e.Valid || e.Total() != math.MaxUint64 {
					t.Errorf("accepted %v as an absent dimension: %+v", bad, e)
				}
			}
		})
	}
}

func TestEstimateServerVRAMNativeContextLimit(t *testing.T) {
	if !validNativeContext(0, 1) || !validNativeContext(1<<20, 32) {
		t.Fatal("valid automatic or parallel context rejected")
	}
	f := loadTestGGUF(t, qwen35MemoryMetadata())
	opts := api.DefaultOptions()
	for _, dimensions := range [][2]int{{-1, 1}, {131072, 0}, {131072, 32768}, {131071, 32768}, {8192, math.MaxInt}} {
		opts.NumCtx = dimensions[0]
		parallel := dimensions[1]
		if validNativeContext(opts.NumCtx, parallel) || EstimateServerVRAM("", f, opts, parallel).Valid {
			t.Fatalf("unrepresentable native context allowed: %v", dimensions)
		}
	}
}

func TestEstimateServerVRAMInvalidAndOverflow(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	opts := api.DefaultOptions()
	opts.NumCtx = 131072
	for _, change := range []func(gguftest.KV){
		func(k gguftest.KV) { k["qwen35.block_count"] = uint64(math.MaxUint64) },
		func(k gguftest.KV) { k["qwen35.full_attention_interval"] = uint32(0) },
		func(k gguftest.KV) { k["qwen35.attention.head_count"] = int32(-1) },
		func(k gguftest.KV) { k["qwen35.attention.head_count_kv"] = []uint32{4} },
		func(k gguftest.KV) { k["qwen35.attention.key_length"] = uint64(math.MaxUint64) },
		func(k gguftest.KV) { k["qwen35.ssm.inner_size"] = uint64(math.MaxUint64) },
		func(k gguftest.KV) { k["qwen35.attention.recurrent_layers"] = []bool{true} },
	} {
		metadata := qwen35MemoryMetadata()
		change(metadata)
		e := EstimateServerVRAM("", loadTestGGUF(t, metadata), opts, 1)
		if e.Valid || e.Total() != math.MaxUint64 {
			t.Fatalf("invalid/overflowed estimate could be admitted as a fit: %+v", e)
		}
	}
	f := loadTestGGUF(t, qwen35MemoryMetadata())
	for _, dimensions := range [][2]int{{-1, 1}, {131072, 0}, {math.MaxInt, math.MaxInt}} {
		opts.NumCtx = dimensions[0]
		if e := EstimateServerVRAM("", f, opts, dimensions[1]); e.Valid || e.Total() != math.MaxUint64 {
			t.Fatalf("invalid context/parallel %v wrapped into a fit: %+v", dimensions, e)
		}
	}
	opts.NumCtx = 4096
	opts.RunnerEnv = map[string]string{"OLLAMA_KV_CACHE_TYPE": "unknown"}
	if EstimateServerVRAM("", f, opts, 1).Total() != math.MaxUint64 {
		t.Fatal("unknown cache type was treated as a smaller supported precision")
	}
	if vramAdd(math.MaxUint64-5, 10) != math.MaxUint64 || vramMul(math.MaxUint64, 2) != math.MaxUint64 {
		t.Fatal("budget arithmetic did not saturate")
	}
}

func TestEstimateServerVRAMNemoChonk(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	heads := make([]uint32, 40)
	for _, layer := range []int{3, 7, 12, 17, 22, 26, 31, 36} {
		heads[layer] = 1
	}
	kv := gguftest.KV{
		"general.architecture": "nemochonk", "nemochonk.block_count": uint32(40),
		"nemochonk.context_length": uint32(1048576), "nemochonk.embedding_length": uint32(3072),
		"nemochonk.attention.head_count": uint32(16), "nemochonk.attention.head_count_kv": heads,
		"nemochonk.attention.key_length": uint32(256), "nemochonk.attention.value_length": uint32(256),
		"nemochonk.attention.indexer.key_length": uint32(128), "nemochonk.ssm.conv_kernel": uint32(4),
		"nemochonk.ssm.inner_size": uint32(1536), "nemochonk.ssm.state_size": uint32(128),
		"nemochonk.ssm.group_count": uint32(24),
	}
	opts := api.DefaultOptions()
	initial := 1024
	opts.NumCtx, opts.KVCacheInitialTokens = 81920, &initial
	opts.RunnerEnv = map[string]string{"OLLAMA_KV_CACHE_TYPE": "f8_e4m3"}
	e := EstimateServerVRAM("", loadTestGGUF(t, kv), opts, 1)
	if !e.Valid || e.KV != 400<<20 || e.InitialKV != e.KV || e.Recurrent != 56819712 {
		t.Fatalf("NemoChonk cache: %+v", e)
	}
	target := loadTestGGUF(t, kv)
	// A paired assistant uses only its prediction head, even when the
	// sidecar also describes all 40 target layers in its header.
	opts.DraftNumPredict, opts.SpeculativeType = 1, "auto"
	kv["nemochonk.nextn_predict_layers"] = uint32(1)
	for _, n := range []int{1, 41} {
		kv["nemochonk.block_count"] = uint32(n)
		kv["nemochonk.attention.head_count_kv"] = append(heads[:n-1:n-1], 1)
		path, aux := writeTestGGUF(t, kv, nil)
		config := LlamaServerConfig{DraftModelPath: path}
		plan, err := config.PrepareDraft(target, opts)
		if err != nil || plan.kind != draftTypeMTP {
			t.Fatalf("NemoChonk head: %+v %v", plan, err)
		}
		for format, extraMiB := range map[string]uint64{"f16": 100, "f8_e4m3": 50} {
			opts.RunnerEnv["LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K"] = format
			opts.RunnerEnv["LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V"] = format
			got := plan.EstimateServerVRAM("", target, opts, 1)
			if !got.Valid || got.Weights != e.Weights+aux.FileSize() || got.KV != e.KV+extraMiB<<20 ||
				got.InitialKV != got.KV || got.Recurrent != 2*e.Recurrent {
				t.Fatalf("NemoChonk paired %d-layer header, %s: %+v", n, format, got)
			}
			embedded := EstimateServerVRAM("", aux, opts, 1)
			if n == 1 && embedded.Valid {
				t.Fatal("NemoChonk head cannot be loaded alone as a complete model")
			}
			if n == 41 && (!embedded.Valid || embedded.KV != got.KV || embedded.Recurrent != got.Recurrent) {
				t.Errorf("NemoChonk embedded %s: %+v, external: %+v", format, embedded, got)
			}
		}
	}
	delete(kv, "nemochonk.attention.indexer.key_length")
	if EstimateServerVRAM("", loadTestGGUF(t, kv), opts, 1).Valid {
		t.Fatal("accepted missing sparse index width")
	}
}
