package llm

import (
	"math"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
)

func TestEstimateServerVRAMLegacyQwen35MTP(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	opts := api.DefaultOptions()
	opts.NumCtx, opts.DraftNumPredict = 131072, 2
	initial := 1024
	opts.KVCacheInitialTokens = &initial
	opts.RunnerEnv = map[string]string{"OLLAMA_KV_CACHE_TYPE": "q8_0", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K": "f16", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V": "f16"}
	base := EstimateServerVRAM("", loadTestGGUF(t, qwen35MemoryMetadata()), opts, 1)
	if !base.Valid || base.Recurrent == 0 {
		t.Fatalf("target: %+v", base)
	}
	for _, tc := range []struct {
		arch, tensor string
		heads        uint64
	}{
		{"qwen35", "mtp.fc.weight", 1},
		{"qwen35moe", "mtp.layers.1.attn_q.weight", 2},
	} {
		t.Run(tc.arch, func(t *testing.T) {
			kv := gguftest.KV{}
			for key, value := range qwen35MemoryMetadata() {
				kv[strings.Replace(key, "qwen35.", tc.arch+".", 1)] = value
			}
			kv["general.architecture"] = tc.arch
			// Published files describe only the trunk. The native translator
			// takes the maximum head count and adds the legacy prediction layers.
			counts := make([]uint32, 32)
			counts[3], counts[31] = 2, 4
			kv[tc.arch+".attention.head_count_kv"] = counts
			if tc.arch == "qwen35moe" {
				mask := make([]bool, 32)
				for i := range mask {
					mask[i] = (i+1)%4 != 0
				}
				kv[tc.arch+".attention.recurrent_layers"] = mask
			}
			path, model := writeTestGGUF(t, kv, []*gguftest.Tensor{
				testGGUFTensor("blk.31.attn_q.weight", gguf.TensorTypeF32, []uint64{1}),
				testGGUFTensor(tc.tensor, gguf.TensorTypeF32, []uint64{1}),
			})
			extra := tc.heads * (512 << 20)
			for _, mode := range []string{"auto", draftTypeMTP, "none"} {
				local := opts
				local.SpeculativeType = mode
				got := EstimateServerVRAM("", model, local, 1)
				want, rollback := extra, uint64(3)
				if mode == "none" {
					want, rollback = 0, 1
				}
				if !got.Valid || got.KV != base.KV+want || got.InitialKV != base.InitialKV+want || got.Recurrent != rollback*base.Recurrent {
					t.Fatalf("%s: base=%+v estimate=%+v", mode, base, got)
				}
			}
			config := LlamaServerConfig{DraftModelPath: path}
			plan, err := config.PrepareDraft(model, opts)
			if err != nil {
				t.Fatal(err)
			}
			got := plan.EstimateServerVRAM("", model, opts, 1)
			if !got.Valid || got.KV != base.KV+extra || got.InitialKV != base.InitialKV+extra || got.Recurrent != 3*base.Recurrent {
				t.Fatalf("external MTP must replace the embedded head: %+v", got)
			}
		})
	}
	_, bad := writeTestGGUF(t, qwen35MemoryMetadata(), []*gguftest.Tensor{
		testGGUFTensor("mtp.layers.4294967295.attn_q.weight", gguf.TensorTypeF32, []uint64{1}),
	})
	if got := EstimateServerVRAM("", bad, opts, 1); got.Valid || got.Total() != math.MaxUint64 {
		t.Fatalf("oversized MTP layout: %+v", got)
	}
}

func TestEstimateServerVRAMLegacyQwen3NextKVHeads(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	opts := api.DefaultOptions()
	opts.NumCtx = 4096
	kv := gguftest.KV{
		"general.architecture": "qwen3next", "qwen3next.block_count": uint32(2),
		"qwen3next.full_attention_interval": uint32(1), "qwen3next.embedding_length": uint32(1024),
		"qwen3next.attention.head_count": uint32(8), "qwen3next.attention.head_count_kv": []uint32{1, 4},
	}
	for suffix, heads := range map[string]uint64{"ssm_dt": 8, "ssm_dt.bias": 5} {
		_, model := writeTestGGUF(t, kv, []*gguftest.Tensor{
			testGGUFTensor("blk.0."+suffix, gguf.TensorTypeF32, []uint64{1}),
		})
		got := EstimateServerVRAM("", model, opts, 1)
		if !got.Valid || got.KV != heads*128*4*4096 {
			t.Fatalf("%s: %+v", suffix, got)
		}
	}
}

func TestEstimateServerVRAMQwen35MTPHead(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	t.Setenv("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K", "")
	t.Setenv("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V", "")
	metadata := qwen35MemoryMetadata()
	metadata["qwen35.block_count"] = uint32(33)
	metadata["qwen35.nextn_predict_layers"] = uint32(1)
	opts := api.DefaultOptions()
	opts.NumCtx = 131072
	opts.DraftNumPredict = 2
	opts.SpeculativeType = "draft-mtp"
	opts.RunnerEnv = map[string]string{"OLLAMA_KV_CACHE_TYPE": "q8_0"}
	model := loadTestGGUF(t, metadata)
	mtp := EstimateServerVRAM("", model, opts, 1)
	wantState := uint64(4 * (3*(6144+2*16*128) + 128*6144) * 24)
	if !mtp.Valid || mtp.KV != (2176+512)<<20 || mtp.Recurrent != 3*wantState {
		t.Fatalf("MTP head must add an F16 attention cache and only trunk rollback state: %+v", mtp)
	}
	for _, kind := range []string{"", "auto"} {
		opts.SpeculativeType = kind
		if got := EstimateServerVRAM("", model, opts, 1); got.KV != mtp.KV || got.Recurrent != mtp.Recurrent {
			t.Fatalf("embedded automatic MTP was not accounted: %+v", got)
		}
	}
	for _, kind := range []string{"none", "ngram-simple"} {
		opts.SpeculativeType = kind
		got := EstimateServerVRAM("", model, opts, 1)
		if !got.Valid || got.KV != 2176<<20 || got.Recurrent != wantState {
			t.Fatalf("disabled/non-MTP speculation incorrectly allocates the MTP head cache: %+v", got)
		}
	}
	opts.SpeculativeType = "draft-mtp"
	opts.KVCacheInitialTokens = new(int)
	*opts.KVCacheInitialTokens = 256
	growing := EstimateServerVRAM("", model, opts, 1)
	if !growing.Valid || growing.InitialKV != (512<<20)+(2176<<20)/512 || growing.WorstCaseKV != mtp.KV {
		t.Fatalf("draft context must retain full commitment while target grows: %+v", growing)
	}
	t.Setenv("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K", "q8_0")
	t.Setenv("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V", "q8_0")
	if got := EstimateServerVRAM("", model, opts, 1); !got.Valid || got.KV != (2176+272)<<20 {
		t.Fatalf("native draft cache overrides were ignored: %+v", got)
	}
	opts.RunnerEnv["OLLAMA_KV_CACHE_TYPE"] = "f8_e4m3"
	t.Setenv("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K", "f8_e4m3")
	t.Setenv("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V", "f8_e4m3")
	if got := EstimateServerVRAM("", model, opts, 1); !got.Valid || got.KV != (2048+256)<<20 || got.Recurrent != mtp.Recurrent {
		t.Fatalf("FP8 must scale only the target and draft KV payload: %+v", got)
	}
	t.Setenv("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V", "unknown")
	if EstimateServerVRAM("", model, opts, 1).Valid {
		t.Fatal("unknown draft cache precision must not be admitted")
	}
}

func TestEstimateServerVRAMRejectsInvalidMTPLayout(t *testing.T) {
	clearEstimateCacheEnvironment(t)
	metadata := qwen35MemoryMetadata()
	metadata["qwen35.nextn_predict_layers"] = uint32(32)
	opts := api.DefaultOptions()
	opts.NumCtx = 4096
	if EstimateServerVRAM("", loadTestGGUF(t, metadata), opts, 1).Valid {
		t.Fatal("a Qwen model cannot contain only MTP layers")
	}
}
