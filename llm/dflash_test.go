package llm

import (
	"fmt"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
)

func TestDFlashIDOnlySidecar(t *testing.T) {
	targetMeta := qwen4MemoryMetadata()
	targetMeta["tokenizer.ggml.tokens"] = make([]string, 2048)
	targetMeta["tokenizer.ggml.mask_token_id"] = uint32(2047)
	path, _ := writeTestGGUF(t, targetMeta, nil)
	target, err := LoadModel(path, 1024)
	if err != nil {
		t.Fatal(err)
	}
	for _, tc := range []struct {
		name, key     string
		value         any
		looped, valid bool
	}{
		{"Qwen4 exit", "dflash.target_layers", []int32{2, 40}, false, true},
		{"last loop", "dflash.target_layers", []uint32{2, 72}, true, true},
		{"past loop", "dflash.target_layers", []uint32{2, 73}, true, false},
		{"prediction layer", "dflash.target_layers", []int32{2, 41}, false, false},
		{"negative tap", "dflash.target_layers", []int32{-1, 2}, false, false},
		{"missing taps", "dflash.target_layers", nil, false, false},
		{"scalar tap", "dflash.target_layers", uint32(3), false, false},
		{"empty taps", "dflash.target_layers", []int32{}, false, false},
		{"too many candidates", "dflash.selector_top_k", uint32(2049), false, false},
		{"wrong width", "dflash.embedding_length", uint32(1024), false, false},
		{"wrong vocabulary", "dflash.vocab_size", uint32(2049), false, false},
		{"out of range mask", "tokenizer.ggml.mask_token_id", uint32(2048), false, false},
		{"wrong target mask", "tokenizer.ggml.mask_token_id", uint32(5), false, false},
		{"no mask", "tokenizer.ggml.mask_token_id", nil, false, false},
		{"ambiguous tokenizer", "tokenizer.ggml.tokens", []string{"token"}, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			meta := gguftest.KV{
				"general.architecture": "dflash", "dflash.selector_top_k": uint32(16),
				"dflash.embedding_length": uint32(2048), "dflash.vocab_size": uint32(2048),
				"tokenizer.ggml.mask_token_id": uint32(2047), "dflash.target_layers": []int32{2, 12},
			}
			if tc.value == nil {
				delete(meta, tc.key)
			} else {
				meta[tc.key] = tc.value
			}
			path, _ := writeTestGGUF(t, meta, nil)
			opts := api.DefaultOptions()
			opts.DraftNumPredict = 2
			if tc.looped {
				opts.RunnerEnv = map[string]string{"WILDLLAMA_QWEN4_LOOP": "t3"}
			}
			for _, mode := range []string{draftTypeDFlash, "auto"} {
				opts.SpeculativeType = mode
				cfg := LlamaServerConfig{DraftModelPath: path}
				if _, err := cfg.PrepareDraft(target, opts); (err == nil) != tc.valid {
					t.Errorf("mode %s: %v, want valid=%t", mode, err, tc.valid)
				}
			}
		})
	}
}

func BenchmarkDFlashSelectorVocab(b *testing.B) {
	tensors := []*gguftest.Tensor{
		testGGUFTensor("fc.weight", gguf.TensorTypeF32, []uint64{16, 8}),
		testGGUFTensor("selector_hidden.weight", gguf.TensorTypeF32, []uint64{8, 4}),
		testGGUFTensor("selector_predecessor.weight", gguf.TensorTypeF32, []uint64{4, 32}),
		testGGUFTensor("selector_successor.weight", gguf.TensorTypeF32, []uint64{4, 32, 1}),
	}
	for i := range 128 {
		tensors = append(tensors, testGGUFTensor(fmt.Sprintf("blk.%d.attn_norm.weight", i), gguf.TensorTypeF32, []uint64{8}))
	}
	path, _ := writeTestGGUF(b, gguftest.KV{
		"general.architecture": "dflash", "dflash.embedding_length": uint32(8),
		"dflash.selector_top_k": uint32(8), "dflash.selector_rank": uint32(4),
	}, tensors)
	draft, err := gguf.ReadFileMetadata(path, 1)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if vocab, err := dflashSelectorVocab(draft, 2); err != nil || vocab != 32 {
			b.Fatal(vocab, err)
		}
	}
}

func TestDFlashSelectorTables(t *testing.T) {
	// The number of feature taps can differ from the number of draft blocks.
	// Both selector tables must have a row for every target token.
	target := loadTestGGUF(t, gguftest.KV{
		"general.architecture": "qwen4exp", "qwen4exp.block_count": uint32(40),
		"qwen4exp.embedding_length": uint32(8), "tokenizer.ggml.tokens": make([]string, 32),
	})
	meta := gguftest.KV{
		"general.architecture": "dflash", "dflash.embedding_length": uint32(8),
		"dflash.block_count": uint32(1), "dflash.target_layers": []int32{2, 40},
		"dflash.selector_top_k": uint32(8), "dflash.selector_rank": uint32(4),
		"dflash.vocab_size": uint32(32), "tokenizer.ggml.mask_token_id": uint32(31),
	}
	for _, tc := range []struct {
		name                 string
		fc, rank, prev, next uint64
		valid                bool
	}{
		{"two taps", 16, 4, 32, 32, true},
		{"one tap projection", 8, 4, 32, 32, false},
		{"wrong selector width", 16, 8, 32, 32, false},
		{"smaller predecessor", 16, 4, 31, 32, false},
		{"smaller successor", 16, 4, 32, 31, false},
		{"missing successor", 16, 4, 32, 0, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			tensors := []*gguftest.Tensor{
				testGGUFTensor("fc.weight", gguf.TensorTypeF32, []uint64{tc.fc, 8}),
				testGGUFTensor("selector_hidden.weight", gguf.TensorTypeF32, []uint64{8, tc.rank}),
				testGGUFTensor("selector_predecessor.weight", gguf.TensorTypeF32, []uint64{4, tc.prev}),
			}
			if tc.next != 0 {
				tensors = append(tensors, testGGUFTensor("selector_successor.weight", gguf.TensorTypeF32, []uint64{4, tc.next, 1}))
			}
			// A prefix match must neither fill in nor override a selector.
			tensors = append(tensors, testGGUFTensor("selector_successor.weight.scale", gguf.TensorTypeF32, []uint64{4, 32}))
			path, _ := writeTestGGUF(t, meta, tensors)
			cfg := LlamaServerConfig{DraftModelPath: path}
			opts := api.DefaultOptions()
			opts.SpeculativeType, opts.DraftNumPredict = draftTypeDFlash, 3
			if _, err := cfg.PrepareDraft(target, opts); (err == nil) != tc.valid {
				t.Errorf("PrepareDraft: %v, want valid=%v", err, tc.valid)
			}
		})
	}
}
