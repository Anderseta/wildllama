package llm

import (
	"testing"

	"github.com/ollama/ollama/api"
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
