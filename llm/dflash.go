package llm

import (
	"fmt"
	"math"

	"github.com/ollama/ollama/fs/gguf"
)

// Selector tables index the target vocabulary directly. Check only GGUF
// descriptors, including tensors from later shards, before fitting a runner.
func dflashMatrix(shape []uint64, rows, cols uint64) bool {
	if len(shape) < 2 || shape[0] != rows || shape[1] != cols {
		return false
	}
	for _, dim := range shape[2:] {
		if dim != 1 { // GGUF writers may retain trailing unit dimensions.
			return false
		}
	}
	return true
}

func dflashSelectorVocab(draft *gguf.Metadata, features uint64) (uint64, error) {
	shape := func(name string) []uint64 {
		for _, tensor := range draft.TensorInfos(name) {
			if tensor.Name == name {
				return tensor.Shape
			}
		}
		return nil
	}
	width, rank := draft.EmbeddingLength(), draft.Uint("selector_rank")
	if width == 0 || rank == 0 || features == 0 || features > math.MaxUint64/width ||
		!dflashMatrix(shape("selector_hidden.weight"), width, rank) ||
		!dflashMatrix(shape("fc.weight"), features*width, width) {
		return 0, fmt.Errorf("incompatible DFlash feature projection")
	}
	pre := shape("selector_predecessor.weight")
	if len(pre) < 2 || !dflashMatrix(pre, rank, pre[1]) || draft.Uint("selector_top_k") > pre[1] ||
		!dflashMatrix(shape("selector_successor.weight"), rank, pre[1]) {
		return 0, fmt.Errorf("incompatible DFlash selector vocabulary")
	}
	return pre[1], nil
}

// Mirror the native ID-only DFlash selector checks before fitting the target
// (llama/compat/187). Ordinary drafts with their own tokenizer and the Muse
// companion have different contracts. No vocabulary strings are needed here.
func validateDFlashBlockDraft(target, draft *gguf.Metadata, looped bool) error {
	if draft.Uint("selector_top_k") == 0 {
		return nil
	}
	switch draft.String("tokenizer.ggml.model") {
	case "":
		if draft.Has("tokenizer.ggml.tokens") {
			return fmt.Errorf("DFlash token list requires a tokenizer model")
		}
	case "none", "no_vocab":
	default:
		return nil
	}
	vocab := draft.Uint("vocab_size")
	mask, ok := draft.UintOK("tokenizer.ggml.mask_token_id")
	if !ok || vocab == 0 || vocab > math.MaxInt32 || mask >= vocab || draft.Uint("selector_top_k") > vocab {
		return fmt.Errorf("invalid DFlash vocabulary size or mask token ID")
	}
	if n, ok := target.KeyValue("tokenizer.ggml.tokens").ArrayLen(); ok && vocab != uint64(n) {
		return fmt.Errorf("DFlash vocabulary size %d does not match target %d", vocab, n)
	}
	if id, ok := target.UintOK("tokenizer.ggml.mask_token_id"); ok && id != math.MaxUint32 && id != mask {
		return fmt.Errorf("DFlash mask token ID %d does not match target %d", mask, id)
	}
	if width := target.EmbeddingLength(); width > 0 && draft.EmbeddingLength() != width {
		return fmt.Errorf("DFlash embedding width does not match target %d", width)
	}
	taps := draft.KeyValue("target_layers")
	n, ok := taps.ArrayLen()
	if !ok || n == 0 {
		return fmt.Errorf("DFlash requires a nonempty target layer array")
	}
	if draft.NumTensors() != 0 {
		// The primary engine concatenates one vector per feature tap.
		// Its draft block count can be different (llama/compat/187).
		rows, err := dflashSelectorVocab(draft, uint64(n))
		if err != nil {
			return err
		}
		if rows != vocab {
			return fmt.Errorf("DFlash selector rows %d do not match vocabulary size %d", rows, vocab)
		}
	}
	layers, mtp, _, known := estimateMemoryLayers(target)
	// Prediction heads are not target blocks. Qwen4 also exposes the final
	// head mix at the exit index, after two additional passes in Looped T3.
	trunk := layers - mtp
	qwen4 := target.Architecture() == "qwen4exp"
	if qwen4 && looped && trunk == 40 {
		trunk += 32
	}
	for i := range n {
		id, ok := taps.LayerUint(uint64(i), uint64(n))
		if !ok || id > math.MaxInt32 || (known && (id > trunk || id == trunk && !qwen4)) {
			return fmt.Errorf("DFlash feature at index %d requests a layer outside the target", i)
		}
	}
	return nil
}
