package llm

import (
	"fmt"
	"math"

	"github.com/ollama/ollama/fs/gguf"
)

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
	if !ok || vocab == 0 || vocab > math.MaxInt32 || mask >= vocab {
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
	layers, mtp, _, known := estimateMemoryLayers(target)
	if !known {
		return nil // Leave unknown native layouts to the runtime.
	}
	// Prediction heads are not target blocks. Qwen4 also exposes the final
	// head mix at the exit index, after two additional passes in Looped T3.
	trunk := layers - mtp
	qwen4 := target.Architecture() == "qwen4exp"
	if qwen4 && looped && trunk == 40 {
		trunk += 32
	}
	taps := draft.KeyValue("target_layers")
	n, _ := taps.ArrayLen()
	for i := range n {
		id, ok := taps.LayerUint(uint64(i), uint64(n))
		if !ok || id > trunk || (id == trunk && !qwen4) {
			return fmt.Errorf("DFlash feature at index %d requests a layer outside the target", i)
		}
	}
	return nil
}
