package server

import (
	"fmt"
	"math"
	"regexp"
	"slices"

	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/manifest"
)

func attachGGUFLoRA(layers []*modelLayer, files map[string]string) ([]*modelLayer, error) {
	var base *gguf.Metadata
	for _, layer := range layers {
		if layer.MediaType != manifest.MediaTypeImageModel {
			continue
		}
		if base != nil || layer.GGUF == nil || len(layer.splitLayers) != 0 {
			return nil, fmt.Errorf("%w: expected one unsplit GGUF base", errAdaptersUnsupported)
		}
		base = layer.GGUF
	}
	if base == nil || (base.Kind() != "model" && base.Kind() != "unknown") ||
		base.Architecture() == "" || base.Architecture() == "unknown" || !supportsGGUFLoRA(base) {
		return nil, fmt.Errorf("%w: expected a TQ1_G or muse-glimmer base model", errAdaptersUnsupported)
	}

	// validateCreateOptions limits this request to a single adapter. Replace
	// inherited layers only after the new adapter has passed every check.
	for name, digest := range files {
		adapter, err := ggufLayersWithMediaType(digest, name, manifest.MediaTypeImageAdapter)
		if err != nil {
			return nil, err
		}
		// A complete LoRA can declare zero or one part. The adapter path
		// bypasses the splitter, so validate its filename and totals here too.
		if _, split, err := splitGGUFGroupKey(adapter[0]); err != nil {
			return nil, fmt.Errorf("%w: %w", errAdaptersUnsupported, err)
		} else if split {
			return nil, fmt.Errorf("%w: split LoRA files are not supported", errAdaptersUnsupported)
		}
		if err := validateGGUFLoRA(base, adapter[0].GGUF); err != nil {
			return nil, fmt.Errorf("%w: %w", errAdaptersUnsupported, err)
		}
		layers = slices.DeleteFunc(layers, func(layer *modelLayer) bool {
			return layer.MediaType == manifest.MediaTypeImageAdapter
		})
		layers = append(layers, adapter...)
	}
	return layers, nil
}

func supportsGGUFLoRA(base *gguf.Metadata) bool {
	if base.Architecture() == "muse-glimmer" {
		return true
	}
	// The file type alone is a declaration. Require actual TQ1_G weights.
	for _, typ := range base.TensorTypes() {
		if typ == gguf.TensorTypeTQ1_G {
			return true
		}
	}
	return false
}

var loraMatrixName = regexp.MustCompile(`^blk\.[0-9]+\.[a-zA-Z0-9_]+\.weight\.lora_[ab]$`)

func validateGGUFLoRA(base, adapter *gguf.Metadata) error {
	if adapter.Architecture() != base.Architecture() {
		return fmt.Errorf("adapter architecture %q does not match base %q", adapter.Architecture(), base.Architecture())
	}
	if adapter.Kind() != "adapter" || adapter.ExactKeyValue("adapter.type").String() != "lora" ||
		adapter.Has("adapter.alora.invocation_tokens") || adapter.NumTensors() == 0 {
		return fmt.Errorf("expected a single GGUF LoRA with weight pairs")
	}
	// The native loader reads alpha as float32. Zero selects unscaled LoRA.
	alpha, ok := adapter.ExactKeyValue("adapter.lora.alpha").Any().(float32)
	if !ok || alpha < 0 || math.IsNaN(float64(alpha)) || math.IsInf(float64(alpha), 0) {
		return fmt.Errorf("adapter.lora.alpha must be a finite nonnegative float32")
	}

	// Index only adapter targets. A small adapter may touch a handful of
	// projections in a base with thousands of unrelated descriptors.
	type pair struct{ a, b [2]uint64 }
	pairs := make(map[string]pair, adapter.NumTensors()/2)
	for name, t := range adapter.TensorViews() {
		shape := t.MatrixShape()
		if !loraMatrixName.MatchString(name) || (t.Type != gguf.TensorTypeF16 && t.Type != gguf.TensorTypeF32) || shape[0] == 0 {
			return fmt.Errorf("unsupported LoRA tensor %q", name)
		}
		target := name[:len(name)-len(".lora_a")]
		p := pairs[target]
		if name[len(name)-1] == 'a' {
			p.a = shape
		} else {
			p.b = shape
		}
		pairs[target] = p
	}
	for name, t := range base.TensorViews() {
		p, ok := pairs[name]
		if !ok {
			continue
		}
		w := t.MatrixShape()
		if w[0] == 0 || p.a[0] == 0 || p.b[0] == 0 ||
			w[0] != p.a[0] || w[1] != p.b[1] || p.a[1] != p.b[0] {
			return fmt.Errorf("missing or incompatible LoRA weight pair for %q", name)
		}
		delete(pairs, name)
		if len(pairs) == 0 {
			return nil
		}
	}
	for name := range pairs {
		return fmt.Errorf("missing or incompatible LoRA weight pair for %q", name)
	}
	return nil
}
