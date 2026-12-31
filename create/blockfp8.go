package create

import (
	"fmt"
	"slices"
	"strings"
)

// planBlockFP8 plans an HF block-FP8 source. MLX has no FP8 tensor type, so
// every FP8 weight is decoded to BF16 using its block scale and then quantized
// to the target (mxfp8); a weight the policy declines is still decoded and kept
// at BF16 (it is never stored as FP8). Everything else passes through at source
// precision.
func planBlockFP8(inv Inventory, target string, policy quantizePolicy) ([]BlobSpec, error) {
	// Reuse the source names rather than constructing both candidate
	// suffixes per expert. In sorted order _scale_inv follows _scale, so
	// it wins when both are present. Only the chosen companion is folded.
	names := sortedTensorNames(inv)
	scales := make(map[string]string)
	for _, name := range names {
		if weight, ok := fp8ScaleWeight(name); ok && isFP8Weight(inv, weight) {
			scales[weight] = name
		}
	}

	groups := make(map[string][]string)
	fp8Groups := make(map[string][]string)
	plain := names[:0]
	for _, name := range names {
		if weight, ok := fp8ScaleWeight(name); ok && scales[weight] == name {
			continue
		}
		if gp, perExpert := perExpertGroup(name); perExpert {
			if isFP8Weight(inv, name) {
				fp8Groups[gp] = append(fp8Groups[gp], name)
			} else {
				groups[gp] = append(groups[gp], name)
			}
			continue
		}
		plain = append(plain, name)
	}

	// Hundreds of experts normally form one output blob per group.
	// Already-stacked weights are still decoded individually.
	specs := make([]BlobSpec, 0, len(plain)+len(groups)+len(fp8Groups))
	for _, name := range plain {
		t := inv.Tensors[name]
		if strings.HasSuffix(name, ".weight") && isE4M3Dtype(t.Dtype) {
			scaleName, ok := scales[name]
			if !ok {
				return nil, fmt.Errorf("fp8 weight %q has no scale companion", name)
			}
			specs = append(specs, BlobSpec{
				Name: name,
				Tensors: []TensorSpec{{
					Name:      name,
					Sources:   []SourceTensor{t, inv.Tensors[scaleName]},
					Transform: TransformDecodeFP8,
					Quantize:  policy.quantizationType(name, t.Shape, target),
					OutDtype:  "BF16",
					OutShape:  t.Shape,
				}},
			})
			continue
		}

		specs = append(specs, BlobSpec{
			Name:    name,
			Tensors: []TensorSpec{{Name: name, Sources: []SourceTensor{t}}},
		})
	}

	for _, gp := range sortedKeys(groups) {
		groupSpecs, err := planExpertGroup(gp, groups[gp], inv, "", policy)
		if err != nil {
			return nil, err
		}
		specs = append(specs, groupSpecs...)
	}
	for _, gp := range sortedKeys(fp8Groups) {
		groupSpecs, err := planFP8ExpertGroup(gp, fp8Groups[gp], inv, scales, target, policy)
		if err != nil {
			return nil, err
		}
		specs = append(specs, groupSpecs...)
	}
	return specs, nil
}

// planFP8ExpertGroup packs a layer's disjoint per-expert block-FP8 weights into
// one blob: the experts of each projection are stacked into [experts, out, in],
// dequantized from FP8 with their block scales, and quantized per the policy.
// The stacking, decode, and quantize all run on the MLX writer thread; the
// planner only groups and orders the source weights and their scale companions.
func planFP8ExpertGroup(groupPrefix string, names []string, inv Inventory, scaleNames map[string]string, target string, policy quantizePolicy) ([]BlobSpec, error) {
	byProj, expertCount, err := indexExpertProjections(groupPrefix, names)
	if err != nil {
		return nil, err
	}
	tensorSpecs := make([]TensorSpec, 0, len(byProj))
	for _, proj := range sortedKeys(byProj) {
		experts := byProj[proj]
		base := inv.Tensors[names[experts[0]]]
		// Sources are the N weights followed by the N scales, in expert order,
		// matching what TransformDecodeStackFP8 expects.
		sources := make([]SourceTensor, 2*expertCount)
		weights, scales := sources[:expertCount], sources[expertCount:]
		for i := range expertCount {
			weight := inv.Tensors[names[experts[i]]]
			scaleName, ok := scaleNames[weight.Name]
			if !ok {
				return nil, fmt.Errorf("fp8 expert weight %q has no scale companion", weight.Name)
			}
			weights[i], scales[i] = weight, inv.Tensors[scaleName]
			if weight.Dtype != base.Dtype || !slices.Equal(weight.Shape, base.Shape) {
				return nil, fmt.Errorf("fp8 expert group %s projection %s has mismatched weight layout (%s %v vs %s %v)",
					groupPrefix, proj, base.Dtype, base.Shape, weight.Dtype, weight.Shape)
			}
			if scales[i].Dtype != scales[0].Dtype || !slices.Equal(scales[i].Shape, scales[0].Shape) {
				return nil, fmt.Errorf("fp8 expert group %s projection %s has mismatched scale layout (%s %v vs %s %v)",
					groupPrefix, proj, scales[0].Dtype, scales[0].Shape, scales[i].Dtype, scales[i].Shape)
			}
		}

		stackedName := groupPrefix + "." + proj + ".weight"
		stackedShape := append([]int32{int32(expertCount)}, base.Shape...)
		tensorSpecs = append(tensorSpecs, TensorSpec{
			Name:      stackedName,
			Sources:   sources,
			Transform: TransformDecodeStackFP8,
			Quantize:  policy.quantizationType(stackedName, stackedShape, target),
			OutDtype:  base.Dtype,
			OutShape:  stackedShape,
		})
	}
	return homogeneousExpertBlobs(groupPrefix, tensorSpecs), nil
}

// A missing companion is a planning error. Identify the weight independently
// so it cannot fall through to the unmodified or byte-stacked output path.
func isFP8Weight(inv Inventory, name string) bool {
	t, ok := inv.Tensors[name]
	return ok && strings.HasSuffix(name, ".weight") && isE4M3Dtype(t.Dtype)
}

func fp8ScaleWeight(name string) (string, bool) {
	if weight, ok := strings.CutSuffix(name, "_scale_inv"); ok {
		return weight, true
	}
	return strings.CutSuffix(name, "_scale")
}
