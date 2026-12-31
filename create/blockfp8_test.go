package create

import (
	"fmt"
	"slices"
	"strings"
	"testing"
)

func TestPlanBlockFP8ExpertSourceOrder(t *testing.T) {
	const count = 16
	inv := Inventory{Tensors: make(map[string]SourceTensor)}
	for i := range count {
		for _, proj := range []string{"up", "down"} {
			name := fmt.Sprintf("model.layers.0.mlp.experts.%d.%s_proj.weight", i, proj)
			file := fmt.Sprintf("part-%d", i%3)
			inv.Tensors[name] = SourceTensor{Name: name, Dtype: "F8_E4M3", Shape: []int32{256, 256}, File: file}
			scale := name + "_scale"
			if i%2 == 0 {
				scale += "_inv"
			}
			inv.Tensors[scale] = SourceTensor{Name: scale, Dtype: "F32", Shape: []int32{2, 2}, File: file}
		}
	}
	plan, err := Plan(inv, Classification{Kind: SourceBlockFP8, Quantize: "mxfp8"}, defaultQuantPolicy{})
	if err != nil || len(plan) != 1 || len(plan[0].Tensors) != 2 {
		t.Fatalf("expert plan: %v, %v", plan, err)
	}
	for p, proj := range []string{"down", "up"} {
		sources := plan[0].Tensors[p].Sources
		if len(sources) != 2*count {
			t.Fatalf("%s: got %d sources", proj, len(sources))
		}
		for i := range count {
			name := fmt.Sprintf("model.layers.0.mlp.experts.%d.%s_proj.weight", i, proj)
			scale := name + "_scale"
			if i%2 == 0 {
				scale += "_inv"
			}
			if sources[i].Name != name || sources[count+i].Name != scale || sources[i].File != sources[count+i].File {
				t.Fatalf("expert %d: %+v, %+v", i, sources[i], sources[count+i])
			}
		}
	}
	scale := "model.layers.0.mlp.experts.10.down_proj.weight_scale_inv"
	inv.Tensors[scale].Shape[0]++
	if _, err := Plan(inv, Classification{Kind: SourceBlockFP8}, defaultQuantPolicy{}); err == nil || !strings.Contains(err.Error(), "mismatched scale layout") {
		t.Fatalf("invalid scale layout: %v", err)
	}
}

func blockFP8(tensors map[string]string) Inventory {
	// Block-fp8 sources are routed to planBlockFP8 by kind; the config is not
	// needed once classified, so build the inventory directly with realistic
	// shapes for the quantize policy.
	m := make(map[string]SourceTensor)
	for name, dtype := range tensors {
		shape := []int32{256, 256}
		if dtype != "F8_E4M3" && dtype != "BF16" {
			shape = []int32{1} // scale companions are small
		}
		m[name] = SourceTensor{Name: name, Dtype: dtype, Shape: shape}
	}
	return Inventory{Dir: "test", Tensors: m}
}

func TestPlanBlockFP8MissingScale(t *testing.T) {
	for _, name := range []string{
		"model.layers.0.self_attn.q_proj.weight",
		"model.layers.0.mlp.experts.0.gate_proj.weight",
	} {
		t.Run(name, func(t *testing.T) {
			inv := newInventory(fp8BlockConfig(128, 128), map[string]string{
				name:                        "F8_E4M3",
				"model.embed_tokens.weight": "BF16",
			})
			class, err := Classify(inv, "")
			if err != nil {
				t.Fatal(err)
			}
			if _, err := Plan(inv, class, defaultQuantPolicy{}); err == nil || !strings.Contains(err.Error(), name) || !strings.Contains(err.Error(), "scale") {
				t.Fatalf("Plan() error = %v, want missing scale for %s", err, name)
			}
		})
	}
}

func TestPlanBlockFP8ScalePreference(t *testing.T) {
	const weight = "model.layers.0.self_attn.q_proj.weight"
	inv := blockFP8(map[string]string{
		weight: "F8_E4M3", weight + "_scale": "F32", weight + "_scale_inv": "F32",
		"model.norm.weight": "BF16", "model.norm.weight_scale_inv": "F32",
	})
	specs, err := Plan(inv, Classification{Kind: SourceBlockFP8}, defaultQuantPolicy{})
	if err != nil {
		t.Fatal(err)
	}
	blob, ok := specByName(specs, weight)
	if !ok || len(blob.Tensors[0].Sources) != 2 || blob.Tensors[0].Sources[1].Name != weight+"_scale_inv" {
		t.Fatalf("incorrect preferred scale: %+v", blob)
	}
	for _, name := range []string{weight + "_scale", "model.norm.weight_scale_inv"} {
		if _, ok := specByName(specs, name); !ok {
			t.Fatalf("unconsumed tensor %s missing", name)
		}
	}
}

func TestPlanBlockFP8(t *testing.T) {
	inv := blockFP8(map[string]string{
		"model.layers.0.self_attn.q_proj.weight":           "F8_E4M3",
		"model.layers.0.self_attn.q_proj.weight_scale_inv": "F32",
		"model.layers.0.mlp.down_proj.weight":              "F8_E4M3",
		"model.layers.0.mlp.down_proj.weight_scale_inv":    "F32",
		"model.layers.0.input_layernorm.weight":            "F32", // norm stays as-is
		"model.embed_tokens.weight":                        "BF16",
		"lm_head.weight":                                   "BF16",
	})

	specs, err := Plan(inv, Classification{Kind: SourceBlockFP8, Quantize: "mxfp8"}, defaultQuantPolicy{})
	if err != nil {
		t.Fatalf("Plan() error = %v", err)
	}

	// FP8 weight: decode + quantize to mxfp8, scale folded in (not its own blob).
	q, ok := specByName(specs, "model.layers.0.self_attn.q_proj.weight")
	if !ok {
		t.Fatal("missing q_proj blob")
	}
	ts := q.Tensors[0]
	if ts.Transform != TransformDecodeFP8 || ts.Quantize != "mxfp8" || ts.OutDtype != "BF16" {
		t.Errorf("q_proj = %+v, want decode_fp8 + mxfp8 + BF16", ts)
	}
	if len(ts.Sources) != 2 || ts.Sources[0].Name != "model.layers.0.self_attn.q_proj.weight" ||
		ts.Sources[1].Name != "model.layers.0.self_attn.q_proj.weight_scale_inv" {
		t.Errorf("q_proj sources = %v, want [weight, scale_inv]", ts.Sources)
	}
	if _, leaked := specByName(specs, "model.layers.0.self_attn.q_proj.weight_scale_inv"); leaked {
		t.Error("scale companion must not be its own blob")
	}

	// Norm stays at source precision (F32), not quantized, not cast.
	norm, _ := specByName(specs, "model.layers.0.input_layernorm.weight")
	if norm.Tensors[0].Quantize != "" || norm.Tensors[0].Transform != TransformNone || norm.Tensors[0].OutDtype != "" {
		t.Errorf("norm = %+v, want kept at source precision", norm.Tensors[0])
	}

	// BF16 weights pass through untouched.
	lmHead, _ := specByName(specs, "lm_head.weight")
	if lmHead.Tensors[0].Quantize != "" || lmHead.Tensors[0].Transform != TransformNone {
		t.Errorf("lm_head = %+v, want kept at source precision", lmHead.Tensors[0])
	}
}

func TestPlanBlockFP8PrestackedExperts(t *testing.T) {
	// A pre-stacked fp8 expert tensor (one [E, out, in] tensor + one scale)
	// decodes + quantizes as an ordinary tensor — no per-expert stacking.
	inv := Inventory{Dir: "test", Tensors: map[string]SourceTensor{
		"model.layers.0.mlp.experts.gate_up_proj.weight":           {Name: "model.layers.0.mlp.experts.gate_up_proj.weight", Dtype: "F8_E4M3", Shape: []int32{8, 512, 256}},
		"model.layers.0.mlp.experts.gate_up_proj.weight_scale_inv": {Name: "model.layers.0.mlp.experts.gate_up_proj.weight_scale_inv", Dtype: "F32", Shape: []int32{8, 4, 2}},
	}}
	specs, err := Plan(inv, Classification{Kind: SourceBlockFP8, Quantize: "mxfp8"}, defaultQuantPolicy{})
	if err != nil {
		t.Fatalf("Plan() error = %v", err)
	}
	w, ok := specByName(specs, "model.layers.0.mlp.experts.gate_up_proj.weight")
	if !ok || len(specs) != 1 {
		t.Fatalf("want single decode blob; got %v", specNames(specs))
	}
	ts := w.Tensors[0]
	if ts.Transform != TransformDecodeFP8 || ts.Quantize != "mxfp8" || !slices.Equal(ts.OutShape, []int32{8, 512, 256}) {
		t.Errorf("pre-stacked fp8 expert = %+v, want decode_fp8 + mxfp8 + 3D shape", ts)
	}
}

func TestPlanBlockFP8PerExpertStacked(t *testing.T) {
	// Disjoint per-expert fp8 weights are grouped by projection, stacked into one
	// [experts, out, in] tensor, and decoded+quantized together. Sources are the
	// N weights followed by the N scales, in expert-index order.
	inv := Inventory{Dir: "test", Tensors: map[string]SourceTensor{
		"model.layers.0.mlp.experts.0.gate_proj.weight":       {Name: "model.layers.0.mlp.experts.0.gate_proj.weight", Dtype: "F8_E4M3", Shape: []int32{256, 256}},
		"model.layers.0.mlp.experts.0.gate_proj.weight_scale": {Name: "model.layers.0.mlp.experts.0.gate_proj.weight_scale", Dtype: "BF16", Shape: []int32{2, 2}},
		"model.layers.0.mlp.experts.1.gate_proj.weight":       {Name: "model.layers.0.mlp.experts.1.gate_proj.weight", Dtype: "F8_E4M3", Shape: []int32{256, 256}},
		"model.layers.0.mlp.experts.1.gate_proj.weight_scale": {Name: "model.layers.0.mlp.experts.1.gate_proj.weight_scale", Dtype: "BF16", Shape: []int32{2, 2}},
	}}
	specs, err := Plan(inv, Classification{Kind: SourceBlockFP8, Quantize: "mxfp8"}, defaultQuantPolicy{})
	if err != nil {
		t.Fatalf("Plan() error = %v", err)
	}
	if len(specs) != 1 {
		t.Fatalf("want single stacked blob; got %v", specNames(specs))
	}
	spec, ok := specByName(specs, "model.layers.0.mlp.experts")
	if !ok || len(spec.Tensors) != 1 {
		t.Fatalf("want one stacked expert group; got %v", specNames(specs))
	}
	ts := spec.Tensors[0]
	if ts.Name != "model.layers.0.mlp.experts.gate_proj.weight" {
		t.Errorf("stacked name = %q, want model.layers.0.mlp.experts.gate_proj.weight", ts.Name)
	}
	if ts.Transform != TransformDecodeStackFP8 || ts.Quantize != "mxfp8" || ts.OutDtype != "F8_E4M3" || !slices.Equal(ts.OutShape, []int32{2, 256, 256}) {
		t.Errorf("stacked fp8 expert = %+v, want decode_stack_fp8 + mxfp8 + F8_E4M3 + [2 256 256]", ts)
	}
	wantSources := []string{
		"model.layers.0.mlp.experts.0.gate_proj.weight",
		"model.layers.0.mlp.experts.1.gate_proj.weight",
		"model.layers.0.mlp.experts.0.gate_proj.weight_scale",
		"model.layers.0.mlp.experts.1.gate_proj.weight_scale",
	}
	if len(ts.Sources) != len(wantSources) {
		t.Fatalf("sources = %d, want %d (N weights then N scales)", len(ts.Sources), len(wantSources))
	}
	for i, want := range wantSources {
		if ts.Sources[i].Name != want {
			t.Errorf("source[%d] = %q, want %q", i, ts.Sources[i].Name, want)
		}
	}
}

func TestPlanBlockFP8InvalidExpertIndices(t *testing.T) {
	tests := []struct {
		name    string
		tensors map[string]string
		wantErr string
	}{
		{
			name: "gap",
			tensors: map[string]string{
				"model.layers.0.mlp.experts.0.gate_proj.weight":           "F8_E4M3",
				"model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": "F32",
				"model.layers.0.mlp.experts.2.gate_proj.weight":           "F8_E4M3",
				"model.layers.0.mlp.experts.2.gate_proj.weight_scale_inv": "F32",
			},
			wantErr: "missing expert index 1",
		},
		{
			name: "projection count mismatch",
			tensors: map[string]string{
				"model.layers.0.mlp.experts.0.down_proj.weight":           "F8_E4M3",
				"model.layers.0.mlp.experts.0.down_proj.weight_scale_inv": "F32",
				"model.layers.0.mlp.experts.0.gate_proj.weight":           "F8_E4M3",
				"model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": "F32",
				"model.layers.0.mlp.experts.1.gate_proj.weight":           "F8_E4M3",
				"model.layers.0.mlp.experts.1.gate_proj.weight_scale_inv": "F32",
			},
			wantErr: "want 1 to match the other projections",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := Plan(blockFP8(tt.tensors), Classification{Kind: SourceBlockFP8, Quantize: "mxfp8"}, defaultQuantPolicy{})
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Fatalf("Plan() error = %v, want error containing %q", err, tt.wantErr)
			}
		})
	}
}
