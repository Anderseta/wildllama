package create

import (
	"bytes"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	st "github.com/ollama/ollama/fs/safetensors"
)

func TestWriteBlobsPrepackedExpertRows(t *testing.T) {
	const base = "model.layers.0.mlp.experts.gate_proj"
	for _, tc := range []struct {
		producer, suffix, weightType, scaleType, quant string
		scaleCols                                      int32
	}{
		{"compressed NVFP4", ".weight_packed", "U8", "F8_E4M3", "nvfp4", 4},
		{"ModelOpt NVFP4", ".weight", "U8", "F8_E4M3", "nvfp4", 4},
		{"ModelOpt MXFP8", ".weight", "F8_E4M3", "U8", "mxfp8", 1},
	} {
		t.Run(tc.producer, func(t *testing.T) {
			dir := t.TempDir()
			writeConfigJSON(t, dir, `{"architectures":["TestModel"]}`)
			weight := make([]byte, 2*3*32)
			for i := range weight {
				weight[i] = byte(i)
			}
			scale := bytes.Repeat([]byte{0x35}, int(2*3*tc.scaleCols))
			createTestSafetensors(t, filepath.Join(dir, "model.safetensors"), []*st.TensorData{
				st.NewTensorDataFromBytes(base+tc.suffix, tc.weightType, []int32{2, 3, 32}, weight),
				st.NewTensorDataFromBytes(base+".weight_scale", tc.scaleType, []int32{2, 3, tc.scaleCols}, scale),
			})
			inv, err := ReadInventory(dir)
			if err != nil {
				t.Fatal(err)
			}
			class, err := Classify(inv, "")
			if err != nil {
				t.Fatal(err)
			}
			specs, err := Plan(inv, class, defaultQuantPolicy{})
			if err != nil {
				t.Fatal(err)
			}
			if len(specs) != 1 || blobNeedsMLX(specs[0]) {
				t.Fatalf("expected one byte-only fused blob, got %+v", specs)
			}
			if got := inv.Tensors[base+tc.suffix].Shape; !slices.Equal(got, []int32{2, 3, 32}) {
				t.Fatalf("Plan changed the source shape to %v", got)
			}
			store := newCaptureStore()
			if _, err := WriteBlobs(t.Context(), specs, dir, store); err != nil {
				t.Fatal(err)
			}
			const name = base + ".weight"
			blob := store.blobs[name]
			h := blobHeader(t, blob)
			if w := h[name]; w.Dtype != "U32" || !slices.Equal(w.Shape, []int32{2, 3, 8}) {
				t.Errorf("weight header = %+v, want U32 [2 3 8]", w)
			}
			if s := h[name+".scale"]; s.Dtype != "U8" || !slices.Equal(s.Shape, []int32{2, 3, tc.scaleCols}) {
				t.Errorf("scale header = %+v, want U8 [2 3 %d]", s, tc.scaleCols)
			}
			if got := blobMetadata(t, blob)["quant_type"]; got != tc.quant {
				t.Errorf("quant_type = %q, want %q", got, tc.quant)
			}
			if !bytes.Equal(readPackedTensorRaw(t, blob, name), weight) || !bytes.Equal(readPackedTensorRaw(t, blob, name+".scale"), scale) {
				t.Error("packing changed the weight or scale bytes")
			}
		})
	}
}

func TestPlanPrequantizedInvalidWordShape(t *testing.T) {
	for _, shape := range [][]int32{nil, {8}, {2, 0}, {2, 7}, {2, 3, 7}} {
		inv := newInventory(sourceModelConfig{}, map[string]string{
			"linear.weight":       "F8_E4M3",
			"linear.weight_scale": "U8",
		})
		w := inv.Tensors["linear.weight"]
		w.Shape = shape
		inv.Tensors[w.Name] = w
		_, err := Plan(inv, Classification{Kind: SourcePrequantized}, defaultQuantPolicy{})
		if err == nil || !strings.Contains(err.Error(), w.Name) {
			t.Errorf("Plan(%v) error = %v, want invalid packed weight layout for %s", shape, err, w.Name)
		}
	}
}

func TestPlanPrequantizedMissingScale(t *testing.T) {
	for name, dtype := range map[string]string{
		"broken.weight":        "F8_E4M3",
		"broken.weight_packed": "U8",
	} {
		inv := newInventory(sourceModelConfig{}, map[string]string{
			"good.weight":       "F8_E4M3",
			"good.weight_scale": "U8",
			name:                dtype,
		})
		class, err := Classify(inv, "")
		if err != nil {
			t.Fatal(err)
		}
		if _, err := Plan(inv, class, defaultQuantPolicy{}); err == nil || !strings.Contains(err.Error(), name) || !strings.Contains(err.Error(), "scale") {
			t.Errorf("Plan() error = %v, want missing scale for %s", err, name)
		}
	}
}
