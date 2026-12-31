package create

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	st "github.com/ollama/ollama/fs/safetensors"
)

func writeConfigJSON(t testing.TB, dir, content string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(content), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestInventoryShapeOwnership(t *testing.T) {
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"architectures":["TestModel"]}`)
	var tensors []*st.TensorData
	for i := range 1025 {
		tensors = append(tensors, st.NewTensorDataFromBytes(fmt.Sprint(i), "U8", []int32{2, 3}, make([]byte, 6)))
	}
	tensors = append(tensors, st.NewTensorDataFromBytes("scalar", "U8", []int32{}, []byte{1}))
	createTestSafetensors(t, filepath.Join(dir, "model.safetensors"), tensors)
	inv, err := ReadInventory(dir)
	if err != nil {
		t.Fatal(err)
	}
	if scalar := inv.Tensors["scalar"]; scalar.Shape == nil || len(scalar.Shape) != 0 {
		t.Fatalf("scalar shape changed: %#v", scalar)
	}
	for i := range 1025 {
		shape := inv.Tensors[fmt.Sprint(i)].Shape
		if !slices.Equal(shape, []int32{2, 3}) || cap(shape) != len(shape) {
			t.Fatalf("tensor %d has shape %v, capacity %d", i, shape, cap(shape))
		}
		shape[0] = 4
	}
}

func BenchmarkExpertImport(b *testing.B) {
	const layers, experts = 4, 128
	dir := b.TempDir()
	writeConfigJSON(b, dir, `{"architectures":["TestModel"]}`)
	var tensors []*st.TensorData
	for layer := range layers {
		for expert := range experts {
			for _, proj := range []string{"gate", "up", "down"} {
				name := fmt.Sprintf("model.layers.%d.mlp.experts.%d.%s_proj.weight", layer, expert, proj)
				tensors = append(tensors,
					st.NewTensorDataFromBytes(name, "F8_E4M3", []int32{2, 4}, make([]byte, 8)),
					st.NewTensorDataFromBytes(name+"_scale_inv", "F32", []int32{1, 1}, make([]byte, 4)))
			}
		}
	}
	createTestSafetensors(b, filepath.Join(dir, "model.safetensors"), tensors)
	b.Run("inventory", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			inv, err := ReadInventory(dir)
			if err != nil || len(inv.Tensors) != len(tensors) {
				b.Fatalf("inventory: %d tensors, %v", len(inv.Tensors), err)
			}
		}
	})
	inv, err := ReadInventory(dir)
	if err != nil {
		b.Fatal(err)
	}
	b.Run("blockFP8", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			plan, err := Plan(inv, Classification{Kind: SourceBlockFP8}, defaultQuantPolicy{})
			if err != nil || len(plan) != layers || len(plan[0].Tensors[0].Sources) != experts*2 {
				b.Fatalf("plan: %d blobs, %v", len(plan), err)
			}
		}
	})
}

func TestReadInventory(t *testing.T) {
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"architectures":["TestModel"]}`)
	createTestSafetensors(t, filepath.Join(dir, "model.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("model.embed.weight", "BF16", []int32{4, 8}, make([]byte, 4*8*2)),
		st.NewTensorDataFromBytes("model.layers.0.weight", "BF16", []int32{8, 8}, make([]byte, 8*8*2)),
	})

	inv, err := ReadInventory(dir)
	if err != nil {
		t.Fatalf("ReadInventory() error = %v", err)
	}
	if len(inv.Tensors) != 2 {
		t.Fatalf("got %d tensors, want 2", len(inv.Tensors))
	}
	embed, ok := inv.Tensors["model.embed.weight"]
	if !ok {
		t.Fatal("missing model.embed.weight")
	}
	if embed.Dtype != "BF16" || !slices.Equal(embed.Shape, []int32{4, 8}) || embed.File != "model.safetensors" {
		t.Errorf("embed tensor = %+v", embed)
	}
	if !inv.Has("model.layers.0.weight") {
		t.Error("Has(model.layers.0.weight) = false, want true")
	}
}

func TestReadInventoryIncomplete(t *testing.T) {
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"architectures":["TestModel"]}`)
	createTestSafetensors(t, filepath.Join(dir, "model-00001-of-00002.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("model.a.weight", "BF16", []int32{4, 4}, make([]byte, 4*4*2)),
	})
	// The index references a second shard that is not present on disk.
	index := `{"weight_map":{"model.a.weight":"model-00001-of-00002.safetensors","model.b.weight":"model-00002-of-00002.safetensors"}}`
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), []byte(index), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := ReadInventory(dir)
	if err == nil || !strings.Contains(err.Error(), "incomplete") {
		t.Fatalf("ReadInventory() error = %v, want substring %q", err, "incomplete")
	}
}

func TestReadInventoryUsesIndexShardNames(t *testing.T) {
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"architectures":["TestModel"]}`)
	createTestSafetensors(t, filepath.Join(dir, "layers-0.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("model.layers.0.weight", "BF16", []int32{4, 4}, make([]byte, 4*4*2)),
		st.NewTensorDataFromBytes("unindexed.weight", "BF16", []int32{4, 4}, make([]byte, 4*4*2)),
	})
	createTestSafetensors(t, filepath.Join(dir, "outside.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("model.embed.weight", "BF16", []int32{4, 8}, make([]byte, 4*8*2)),
	})
	index := `{"weight_map":{"model.layers.0.weight":"layers-0.safetensors","model.embed.weight":"outside.safetensors"}}`
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), []byte(index), 0o644); err != nil {
		t.Fatal(err)
	}

	inv, err := ReadInventory(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(inv.Tensors) != 2 || !inv.Has("model.layers.0.weight") || !inv.Has("model.embed.weight") {
		t.Fatalf("indexed tensors = %v, want layer and embedding weights", inv.Tensors)
	}
	if inv.Has("unindexed.weight") {
		t.Fatal("unindexed tensor from an indexed shard must not be imported")
	}
	if got := inv.Tensors["model.layers.0.weight"].File; got != "layers-0.safetensors" {
		t.Fatalf("layer shard = %q, want layers-0.safetensors", got)
	}
}

func TestReadInventoryRejectsDuplicateIndexKeys(t *testing.T) {
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"architectures":["TestModel"]}`)
	createTestSafetensors(t, filepath.Join(dir, "good.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("w", "U8", []int32{1}, []byte{1}),
	})
	for _, index := range []string{
		`{"weight_map":{"w":"missing.safetensors","\u0077":"good.safetensors"}}`,
		`{"weight_map":{"w":"missing.safetensors"},"weight_map":{"w":"good.safetensors"}}`,
	} {
		if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), []byte(index), 0o600); err != nil {
			t.Fatal(err)
		}
		_, readErr := ReadInventory(dir)
		_, transferErr := SafetensorsWeightFiles(dir)
		for _, err := range []error{readErr, transferErr} {
			if err == nil || !strings.Contains(err.Error(), "duplicate") {
				t.Errorf("expected duplicate key error for %s, got %v", index, err)
			}
		}
	}
}

func TestReadInventoryRejectsUnsafeIndexShardPath(t *testing.T) {
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"architectures":["TestModel"]}`)
	index := `{"weight_map":{"model.weight":"../outside.safetensors"}}`
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), []byte(index), 0o644); err != nil {
		t.Fatal(err)
	}

	_, err := ReadInventory(dir)
	if err == nil || !strings.Contains(err.Error(), "invalid shard path") {
		t.Fatalf("ReadInventory() error = %v, want invalid shard path", err)
	}
}

func TestReadInventorySkipsConsolidated(t *testing.T) {
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"architectures":["TestModel"]}`)
	// Standard HF weights — imported.
	createTestSafetensors(t, filepath.Join(dir, "model.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("model.layers.0.weight", "BF16", []int32{8, 8}, make([]byte, 8*8*2)),
	})
	// Mistral consolidated weights shipped in the same repo — must be ignored so
	// they can't shadow or pollute the model tensors.
	createTestSafetensors(t, filepath.Join(dir, "consolidated-00001-of-00001.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("layers.0.attention.wq.weight", "BF16", []int32{8, 8}, make([]byte, 8*8*2)),
	})

	inv, err := ReadInventory(dir)
	if err != nil {
		t.Fatalf("ReadInventory() error = %v", err)
	}
	if len(inv.Tensors) != 1 || !inv.Has("model.layers.0.weight") {
		t.Errorf("tensors = %v, want only model.layers.0.weight", inv.Tensors)
	}
	if inv.Has("layers.0.attention.wq.weight") {
		t.Error("consolidated tensor was imported; consolidated-*.safetensors must be skipped")
	}
}

func TestInventoryRejectsEmptyWeightIndex(t *testing.T) {
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"architectures":["TestModel"]}`)
	createTestSafetensors(t, filepath.Join(dir, "model.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("weight", "U8", []int32{1}, []byte{1}),
	})
	for _, index := range []string{`{}`, `{"weight_map":{}}`, `{"weight_map":null}`} {
		if err := os.WriteFile(filepath.Join(dir, "model.safetensors.index.json"), []byte(index), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := ReadInventory(dir); err == nil {
			t.Errorf("import accepted index %s", index)
		}
	}
}

func TestReadInventoryRejectsMonolithicPlusShards(t *testing.T) {
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"architectures":["TestModel"]}`)
	createTestSafetensors(t, filepath.Join(dir, "model.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("model.a.weight", "BF16", []int32{4, 4}, make([]byte, 4*4*2)),
	})
	createTestSafetensors(t, filepath.Join(dir, "model-00001-of-00001.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("model.a.weight", "BF16", []int32{4, 4}, make([]byte, 4*4*2)),
	})

	_, err := ReadInventory(dir)
	if err == nil || !strings.Contains(err.Error(), "ambiguous") {
		t.Fatalf("ReadInventory() error = %v, want an 'ambiguous source' error", err)
	}
}

func TestReadInventoryRejectsDuplicateTensorAcrossShards(t *testing.T) {
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"architectures":["TestModel"]}`)
	createTestSafetensors(t, filepath.Join(dir, "model-00001-of-00002.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("model.a.weight", "BF16", []int32{4, 4}, make([]byte, 4*4*2)),
	})
	createTestSafetensors(t, filepath.Join(dir, "model-00002-of-00002.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("model.a.weight", "BF16", []int32{4, 4}, make([]byte, 4*4*2)),
	})

	_, err := ReadInventory(dir)
	if err == nil || !strings.Contains(err.Error(), "duplicate tensor") {
		t.Fatalf("ReadInventory() error = %v, want a 'duplicate tensor' error", err)
	}
}

func TestInventoryUnindexedShardSet(t *testing.T) {
	for _, tc := range []struct {
		name      string
		shards    []string
		wantError bool
	}{
		{"complete", []string{"00001-of-00002", "00002-of-00002"}, false},
		{"missing last", []string{"00001-of-00002"}, true},
		{"missing middle", []string{"00001-of-00003", "00003-of-00003"}, true},
		{"inconsistent totals", []string{"00001-of-00001", "00002-of-00002"}, true},
		{"out of range", []string{"00000-of-00001"}, true},
		{"duplicate part number", []string{"01-of-02", "1-of-2"}, true},
		{"custom shard names", []string{"embeddings", "layers"}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			writeConfigJSON(t, dir, `{"architectures":["TestModel"]}`)
			for _, shard := range tc.shards {
				createTestSafetensors(t, filepath.Join(dir, "model-"+shard+".safetensors"), []*st.TensorData{
					st.NewTensorDataFromBytes(shard, "F32", []int32{1}, make([]byte, 4)),
				})
			}
			files, transferErr := SafetensorsWeightFiles(dir)
			inv, readErr := ReadInventory(dir)
			if tc.wantError {
				if transferErr == nil || readErr == nil {
					t.Fatalf("incomplete shard set accepted: transfer %v, import %v", transferErr, readErr)
				}
			} else if transferErr != nil || readErr != nil || len(files) != len(tc.shards) || len(inv.Tensors) != len(tc.shards) {
				t.Fatalf("complete shard set: files %v, import %v, transfer %v", files, readErr, transferErr)
			}
		})
	}
}

func TestReadInventoryNoModelWeights(t *testing.T) {
	dir := t.TempDir()
	writeConfigJSON(t, dir, `{"architectures":["TestModel"]}`)
	// Only consolidated weights present — nothing importable.
	createTestSafetensors(t, filepath.Join(dir, "consolidated.safetensors"), []*st.TensorData{
		st.NewTensorDataFromBytes("layers.0.attention.wq.weight", "BF16", []int32{8, 8}, make([]byte, 8*8*2)),
	})

	_, err := ReadInventory(dir)
	if err == nil || !strings.Contains(err.Error(), "no model") {
		t.Fatalf("ReadInventory() error = %v, want a 'no model ... weights' error", err)
	}
}
