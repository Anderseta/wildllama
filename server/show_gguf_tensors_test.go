package server

import (
	"bytes"
	"fmt"
	"os"
	"slices"
	"testing"

	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
)

func expertTensorFixture(t testing.TB, count int) gguf.Tensors {
	t.Helper()
	f, err := os.CreateTemp(t.TempDir(), "*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	items := make([]*gguftest.Tensor, count)
	for i := range items {
		items[i] = &gguftest.Tensor{Name: fmt.Sprintf("blk.%d.ffn_down.%d.weight", i/32, i%32), Type: gguf.TensorTypeF32, Shape: []uint64{2, 2, 1}, WriterTo: bytes.NewReader(make([]byte, 16))}
	}
	if err := gguftest.Write(f, gguftest.KV{"general.architecture": "qwen4exp", "qwen4exp.expert_count": uint32(32)}, items); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	model, err := gguf.ReadModel(f.Name(), 1)
	if err != nil {
		t.Fatal(err)
	}
	return model.Tensors()
}

func TestDescribeGGUFTensors(t *testing.T) {
	tensors := expertTensorFixture(t, 513)
	first := describeGGUFTensors(tensors)
	if len(first) != 513 {
		t.Fatal(len(first))
	}
	for i := range first {
		first[i].Shape[0] = 99
		first[i].Shape = append(first[i].Shape, 0)
	}
	expected := tensors.Items()
	for i, item := range describeGGUFTensors(tensors) {
		if item.Name != expected[i].Name || item.Type != "F32" || !slices.Equal(item.Shape, []uint64{2, 2, 1}) || len(item.Shape) != cap(item.Shape) {
			t.Fatalf("descriptor %d: %+v", i, item)
		}
	}
}

func BenchmarkDescribeGGUFTensors(b *testing.B) {
	tensors := expertTensorFixture(b, 4096)
	b.ReportAllocs()
	for b.Loop() {
		if len(describeGGUFTensors(tensors)) != 4096 {
			b.Fatal("incomplete tensor list")
		}
	}
}
