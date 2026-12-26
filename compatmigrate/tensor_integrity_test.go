package compatmigrate

import (
	"bytes"
	"errors"
	"io"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/fs/gguf"
)

func BenchmarkMigrationVocabulary(b *testing.B) {
	tokens := make([]string, 16384)
	for i := range tokens {
		tokens[i] = "token"
	}
	kv := outKV{"general.architecture": "llama", "tokenizer.ggml.tokens": tokens}
	f, err := os.CreateTemp(b.TempDir(), "vocabulary-*.gguf")
	if err != nil {
		b.Fatal(err)
	}
	defer f.Close()
	b.ReportAllocs()
	for b.Loop() {
		if _, err := f.Seek(0, io.SeekStart); err != nil {
			b.Fatal(err)
		}
		if err := writeGGUF(f, kv, nil); err != nil {
			b.Fatal(err)
		}
	}
}

func TestMigrationTensorBlockOrder(t *testing.T) {
	for name, want := range map[string]int{"blk.2.ffn": 2, "blk.102.weight": 102, "token_embd.weight": math.MaxInt, "blk.invalid.weight": math.MaxInt} {
		if got := (&outTensor{Name: name}).block(); got != want {
			t.Errorf("%s block %d, expected %d", name, got, want)
		}
	}
}

func TestMigrationInvalidOutputLayout(t *testing.T) {
	for name, tc := range map[string]struct {
		kv      outKV
		tensors []*outTensor
	}{
		"missing tensor":   {tensors: []*outTensor{nil}},
		"ambiguous keys":   {kv: outKV{"llama.block_count": uint32(2), "block_count": uint32(3)}},
		"bad alignment":    {kv: outKV{"general.alignment": uint32(24)}},
		"duplicate name":   {tensors: []*outTensor{fixtureTensor("a", gguf.TensorTypeF16, []uint64{1}), fixtureTensor("a", gguf.TensorTypeF32, []uint64{1})}},
		"fractional block": {tensors: []*outTensor{fixtureTensor("q", gguf.TensorTypeQ8_0, []uint64{16, 2})}},
		"offset overflow":  {tensors: []*outTensor{{Name: "huge", Kind: uint32(gguf.TensorTypeI8), Shape: []uint64{math.MaxInt64}, WriterTo: bytes.NewReader(nil)}}},
	} {
		t.Run(name, func(t *testing.T) {
			if tc.kv == nil {
				tc.kv = outKV{}
			}
			tc.kv["general.architecture"] = "llama"
			f, err := os.CreateTemp(t.TempDir(), "test-*.gguf")
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			if err := writeGGUF(f, tc.kv, tc.tensors); err == nil {
				t.Fatal("invalid layout accepted")
			}
		})
	}
}

func TestMigrationDetectsShortSourceAfterOpen(t *testing.T) {
	for _, promote := range []bool{false, true} {
		source := sourceTensorF16("a", []uint64{2}, []float32{1})
		if promote {
			source.SetOutputType(gguf.TensorTypeF32)
		}
		if _, err := source.WriteTo(io.Discard); !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Errorf("promote=%v: short source returned %v", promote, err)
		}
		if _, err := readSourceTensorFloatData(source); !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Errorf("short source accepted during concatenation: %v", err)
		}
	}
}

func TestMigrationChecksEveryOutput(t *testing.T) {
	for _, n := range []int{2, 6} {
		// A later aligned tensor will hide a short write in the final file size.
		first := fixtureTensor("a", gguf.TensorTypeF32, []uint64{1})
		first.WriterTo = bytes.NewReader(make([]byte, n))
		f, err := os.CreateTemp(t.TempDir(), "test-*.gguf")
		if err != nil {
			t.Fatal(err)
		}
		err = writeGGUF(f, outKV{"general.architecture": "llama"}, []*outTensor{first, fixtureTensor("b", gguf.TensorTypeF32, []uint64{1})})
		f.Close()
		if err == nil || !strings.Contains(err.Error(), "tensor") {
			t.Errorf("%d bytes for a 4-byte tensor accepted: %v", n, err)
		}
	}
}

func TestMigrationDecodesAllQuantizedPlanes(t *testing.T) {
	for _, kind := range []gguf.TensorType{gguf.TensorTypeQ8_0, gguf.TensorTypeQ5_0, gguf.TensorTypeQ4_K, gguf.TensorTypeQ6_K} {
		for _, shape := range [][]uint64{{256, 2, 4}, {256, 2, 2, 2}} {
			stride := int(gguf.TensorInfo{Type: kind, Shape: shape[:1]}.NumBytes())
			data := make([]byte, 8*stride)
			var expected []float32
			for i := range 8 {
				row := data[i*stride : (i+1)*stride]
				for j := range row {
					row[j] = byte(2 + i)
				}
				values, err := decodeTensorRow(kind, row, 256)
				if err != nil {
					t.Fatal(err)
				}
				expected = append(expected, values...)
			}
			values, err := decodeTensorData(kind, data, shape)
			if err != nil || !slices.Equal(values, expected) {
				t.Errorf("%v shape %v decoded %d of %d values: %v", kind, shape, len(values), len(expected), err)
			}
			if _, err := decodeTensorData(kind, data[:stride*2], shape); err == nil {
				t.Errorf("%v accepted missing planes for %v", kind, shape)
			}
		}
	}
}

func TestMigrationSlowConcatPromotes(t *testing.T) {
	q := sourceTensorF16("q", []uint64{2, 1}, []float32{1, 2})
	k := sourceTensorF16("k", []uint64{2, 1}, []float32{3, 4})
	out, err := concatSourceTensorsSlowDim(1, "attn.bias", q, k)
	if err != nil {
		t.Fatal(err)
	}
	if got := writeTensorF32(t, out); !slices.Equal(got, []float32{1, 2, 3, 4}) || q.hasOutput || k.hasOutput {
		t.Fatalf("promotion yielded %v or mutated source tensors", got)
	}
}
