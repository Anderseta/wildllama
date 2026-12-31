package gguf_test

import (
	"bytes"
	"errors"
	"math"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
)

func writeMetadataFixture(t testing.TB, kv gguftest.KV, tensors []*gguftest.Tensor) string {
	t.Helper()
	f, err := os.CreateTemp(t.TempDir(), "*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	if err := gguftest.Write(f, kv, tensors); err != nil {
		f.Close()
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return f.Name()
}

func BenchmarkMoEHeadCounts(b *testing.B) {
	heads, kv := make([]uint32, 128), make([]int32, 128)
	for i := range heads {
		heads[i], kv[i] = uint32(16+i%2), int32(2+i%2)
	}
	path := writeMetadataFixture(b, gguftest.KV{
		"general.architecture":             "qwen4exp",
		"qwen4exp.attention.head_count":    heads,
		"qwen4exp.attention.head_count_kv": kv,
	}, nil)
	m, err := gguf.ReadFileMetadata(path, 0)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if m.HeadCountMax() != 17 || m.HeadCountKVMin() != 2 {
			b.Fatal("incorrect head counts")
		}
	}
}

func TestSkippedHeadCountsUseLayoutSummary(t *testing.T) {
	path := writeMetadataFixture(t, gguftest.KV{
		"general.architecture":             "qwen4exp",
		"qwen4exp.attention.head_count":    []int32{16, 32, 16},
		"qwen4exp.attention.head_count_kv": []uint32{4, 4, 2},
	}, nil)
	md, err := gguf.ReadFileMetadata(path, 1)
	if err != nil {
		t.Fatal(err)
	}
	if md.HeadCountMax() != 32 || md.HeadCountKVMin() != 2 || len(md.OmittedKeys()) != 2 {
		t.Fatalf("omitted tables yielded %d and %d with %v omitted", md.HeadCountMax(), md.HeadCountKVMin(), md.OmittedKeys())
	}
}

func TestReadFileMetadataSkipsLargeArrays(t *testing.T) {
	path := writeMetadataFixture(t, gguftest.KV{
		"general.architecture":          "llama",
		"general.file_type":             gguf.FileTypeQ4_K_M,
		"llama.block_count":             uint32(2),
		"llama.context_length":          uint32(4096),
		"llama.embedding_length":        uint32(128),
		"llama.attention.head_count":    []uint32{4, 8},
		"llama.attention.head_count_kv": []uint32{2, 4},
		"tokenizer.ggml.tokens":         []string{"zero", "one", "two"},
		"tokenizer.ggml.scores":         []float32{0, 1, 2},
		"tokenizer.ggml.model":          "gpt2",
	}, []*gguftest.Tensor{{
		Name:     "blk.0.attn_q.weight",
		Type:     gguf.TensorTypeF32,
		Shape:    []uint64{2, 3},
		WriterTo: bytes.NewReader(make([]byte, 24)),
	}})

	metadata, err := gguf.ReadFileMetadata(path, 2)
	if err != nil {
		t.Fatal(err)
	}
	if got := metadata.KeyValue("tokenizer.ggml.tokens").Strings(); got != nil {
		t.Fatalf("tokens = %v, want omitted", got)
	}
	if n, ok := metadata.KeyValue("tokenizer.ggml.tokens").ArrayLen(); !ok || n != 3 {
		t.Fatalf("omitted token count = %d, %t", n, ok)
	}
	if n, ok := metadata.KeyValue("attention.head_count").ArrayLen(); !ok || n != 2 {
		t.Fatalf("retained layer count = %d, %t", n, ok)
	}
	for _, key := range []string{"missing", "tokenizer.ggml.model", "context_length"} {
		if _, ok := metadata.KeyValue(key).ArrayLen(); ok {
			t.Fatalf("%s has no array length", key)
		}
	}
	if got := metadata.KeyValue("tokenizer.ggml.scores").Floats(); got != nil {
		t.Fatalf("scores = %v, want omitted", got)
	}
	if got := metadata.String("tokenizer.ggml.model"); got != "gpt2" {
		t.Fatalf("tokenizer model = %q, want gpt2", got)
	}
	if got := metadata.ContextLength(); got != 4096 {
		t.Fatalf("context length = %d, want 4096", got)
	}
	if got := metadata.HeadCountMax(); got != 8 {
		t.Fatalf("head count max = %d, want 8", got)
	}
	if got := metadata.HeadCountKVMin(); got != 2 {
		t.Fatalf("KV head count min = %d, want 2", got)
	}
	if got := metadata.ParameterCount(); got != 6 {
		t.Fatalf("parameter count = %d, want 6", got)
	}
	if got := metadata.FileType(); got != gguf.FileTypeQ4_K_M {
		t.Fatalf("file type = %v, want %v", got, gguf.FileTypeQ4_K_M)
	}
	if got := metadata.Values()["tokenizer.ggml.tokens"]; len(got.([]any)) != 0 {
		t.Fatalf("serialized tokens = %v, want empty array", got)
	}
	got := metadata.OmittedKeys()
	slices.Sort(got)
	if !slices.Equal(got, []string{"tokenizer.ggml.scores", "tokenizer.ggml.tokens"}) {
		t.Fatalf("omitted keys = %v", got)
	}
	if _, ok := metadata.Values()["general.parameter_count"]; ok {
		t.Fatal("Values contains derived parameter count")
	}
}

func TestReadFileMetadataRetainsAllArrays(t *testing.T) {
	path := writeMetadataFixture(t, gguftest.KV{
		"general.architecture":  "llama",
		"tokenizer.ggml.tokens": []string{"zero", "one", "two"},
	}, nil)

	metadata, err := gguf.ReadFileMetadata(path, -1)
	if err != nil {
		t.Fatal(err)
	}
	if got := metadata.KeyValue("tokenizer.ggml.tokens").Strings(); len(got) != 3 {
		t.Fatalf("tokens = %v, want three entries", got)
	}
}

func TestMetadataHeadCountsDefaultForEmptyArrays(t *testing.T) {
	path := writeMetadataFixture(t, gguftest.KV{
		"general.architecture":          "llama",
		"llama.attention.head_count":    []uint32{},
		"llama.attention.head_count_kv": []int32{},
	}, nil)

	metadata, err := gguf.ReadFileMetadata(path, 0)
	if err != nil {
		t.Fatal(err)
	}
	if got := metadata.HeadCountMax(); got != 1 {
		t.Fatalf("head count max = %d, want 1", got)
	}
	if got := metadata.HeadCountKVMin(); got != 1 {
		t.Fatalf("KV head count min = %d, want 1", got)
	}
}

func TestAdapterMetadataKeys(t *testing.T) {
	path := writeMetadataFixture(t, gguftest.KV{
		"general.architecture": "llama", "general.type": "adapter",
		"adapter.type": "lora", "adapter.lora.alpha": float32(8),
		"llama.adapter.type": "shadow", "llama.adapter.legacy": uint32(7),
	}, nil)
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	m, err := gguf.ReadFileMetadata(path, 1)
	if err != nil {
		t.Fatal(err)
	}
	for _, get := range []func(string) gguf.KeyValue{f.KeyValue, m.KeyValue} {
		if get("adapter.type").String() != "lora" || get("adapter.lora.alpha").Float() != 8 || get("adapter.legacy").Uint() != 7 {
			t.Fatal("adapter metadata was shadowed or missing")
		}
	}
}

func TestRejectUnrepresentableContextLength(t *testing.T) {
	for _, value := range []any{uint64(math.MaxInt) + 1, int32(-1), "4096"} {
		path := writeMetadataFixture(t, gguftest.KV{
			"general.architecture": "llama", "llama.context_length": value,
		}, nil)
		if _, err := gguf.ReadModel(path, 0); !errors.Is(err, gguf.ErrUnsupported) || !strings.Contains(err.Error(), "context_length") {
			t.Errorf("accepted context length %#v: %v", value, err)
		}
	}
}

func TestMetadataUintOKSplitKeys(t *testing.T) {
	path := writeMetadataFixture(t, gguftest.KV{
		"general.architecture": "llama",
		"split.count":          uint32(2),
		"llama.split.no":       int32(1),
	}, nil)

	metadata, err := gguf.ReadFileMetadata(path, 0)
	if err != nil {
		t.Fatal(err)
	}
	if got, ok := metadata.UintOK("split.count"); !ok || got != 2 {
		t.Fatalf("split count = %d, %v; want 2, true", got, ok)
	}
	if got, ok := metadata.UintOK("split.no"); !ok || got != 1 {
		t.Fatalf("split number = %d, %v; want 1, true", got, ok)
	}
}

func TestReadFileMetadataValidatesTensorData(t *testing.T) {
	path := writeMetadataFixture(t, gguftest.KV{
		"general.architecture": "llama",
	}, []*gguftest.Tensor{{
		Name:  "blk.0.attn_q.weight",
		Type:  gguf.TensorTypeF32,
		Shape: []uint64{8},
	}})

	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, info.Size()-32); err != nil {
		t.Fatal(err)
	}
	if _, err := gguf.ReadFileMetadata(path, 0); !errors.Is(err, gguf.ErrUnsupported) {
		t.Fatalf("ReadFileMetadata() error = %v, want ErrUnsupported", err)
	}
}

func TestReadFileMetadataUsesUnsignedAlignment(t *testing.T) {
	path := writeMetadataFixture(t, gguftest.KV{
		"general.architecture": "llama",
		"general.alignment":    uint32(64),
	}, []*gguftest.Tensor{{
		Name:  "blk.0.attn_q.weight",
		Type:  gguf.TensorTypeF32,
		Shape: []uint64{8},
	}})

	if _, err := gguf.ReadFileMetadata(path, 0); err != nil {
		t.Fatal(err)
	}
}

func TestReadMetadataFromFileLeavesHandleOpen(t *testing.T) {
	path := writeMetadataFixture(t, gguftest.KV{"general.architecture": "llama"}, nil)
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	m, err := gguf.ReadMetadataFromFile(f, 32)
	if err != nil || m.Architecture() != "llama" {
		t.Fatal(m, err)
	}
	if _, err := f.Seek(1, 0); err != nil {
		t.Fatal(err)
	}
	if _, err := gguf.ReadMetadataFromFile(f, 32); err == nil {
		t.Fatal("accepted misaligned header")
	}
	var magic [4]byte
	if _, err := f.ReadAt(magic[:], 0); err != nil || string(magic[:]) != "GGUF" {
		t.Fatal("caller no longer owns the file", err)
	}
}
