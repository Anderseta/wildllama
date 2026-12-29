package gguf_test

import (
	"bytes"
	"errors"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
)

func TestReadModelRejectsInvalidStandaloneSplitMetadata(t *testing.T) {
	for name, kv := range map[string]gguftest.KV{
		"negative":       {"split.count": int32(-1)},
		"not an integer": {"split.count": "2"},
		"orphan":         {"split.no": uint16(1)},
		"invalid single": {"split.count": uint16(1), "split.no": int32(-1)},
		"oversized":      {"split.count": uint32(65536)},
	} {
		t.Run(name, func(t *testing.T) {
			kv["general.architecture"] = "qwen4exp"
			path := writeMetadataFixture(t, kv, nil)
			if _, err := gguf.ReadModel(path, 1); !errors.Is(err, gguf.ErrUnsupported) || !strings.Contains(err.Error(), "split.") {
				t.Fatalf("invalid split descriptor: %v", err)
			}
		})
	}
	for _, count := range []uint16{0, 1} {
		path := writeMetadataFixture(t, gguftest.KV{"general.architecture": "llama", "split.count": count, "split.no": uint16(0)}, nil)
		if _, err := gguf.ReadModel(path, 1); err != nil {
			t.Fatalf("single file with count %d: %v", count, err)
		}
	}
}

func TestExpertIndexPartialIterationAndIsolation(t *testing.T) {
	const count = 520
	tensors := make([]*gguftest.Tensor, count)
	for i := range tensors {
		tensors[i] = &gguftest.Tensor{Name: fmt.Sprintf("blk.%d.ffn_down_exps.weight", i), Type: gguf.TensorTypeF32, Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))}
	}
	f, err := gguf.Open(writeMetadataFixture(t, gguftest.KV{"general.architecture": "qwen4exp"}, tensors))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	for i, ti := range f.TensorInfos() {
		ti.Shape[0] = 7
		if i == 127 {
			break
		}
	}
	if !f.HasTensor(tensors[0].Name) || !f.HasTensor(tensors[count-1].Name) || f.HasTensor("absent") {
		t.Fatal("lookups after a partial read failed")
	}
	if !f.HasTensorPrefix("blk.412.ffn_down") || f.HasTensorPrefix("blk.520.") {
		t.Fatal("incorrect expert prefix match")
	}
	if _, err := f.CheckedTensorDataOffset(); err != nil {
		t.Fatal(err)
	}
	for _, want := range tensors {
		ti := f.TensorInfo(want.Name)
		if ti.Name != want.Name || !slices.Equal(ti.Shape, []uint64{1}) {
			t.Fatalf("unexpected descriptor for %s: %+v", want.Name, ti)
		}
		ti.Shape[0] = 5
	}
	got, r, err := f.TensorReader(tensors[0].Name)
	if err != nil || got.NumBytes() != 4 || r == nil {
		t.Fatalf("validated shape changed: %+v, %v", got, err)
	}
}

func BenchmarkExpertLookup(b *testing.B) {
	benchmarkExpertLookup(b, false)
}

func BenchmarkExpertExists(b *testing.B) {
	benchmarkExpertLookup(b, true)
}

func benchmarkExpertLookup(b *testing.B, existsOnly bool) {
	const count = 1024
	names := make([]string, count)
	tensors := make([]*gguftest.Tensor, count)
	for i := range names {
		names[i] = fmt.Sprintf("blk.%d.ffn_down.%d.weight", i/32, i%32)
		tensors[i] = &gguftest.Tensor{Name: names[i], Type: gguf.TensorTypeF32, Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))}
	}
	path := writeMetadataFixture(b, gguftest.KV{"general.architecture": "qwen4exp"}, tensors)
	f, err := gguf.Open(path)
	if err != nil {
		b.Fatal(err)
	}
	defer f.Close()
	f.TensorDataOffset()
	b.ReportAllocs()
	if existsOnly {
		for b.Loop() {
			for _, name := range names {
				if !f.HasTensor(name) {
					b.Fatal(name)
				}
			}
		}
		return
	}
	for b.Loop() {
		for _, name := range names {
			if !f.TensorInfo(name).Valid() {
				b.Fatal(name)
			}
		}
	}
}

func BenchmarkMoEScalarHeader(b *testing.B) {
	kv := gguftest.KV{
		"general.architecture": "qwen4exp", "qwen4exp.expert_count": uint32(256),
		"qwen4exp.expert_used_count": uint32(8),
	}
	for i := range 40 {
		prefix := fmt.Sprintf("qwen4exp.block.%d.", i)
		kv[prefix+"size"] = uint32(1024 + i)
		kv[prefix+"scale"] = float32(i) + 0.125
		kv[prefix+"label"] = prefix
	}
	path := writeMetadataFixture(b, kv, nil)
	b.ReportAllocs()
	for b.Loop() {
		md, err := gguf.ReadFileMetadata(path, 1)
		if err != nil || md.ExpertCount() != 256 || md.Uint("block.39.size") != 1063 {
			b.Fatal(err)
		}
	}
}

func BenchmarkMoEHeaderScan(b *testing.B) {
	tokens := make([]string, 248320)
	for i := range tokens {
		tokens[i] = fmt.Sprintf("tok_%d", i)
	}
	path := writeMetadataFixture(b, gguftest.KV{
		"general.architecture": "qwen4exp", "qwen4exp.expert_count": uint32(256),
		"tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": make([]int32, len(tokens)),
	}, nil)
	b.ReportAllocs()
	for b.Loop() {
		md, err := gguf.ReadFileMetadata(path, 1)
		if err != nil || md.ExpertCount() != 256 {
			b.Fatal(err)
		}
	}
}

func BenchmarkReadExpertMetadata(b *testing.B) {
	var tensors []*gguftest.Tensor
	for i := range 1024 {
		tensors = append(tensors, &gguftest.Tensor{Name: fmt.Sprintf("blk.%d.ffn_down.%d.weight", i/32, i%32), Type: gguf.TensorTypeF32, Shape: []uint64{2, 2, 1}, WriterTo: bytes.NewReader(make([]byte, 16))})
	}
	path := writeMetadataFixture(b, gguftest.KV{"general.architecture": "qwen4exp", "qwen4exp.expert_count": uint32(32)}, tensors)
	b.ReportAllocs()
	for b.Loop() {
		model, err := gguf.ReadModel(path, 1)
		if err != nil || model.KV().NumTensors() != len(tensors) {
			b.Fatal(err)
		}
	}
}

func BenchmarkVerboseSplitGGUF(b *testing.B) {
	// Some splitters repeat the tokenizer. Only the first copy is returned.
	tokens := make([]string, 128<<10)
	for i := range tokens {
		tokens[i] = fmt.Sprintf("token%d", i)
	}
	part := func(index uint16) string {
		return writeMetadataFixture(b, gguftest.KV{
			"general.architecture": "qwen4exp", "split.no": index, "split.count": uint16(2),
			"split.tensors.count": int32(0), "tokenizer.ggml.tokens": tokens,
		}, nil)
	}
	first, second := part(0), part(1)
	b.ReportAllocs()
	for b.Loop() {
		m, err := gguf.ReadModel(first, -1, second)
		if err != nil || len(m.KV().KeyValue("tokenizer.ggml.tokens").Any().([]string)) != len(tokens) {
			b.Fatal(err)
		}
	}
}

func TestStandaloneExpertRouting(t *testing.T) {
	for _, tc := range []struct {
		used  any
		valid bool
	}{
		{uint32(8), true}, {[]int16{0, 4, 8}, true}, {uint16(9), false},
		{int32(-1), false}, {[]uint32{4, 4}, false}, {[]uint32{0, 8, 9}, false}, {[]int32{0, -1, 1}, false},
	} {
		p := writeMetadataFixture(t, gguftest.KV{
			"general.architecture": "qwen4exp", "qwen4exp.expert_count": uint32(8),
			"qwen4exp.block_count": uint32(3), "qwen4exp.expert_used_count": tc.used,
		}, nil)
		for _, limit := range []int{1, 0, -1} {
			_, err := gguf.ReadModel(p, limit)
			if (tc.valid && err != nil) || (!tc.valid && (!errors.Is(err, gguf.ErrUnsupported) || !strings.Contains(err.Error(), "expert_used_count"))) {
				t.Fatalf("routing %v limit %d: %v", tc.used, limit, err)
			}
		}
	}
}

func TestSplitModelExpertRouting(t *testing.T) {
	const key = "qwen4exp.expert_used_count"
	part := func(index uint16, used any) string {
		kv := gguftest.KV{"general.architecture": "qwen4exp", "split.no": index, "split.count": uint16(2)}
		if index == 0 {
			kv["qwen4exp.block_count"] = uint32(4)
			kv["qwen4exp.expert_count"] = uint32(32)
		}
		if used != nil {
			kv[key] = used
		}
		return writeMetadataFixture(t, kv, nil)
	}
	a := part(0, []uint32{0, 4, 8, 4})
	b := part(1, []int32{0, 4, 8, 4})
	for _, limit := range []int{1, 0, -1} {
		m, err := gguf.ReadModel(a, limit, b)
		if err != nil {
			t.Fatalf("matching routing, array limit %d: %v", limit, err)
		}
		if slices.Contains(m.KV().OmittedKeys(), key) != (limit == 1) {
			t.Fatal("routing comparison changed the requested array limit")
		}
		for _, mismatch := range []any{[]uint32{0, 8, 4, 4}, []int16{0, 4, -1, 4}, uint32(8), []uint32{0, 4, 8}} {
			if _, err := gguf.ReadModel(a, limit, part(1, mismatch)); !errors.Is(err, gguf.ErrUnsupported) || !strings.Contains(err.Error(), "expert_used_count") {
				t.Fatalf("limit %d, inconsistent routing %v: %v", limit, mismatch, err)
			}
		}
	}
	if _, err := gguf.ReadModel(part(0, uint32(4)), 1, part(1, []uint32{4, 4, 4, 4})); err != nil {
		t.Fatalf("constant table and matching scalar: %v", err)
	}
	for _, late := range []any{[]uint32{8, 8}, []uint32{4, 8, 33, 8}} {
		if _, err := gguf.ReadModel(part(0, nil), 1, part(1, late)); !errors.Is(err, gguf.ErrUnsupported) {
			t.Fatalf("missing cross-shard bound check for %v: %v", late, err)
		}
	}
}

func TestSplitModelAttentionLayout(t *testing.T) {
	for _, name := range []string{
		"attention.head_count", "attention.head_count_kv", "attention.key_length", "attention.value_length",
		"attention.compress_ratios", "attention.recurrent_layers", "attention.sliding_window_pattern",
	} {
		t.Run(name, func(t *testing.T) {
			key := "qwen4exp." + name
			part := func(index uint16, values any) string {
				kv := gguftest.KV{"general.architecture": "qwen4exp", "split.no": index, "split.count": uint16(2), key: values}
				if index == 0 {
					kv["qwen4exp.block_count"] = uint32(4)
				}
				return writeMetadataFixture(t, kv, nil)
			}
			a := part(0, []uint32{1, 0, 1, 0})
			b := part(1, []int32{1, 0, 1, 0})
			c := part(1, []int32{1, 1, 0, 0})
			if name == "attention.recurrent_layers" || name == "attention.sliding_window_pattern" {
				a = part(0, []bool{true, false, true, false})
				c = part(1, []bool{true, true, false, false})
			}
			for _, limit := range []int{1, 0, -1} {
				m, err := gguf.ReadModel(a, limit, b)
				if err != nil {
					t.Fatalf("equivalent layer tables, limit %d: %v", limit, err)
				}
				if slices.Contains(m.KV().OmittedKeys(), key) != (limit == 1) {
					t.Fatal("layer comparison changed requested metadata retention")
				}
				if _, err := gguf.ReadModel(a, limit, c); !errors.Is(err, gguf.ErrUnsupported) || !strings.Contains(err.Error(), name) {
					t.Fatalf("inconsistent layer order, limit %d: %v", limit, err)
				}
			}
			if _, err := gguf.ReadModel(part(0, uint32(1)), 1, part(1, []uint32{1, 1, 1, 1})); err != nil {
				t.Fatalf("equivalent scalar and constant table: %v", err)
			}
			// Equal tables can still have the wrong number of entries.
			short := []uint32{1, 0}
			if _, err := gguf.ReadModel(part(0, short), 1, part(1, short)); !errors.Is(err, gguf.ErrUnsupported) || !strings.Contains(err.Error(), name) {
				t.Fatalf("accepted two entries for four layers: %v", err)
			}
		})
	}
}

func TestSplitLayerCountDeclaredAfterTable(t *testing.T) {
	first := writeMetadataFixture(t, gguftest.KV{
		"general.architecture": "llama", "split.count": uint16(2), "split.no": uint16(0),
		"llama.attention.head_count": []uint32{2, 4},
	}, nil)
	second := writeMetadataFixture(t, gguftest.KV{
		"general.architecture": "llama", "split.count": uint16(2), "split.no": uint16(1), "llama.block_count": uint32(3),
	}, nil)
	for _, limit := range []int{1, 0, -1} {
		if _, err := gguf.ReadModel(first, limit, second); !errors.Is(err, gguf.ErrUnsupported) || !strings.Contains(err.Error(), "attention.head_count") {
			t.Fatalf("accepted mismatched late block count, limit=%d: %v", limit, err)
		}
	}
}

func TestTensorReaderDetectsTruncationDuringRead(t *testing.T) {
	path := writeMetadataFixture(t, gguftest.KV{"general.architecture": "llama"}, []*gguftest.Tensor{
		{Name: "a", Type: gguf.TensorTypeF32, Shape: []uint64{8}, WriterTo: bytes.NewReader(make([]byte, 32))},
	})
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	_, reader, err := f.TensorReader("a")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := io.CopyN(io.Discard, reader, 8); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, f.TensorDataOffset()+12); err != nil {
		t.Fatal(err)
	}
	// A clean EOF here would let a streaming importer splice in the next tensor.
	got, err := io.ReadAll(io.MultiReader(reader, strings.NewReader("next")))
	if !errors.Is(err, io.ErrUnexpectedEOF) || len(got) != 4 {
		t.Fatalf("read %q, error %v, expected four remaining bytes and unexpected EOF", got, err)
	}
}

func TestTensorTableRecheckedAfterTruncation(t *testing.T) {
	path := writeMetadataFixture(t, gguftest.KV{"general.architecture": "llama"}, []*gguftest.Tensor{
		{Name: "a", Type: gguf.TensorTypeF32, Shape: []uint64{8}, WriterTo: bytes.NewReader(make([]byte, 32))},
		{Name: "b", Type: gguf.TensorTypeF32, Shape: []uint64{8}, WriterTo: bytes.NewReader(make([]byte, 32))},
	})
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	offset, err := f.CheckedTensorDataOffset()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, offset+32); err != nil {
		t.Fatal(err)
	}
	if _, err := f.CheckedTensorDataOffset(); !errors.Is(err, gguf.ErrUnsupported) {
		t.Errorf("accepted truncated table: %v", err)
	}
	if _, _, err := f.TensorReader("a"); !errors.Is(err, gguf.ErrUnsupported) {
		t.Errorf("accepted first tensor despite missing second tensor: %v", err)
	}
}

func TestSplitModelKinds(t *testing.T) {
	part := func(index uint16, kind string) string {
		kv := gguftest.KV{"general.architecture": "qwen4exp", "split.no": index, "split.count": uint16(3), "split.tensors.count": int32(0)}
		if kind != "" {
			kv["general.type"] = kind
		}
		return writeMetadataFixture(t, kv, nil)
	}
	a, b := part(0, ""), part(1, "model")
	if _, err := gguf.ReadModel(a, 0, b, part(2, "adapter")); !errors.Is(err, gguf.ErrUnsupported) {
		t.Fatalf("mixed model and adapter accepted: %v", err)
	}
	if _, err := gguf.ReadModel(a, 0, b, part(2, "model")); err != nil {
		t.Fatal(err)
	}
}

func TestSplitModelRejectsConflictingLayout(t *testing.T) {
	for _, key := range []string{
		"expert_count", "expert_used_count", "block_count", "embedding_length",
		"context_length", "full_attention_interval", "nextn_predict_layers", "attention.sliding_window",
		"attention.indexer.key_length", "attention.indexer.top_k", "hyper_connection.count",
		"attention.kv_lora_rank", "rope.dimension_count", "attention.key_length_mla", "attention.value_length_mla",
		"ssm.conv_kernel", "ssm.inner_size", "ssm.state_size", "ssm.group_count",
		"ple.conv_kernel", "ple.ngram_size",
	} {
		t.Run(key, func(t *testing.T) {
			part := func(index uint16, value uint32) string {
				kv := gguftest.KV{"general.architecture": "qwen4exp", "split.no": index, "split.count": uint16(3), "split.tensors.count": int32(0)}
				if value != 0 {
					kv["qwen4exp."+key] = value
				}
				return writeMetadataFixture(t, kv, nil)
			}
			a, b := part(0, 0), part(1, 128)
			if _, err := gguf.ReadModel(a, 0, b, part(2, 256)); !errors.Is(err, gguf.ErrUnsupported) || !strings.Contains(err.Error(), key) {
				t.Fatalf("accepted inconsistent layout: %v", err)
			}
			if _, err := gguf.ReadModel(a, 0, b, part(2, 128)); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestSplitSecondaryVocabulary(t *testing.T) {
	part := func(index uint16, token string) string {
		return writeMetadataFixture(t, gguftest.KV{"general.architecture": "qwen4exp", "split.no": index,
			"split.count": uint16(2), "split.tensors.count": int32(0), "tokenizer.ggml.tokens": []string{token, "two"}}, nil)
	}
	m, err := gguf.ReadModel(part(0, "original"), -1, part(1, "secondary"))
	if err != nil {
		t.Fatal(err)
	}
	if got := m.KV().KeyValue("tokenizer.ggml.tokens").Strings(); !slices.Equal(got, []string{"original", "two"}) {
		t.Fatalf("wrong tokens: %q", got)
	}
}

func TestReadModelAggregatesFiles(t *testing.T) {
	primary := writeMetadataFixture(t, gguftest.KV{
		"general.architecture": "llama",
		"general.file_type":    gguf.FileTypeF16,
		"llama.context_length": uint32(4096),
	}, []*gguftest.Tensor{{
		Name:     "blk.0.attn_q.weight",
		Type:     gguf.TensorTypeF32,
		Shape:    []uint64{2},
		WriterTo: bytes.NewReader(make([]byte, 8)),
	}})
	shard := writeMetadataFixture(t, gguftest.KV{
		"general.architecture": "unknown",
		"general.file_type":    gguf.FileTypeUnknown,
	}, []*gguftest.Tensor{{
		Name:     "blk.1.attn_q.weight",
		Type:     gguf.TensorTypeF16,
		Shape:    []uint64{4},
		WriterTo: bytes.NewReader(make([]byte, 8)),
	}})

	model, err := gguf.ReadModel(primary, 0, shard)
	if err != nil {
		t.Fatal(err)
	}
	if got := model.KV().Architecture(); got != "llama" {
		t.Fatalf("architecture = %q, want llama", got)
	}
	if got := model.KV().ContextLength(); got != 4096 {
		t.Fatalf("context length = %d, want 4096", got)
	}
	if got := model.KV().ParameterCount(); got != 6 {
		t.Fatalf("parameter count = %d, want 6", got)
	}
	if got, _ := model.KV().Values()["general.parameter_count"].(uint64); got != 6 {
		t.Fatalf("serialized parameter count = %d, want 6", got)
	}
	if got := len(model.Tensors().Items()); got != 2 {
		t.Fatalf("tensor count = %d, want 2", got)
	}
	if got := len(model.Tensors().Items("blk.1.")); got != 1 {
		t.Fatalf("filtered tensor count = %d, want 1", got)
	}
	if got := model.Tensors().Size(); got != 16 {
		t.Fatalf("tensor size = %d, want 16", got)
	}
	if got := model.Tensors().Size("blk.1."); got != 8 {
		t.Fatalf("filtered tensor size = %d, want 8", got)
	}
	if got, want := model.Files(), []string{primary, shard}; !slices.Equal(got, want) {
		t.Fatalf("files = %q, want %q", got, want)
	}
	var wantFileSize uint64
	for _, path := range []string{primary, shard} {
		info, err := os.Stat(path)
		if err != nil {
			t.Fatal(err)
		}
		wantFileSize += uint64(info.Size())
	}
	if got := model.FileSize(); got != wantFileSize {
		t.Fatalf("file size = %d, want %d", got, wantFileSize)
	}
}

func TestModelTensorItemsAreCopies(t *testing.T) {
	path := writeMetadataFixture(t, gguftest.KV{
		"general.architecture": "llama",
	}, []*gguftest.Tensor{{
		Name:     "weight",
		Type:     gguf.TensorTypeF32,
		Shape:    []uint64{2},
		WriterTo: bytes.NewReader(make([]byte, 8)),
	}})

	model, err := gguf.ReadModel(path, 0)
	if err != nil {
		t.Fatal(err)
	}
	items := model.Tensors().Items()
	items[0].Name = "changed"
	items[0].Shape[0] = 99

	got := model.Tensors().Items()[0]
	if got.Name != "weight" || got.Shape[0] != 2 {
		t.Fatalf("tensor after mutating result = %#v, want original", got)
	}
}

func TestModelFilesAreCopies(t *testing.T) {
	path := writeMetadataFixture(t, gguftest.KV{"general.architecture": "llama"}, nil)
	model, err := gguf.ReadModel(path, 0)
	if err != nil {
		t.Fatal(err)
	}
	files := model.Files()
	files[0] = "changed"
	if got := model.Files()[0]; got != path {
		t.Fatalf("file after mutating result = %q, want %q", got, path)
	}
}

func TestReadModelChecksDeclaredSplit(t *testing.T) {
	shard := func(i, count, total uint32) string {
		return writeMetadataFixture(t, gguftest.KV{"general.architecture": "qwen4exp", "split.no": i, "split.count": count, "split.tensors.count": total},
			[]*gguftest.Tensor{{Name: fmt.Sprintf("expert.%d", i), Type: gguf.TensorTypeF32, Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))}})
	}
	a, b := shard(0, 2, 2), shard(1, 2, 2)
	f, err := gguf.Open(b)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if f.KeyValue("split.no").Uint() != 1 || f.KeyValue("split.count").Uint() != 2 {
		t.Fatal("lazy GGUF reader did not resolve unqualified split keys")
	}
	if m, err := gguf.ReadModel(a, 1, b); err != nil || m.KV().NumTensors() != 2 {
		t.Fatal("valid split rejected", err)
	}
	for _, paths := range [][]string{{a}, {b, a}, {a, shard(1, 3, 2)}, {a, shard(1, 2, 3)}, {shard(0, 2, 3), shard(1, 2, 3)}} {
		if _, err := gguf.ReadModel(paths[0], 1, paths[1:]...); !errors.Is(err, gguf.ErrUnsupported) {
			t.Errorf("invalid split accepted: %v", err)
		}
	}
}

func TestUnknownPrimaryCannotMaskConflictingGGUFShards(t *testing.T) {
	shard := func(arch string, kind gguf.FileType) string {
		return writeMetadataFixture(t, gguftest.KV{"general.architecture": arch, "general.file_type": uint32(kind)}, nil)
	}
	primary := shard("unknown", gguf.FileTypeUnknown)
	second := shard("qwen4exp", gguf.FileTypeQ4_K_M)
	for _, third := range []string{shard("llama", gguf.FileTypeQ4_K_M), shard("qwen4exp", gguf.FileTypeF16)} {
		if _, err := gguf.ReadModel(primary, 1, second, third); !errors.Is(err, gguf.ErrUnsupported) {
			t.Fatalf("conflicting shards: %v", err)
		}
	}
}

func TestTensorShapeStorageIsIndependent(t *testing.T) {
	var tensors []*gguftest.Tensor
	for i := range 350 {
		tensors = append(tensors, &gguftest.Tensor{Name: fmt.Sprintf("expert.%d", i), Type: gguf.TensorTypeF32, Shape: []uint64{2, 2, 1}, WriterTo: bytes.NewReader(make([]byte, 16))})
	}
	path := writeMetadataFixture(t, gguftest.KV{"general.architecture": "llama"}, tensors)
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	for i, tensor := range f.TensorInfos() {
		if !slices.Equal(tensor.Shape, []uint64{2, 2, 1}) || cap(tensor.Shape) != 3 {
			t.Fatalf("tensor %d: %v cap=%d", i, tensor.Shape, cap(tensor.Shape))
		}
	}
	if err := f.Err(); err != nil {
		t.Fatal(err)
	}
}

func TestReadModelRejectsInconsistentFiles(t *testing.T) {
	primary := writeMetadataFixture(t, gguftest.KV{
		"general.architecture": "llama",
		"general.file_type":    gguf.FileTypeF16,
	}, []*gguftest.Tensor{{
		Name:     "weight",
		Type:     gguf.TensorTypeF32,
		Shape:    []uint64{1},
		WriterTo: bytes.NewReader(make([]byte, 4)),
	}})

	tests := []struct {
		name   string
		kv     gguftest.KV
		tensor *gguftest.Tensor
		want   string
	}{
		{
			name: "architecture",
			kv: gguftest.KV{
				"general.architecture": "mistral",
				"general.file_type":    gguf.FileTypeF16,
			},
			tensor: &gguftest.Tensor{
				Name:     "other",
				Type:     gguf.TensorTypeF32,
				Shape:    []uint64{1},
				WriterTo: bytes.NewReader(make([]byte, 4)),
			},
			want: "architecture",
		},
		{
			name: "file type",
			kv: gguftest.KV{
				"general.architecture": "llama",
				"general.file_type":    gguf.FileTypeQ4_K_M,
			},
			tensor: &gguftest.Tensor{
				Name:     "other",
				Type:     gguf.TensorTypeF32,
				Shape:    []uint64{1},
				WriterTo: bytes.NewReader(make([]byte, 4)),
			},
			want: "file type",
		},
		{
			name: "duplicate tensor",
			kv: gguftest.KV{
				"general.architecture": "llama",
				"general.file_type":    gguf.FileTypeF16,
			},
			tensor: &gguftest.Tensor{
				Name:     "weight",
				Type:     gguf.TensorTypeF32,
				Shape:    []uint64{1},
				WriterTo: bytes.NewReader(make([]byte, 4)),
			},
			want: "duplicate tensor",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			shard := writeMetadataFixture(t, tt.kv, []*gguftest.Tensor{tt.tensor})
			_, err := gguf.ReadModel(primary, 0, shard)
			if !errors.Is(err, gguf.ErrUnsupported) || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("ReadModel() error = %v, want containing %q", err, tt.want)
			}
		})
	}
}
