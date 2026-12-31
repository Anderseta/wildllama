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

func TestTensorViewsReadOnly(t *testing.T) {
	tensors := []*gguftest.Tensor{
		{Name: "blk.0.vector", Type: gguf.TensorTypeF32, Shape: []uint64{4}, WriterTo: bytes.NewReader(make([]byte, 16))},
		{Name: "blk.1.matrix", Type: gguf.TensorTypeF16, Shape: []uint64{4, 3, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 24))},
		{Name: "blk.2.bank", Type: gguf.TensorTypeF16, Shape: []uint64{4, 3, 2}, WriterTo: bytes.NewReader(make([]byte, 48))},
	}
	path := writeMetadataFixture(t, gguftest.KV{"general.architecture": "llama"}, tensors)
	m, err := gguf.ReadFileMetadata(path, 1)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range m.TensorViews() {
		v.Type = gguf.TensorTypeF16
		break
	}
	want := [][2]uint64{{}, {4, 3}, {}}
	i := 0
	for name, v := range m.TensorViews() {
		shape := v.MatrixShape()
		if name != tensors[i].Name || v.Type != tensors[i].Type || shape != want[i] {
			t.Fatalf("descriptor %s: type=%v, matrix=%v", name, v.Type, shape)
		}
		i++
	}
	if i != len(want) {
		t.Fatalf("visited %d tensors", i)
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

func BenchmarkPackedExpertLayers(b *testing.B) {
	var tensors []*gguftest.Tensor
	for layer := range 64 {
		for _, suffix := range []string{
			"attn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_norm",
			"ffn_gate_inp", "ffn_up_exps", "ffn_down_exps", "ffn_gate_exps", "ffn_up_shexp",
		} {
			shape := []uint64{2, 2}
			if strings.HasSuffix(suffix, "_exps") {
				shape = append(shape, 2)
			}
			tensors = append(tensors, &gguftest.Tensor{
				Name: fmt.Sprintf("blk.%d.%s.weight", layer, suffix), Type: gguf.TensorTypeF32,
				Shape: shape, WriterTo: bytes.NewReader(make([]byte, 4<<len(shape))),
			})
		}
	}
	path := writeMetadataFixture(b, gguftest.KV{
		"general.architecture": "qwen4exp", "qwen4exp.expert_count": uint32(2),
		"qwen4exp.block_count": uint32(64), "qwen4exp.expert_used_count": uint32(1),
	}, tensors)
	b.ReportAllocs()
	for b.Loop() {
		m, err := gguf.ReadFileMetadata(path, 1)
		if err != nil || m.NumTensors() != len(tensors) {
			b.Fatal(err)
		}
	}
}

func BenchmarkCheckedExpertIndex(b *testing.B) {
	path := expertShardFixture(b, 1, 4096)[0]
	b.ReportAllocs()
	for b.Loop() {
		f, err := gguf.Open(path)
		if err != nil {
			b.Fatal(err)
		}
		if _, err := f.CheckedTensorDataOffset(); err != nil {
			b.Fatal(err)
		}
		if !f.HasTensor("blk.004095.ffn_down_exps.weight") || f.HasTensor("missing") {
			b.Fatal("incorrect expert lookup")
		}
		if err := f.Close(); err != nil {
			b.Fatal(err)
		}
	}
}

func TestCheckedIndexLookupAndTruncation(t *testing.T) {
	const count = 1025
	path := expertShardFixture(t, 1, count)[0]
	f, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	offset, err := f.CheckedTensorDataOffset()
	if err != nil {
		t.Fatal(err)
	}
	for i := range count {
		name := fmt.Sprintf("blk.%06d.ffn_down_exps.weight", i)
		got := f.TensorInfo(name)
		if got.Name != name || got.Offset != uint64(i*32) || f.HasTensor(name+".extra") {
			t.Fatalf("lookup %s: %+v", name, got)
		}
	}
	if err := os.Truncate(path, offset+count*32-1); err != nil {
		t.Fatal(err)
	}
	if _, _, err := f.TensorReader("blk.000000.ffn_down_exps.weight"); !errors.Is(err, gguf.ErrUnsupported) {
		t.Fatalf("read from a truncated table: %v", err)
	}
}

func TestCheckedIndexDuplicateAndFirstLookup(t *testing.T) {
	const count = 257
	tensors := make([]*gguftest.Tensor, count)
	for i := range tensors {
		tensors[i] = &gguftest.Tensor{Name: fmt.Sprintf("blk.%03d.weight", i),
			Type: gguf.TensorTypeF32, Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4))}
	}
	tensors[count-1].Name = tensors[0].Name
	path := writeMetadataFixture(t, gguftest.KV{"general.architecture": "llama"}, tensors)
	if _, err := gguf.ReadFileMetadata(path, 1); !errors.Is(err, gguf.ErrUnsupported) || !strings.Contains(err.Error(), "duplicate tensor") {
		t.Fatalf("metadata accepted a duplicate name: %v", err)
	}
	for _, partial := range []bool{false, true} {
		f, err := gguf.Open(path)
		if err != nil {
			t.Fatal(err)
		}
		defer f.Close()
		if partial && (!f.HasTensor(tensors[128].Name) || !f.HasTensor(tensors[0].Name)) {
			t.Fatal("missing partial index entry")
		}
		if _, err := f.CheckedTensorDataOffset(); !errors.Is(err, gguf.ErrUnsupported) || !strings.Contains(err.Error(), "duplicate tensor") {
			t.Fatalf("partial=%t: duplicate name: %v", partial, err)
		}
		if got := f.TensorInfo(tensors[0].Name); got.Name != tensors[0].Name || got.Offset != 0 {
			t.Fatalf("partial=%t: lost first occurrence: %+v", partial, got)
		}
	}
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

func BenchmarkMoELayerDimensions(b *testing.B) {
	path := writeMetadataFixture(b, gguftest.KV{
		"general.architecture": "qwen4exp", "qwen4exp.expert_count": uint32(256),
		"qwen4exp.block_count": uint32(40), "qwen4exp.context_length": uint32(65536),
		"qwen4exp.embedding_length": uint32(2048),
	}, nil)
	m, err := gguf.ReadFileMetadata(path, 1)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if m.ExpertCount() != 256 || m.BlockCount() != 40 || m.ContextLength() != 65536 || m.EmbeddingLength() != 2048 {
			b.Fatal("incorrect model dimensions")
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

func expertShardFixture(t testing.TB, shards, perShard int) []string {
	t.Helper()
	paths := make([]string, shards)
	for part := range paths {
		tensors := make([]*gguftest.Tensor, perShard)
		for i := range tensors {
			idx := part*perShard + i
			tensors[i] = &gguftest.Tensor{
				Name: fmt.Sprintf("blk.%06d.ffn_down_exps.weight", idx), Type: gguf.TensorTypeF32,
				Shape: []uint64{2, 2, 2}, WriterTo: bytes.NewReader(make([]byte, 32)),
			}
		}
		paths[part] = writeMetadataFixture(t, gguftest.KV{
			"general.architecture": "qwen4exp", "qwen4exp.expert_count": uint32(2),
			"split.no": uint16(part), "split.count": uint16(shards), "split.tensors.count": int32(shards * perShard),
		}, tensors)
	}
	return paths
}

func BenchmarkReadExpertShards(b *testing.B) {
	const parts, count = 8, 512
	paths := expertShardFixture(b, parts, count)
	b.ReportAllocs()
	for b.Loop() {
		m, err := gguf.ReadModel(paths[0], 1, paths[1:]...)
		if err != nil || m.KV().NumTensors() != parts*count {
			b.Fatal(err)
		}
	}
}

func BenchmarkReadWideExpertShards(b *testing.B) {
	const parts, layers, experts = 4, 32, 192
	const count = layers / parts * experts * 3
	var paths [parts]string
	for part := range paths {
		tensors := make([]*gguftest.Tensor, count)
		for i := range tensors {
			idx := part*count + i
			projection := []string{"up", "gate", "down"}[i%3]
			tensors[i] = &gguftest.Tensor{
				Name: fmt.Sprintf("blk.%d.ffn_%s.%d.weight", idx/(3*experts), projection, idx/3%experts),
				Type: gguf.TensorTypeF32, Shape: []uint64{2, 4}, WriterTo: bytes.NewReader(make([]byte, 32)),
			}
		}
		paths[part] = writeMetadataFixture(b, gguftest.KV{
			"general.architecture": "qwen4exp", "qwen4exp.expert_count": uint32(experts),
			"split.no": uint16(part), "split.count": uint16(parts), "split.tensors.count": int32(parts * count),
		}, tensors)
	}
	b.ReportAllocs()
	for b.Loop() {
		m, err := gguf.ReadModel(paths[0], 1, paths[1:]...)
		if err != nil || m.KV().NumTensors() != parts*count || m.Tensors().Size() != parts*count*32 {
			b.Fatal(err)
		}
	}
}

func TestReadUnevenShardsWithoutTotal(t *testing.T) {
	const parts = 4
	part := func(index, count int) string {
		tensors := make([]*gguftest.Tensor, count)
		for i := range tensors {
			tensors[i] = &gguftest.Tensor{
				Name: fmt.Sprintf("blk.%d.proj.%03d.weight", index, i), Type: gguf.TensorTypeF32,
				Shape: []uint64{1}, WriterTo: bytes.NewReader(make([]byte, 4)),
			}
		}
		return writeMetadataFixture(t, gguftest.KV{
			"general.architecture": "llama", "split.no": uint16(index), "split.count": uint16(parts),
		}, tensors)
	}
	first, empty, wide, last := part(0, 128), part(1, 0), part(2, 513), part(3, 1)
	m, err := gguf.ReadModel(first, 1, empty, wide, last)
	if err != nil {
		t.Fatal(err)
	}
	const count = 128 + 513 + 1
	if m.Tensors().Len() != count || m.Tensors().Size() != count*4 || m.KV().ParameterCount() != count {
		t.Fatal("missing descriptors after table growth")
	}
	for _, items := range [][]gguf.TensorInfo{m.KV().TensorInfos(), m.Tensors().Items()} {
		if len(items) != count || items[127].Name != "blk.0.proj.127.weight" ||
			items[128].Name != "blk.2.proj.000.weight" || items[128].Offset != 0 ||
			items[count-2].Offset != 512*32 || items[count-1].Name != "blk.3.proj.000.weight" || items[count-1].Offset != 0 {
			t.Fatal("incorrect shard order or local offsets after table growth")
		}
	}
}

func BenchmarkExpertTable(b *testing.B) {
	for _, count := range []int{2048, 8192} {
		path := expertShardFixture(b, 1, count)[0]
		b.Run(fmt.Sprintf("open/%d", count), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				f, err := gguf.Open(path)
				if err != nil {
					b.Fatal(err)
				}
				_, err = f.CheckedTensorDataOffset()
				if closeErr := f.Close(); err != nil || closeErr != nil || f.NumTensors() != count {
					b.Fatal(err, closeErr)
				}
			}
		})
		b.Run(fmt.Sprintf("metadata/%d", count), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				m, err := gguf.ReadFileMetadata(path, 1)
				if err != nil || m.NumTensors() != count {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestReadExpertShardsPreservesDescriptors(t *testing.T) {
	const parts, count = 3, 347
	paths := expertShardFixture(t, parts, count)
	m, err := gguf.ReadModel(paths[0], 1, paths[1:]...)
	if err != nil {
		t.Fatal(err)
	}
	if m.Tensors().Len() != parts*count || m.Tensors().Size() != parts*count*32 {
		t.Fatalf("got %d tensors, %d bytes", m.Tensors().Len(), m.Tensors().Size())
	}
	for _, items := range [][]gguf.TensorInfo{m.KV().TensorInfos("blk."), m.Tensors().Items("blk.")} {
		if len(items) != parts*count {
			t.Fatalf("got %d matching descriptors", len(items))
		}
		for i, item := range items {
			if item.Name != fmt.Sprintf("blk.%06d.ffn_down_exps.weight", i) || item.Offset != uint64(i%count)*32 ||
				!slices.Equal(item.Shape, []uint64{2, 2, 2}) || cap(item.Shape) != 3 {
				t.Fatalf("tensor %d changed: %+v", i, item)
			}
			item.Shape[0] = 0
		}
	}
	if m.Tensors().Size("blk.") != parts*count*32 {
		t.Fatal("prefix snapshots changed the model")
	}
}

func TestReadExpertShardsBeyondReservation(t *testing.T) {
	const count = 4097
	paths := expertShardFixture(t, 2, count)
	m, err := gguf.ReadModel(paths[0], 1, paths[1:]...)
	if err != nil {
		t.Fatal(err)
	}
	last := m.Tensors().Items("blk.008193.")
	if m.Tensors().Len() != 2*count || len(last) != 1 || last[0].Offset != (count-1)*32 ||
		!m.Tensors().Has("blk.000000.ffn_down_exps.weight") {
		t.Fatal("large shard did not retain both descriptor tables")
	}
}

func TestShardNamesAcrossTableGrowth(t *testing.T) {
	// Omit the total so the middle shard forces the descriptor table to grow.
	part := func(index, first, count int) string {
		tensors := make([]*gguftest.Tensor, count)
		for i := range tensors {
			tensors[i] = &gguftest.Tensor{
				Name: fmt.Sprintf("blk.%05d.attn_q.weight", first+i),
				Type: gguf.TensorTypeF32, Shape: []uint64{1},
			}
		}
		return writeMetadataFixture(t, gguftest.KV{
			"general.architecture": "llama", "split.no": uint16(index), "split.count": uint16(3),
		}, tensors)
	}
	first := part(0, 0, 128)
	middle := part(1, 128, 257)
	if m, err := gguf.ReadModel(first, 1, middle, part(2, 385, 1)); err != nil || m.Tensors().Len() != 386 {
		t.Fatalf("unique names after growth: %v", err)
	}
	// A duplicate at local position zero must still match either earlier file.
	for _, duplicate := range []int{0, 127, 128, 384} {
		_, err := gguf.ReadModel(first, 1, middle, part(2, duplicate, 1))
		want := fmt.Sprintf("duplicate tensor \"blk.%05d.attn_q.weight\"", duplicate)
		if !errors.Is(err, gguf.ErrUnsupported) || !strings.Contains(err.Error(), want) {
			t.Fatalf("duplicate %d after growth: %v", duplicate, err)
		}
	}
}

func BenchmarkExpertPrefix(b *testing.B) {
	paths := expertShardFixture(b, 1, 2048)
	m, err := gguf.ReadModel(paths[0], 1)
	if err != nil {
		b.Fatal(err)
	}
	for _, prefix := range []string{"blk.000", "blk.000017.", "v."} {
		b.Run(prefix, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				m.KV().TensorInfos(prefix)
			}
		})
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
		"feed_forward_length", "expert_feed_forward_length",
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
		"expert_group_count", "expert_group_used_count", "expert_shared_count", "expert_shared_feed_forward_length",
		"expert_latent_length", "ssm.time_step_rank", "attention.indexer.head_count", "hyper_connection.low_rank",
		"ple.heads_per_ngram", "embedding_length_per_layer_input",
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

func TestExpertGroupLayout(t *testing.T) {
	missing := writeMetadataFixture(t, gguftest.KV{
		"general.architecture": "nemochonk", "nemochonk.expert_count": uint32(8), "nemochonk.expert_group_count": uint32(4),
	}, nil)
	if _, err := gguf.ReadModel(missing, 1); !errors.Is(err, gguf.ErrUnsupported) || !strings.Contains(err.Error(), "expert_group_used_count") {
		t.Fatalf("accepted missing active group count: %v", err)
	}
	for _, tc := range []struct {
		groups, used uint32
		valid        bool
	}{
		{0, 0, true}, {1, 1, true}, {4, 2, true},
		{3, 1, false}, {8, 2, false}, {4, 0, false}, {4, 4, false},
	} {
		base := gguftest.KV{
			"general.architecture": "nemochonk", "nemochonk.expert_count": uint32(8),
			"nemochonk.expert_group_count": tc.groups, "nemochonk.expert_group_used_count": tc.used,
		}
		single := writeMetadataFixture(t, base, nil)
		delete(base, "nemochonk.expert_group_count")
		base["split.count"], base["split.no"] = uint16(2), uint16(0)
		first := writeMetadataFixture(t, base, nil)
		second := writeMetadataFixture(t, gguftest.KV{
			"general.architecture": "nemochonk", "split.count": uint16(2), "split.no": uint16(1),
			"nemochonk.expert_group_count": tc.groups,
		}, nil)
		for _, files := range [][]string{{single}, {first, second}} {
			_, err := gguf.ReadModel(files[0], 1, files[1:]...)
			if tc.valid && err != nil || !tc.valid && (!errors.Is(err, gguf.ErrUnsupported) || !strings.Contains(err.Error(), "expert_group")) {
				t.Fatalf("%d parts, %d groups, %d used: %v", len(files), tc.groups, tc.used, err)
			}
		}
	}
}

func TestPackedExpertsWithTrailingCounts(t *testing.T) {
	first := writeMetadataFixture(t, gguftest.KV{
		"general.architecture": "nemochonk", "split.count": uint16(2), "split.no": uint16(0),
	}, []*gguftest.Tensor{{Name: "blk.1.ffn_up_exps.weight", Type: gguf.TensorTypeF32, Shape: []uint64{2, 4, 8}}})
	for _, tc := range []struct {
		count, groups, used uint32
		problem             string
	}{
		{8, 4, 2, ""}, {8, 4, 0, "expert_group_used_count"}, {16, 4, 2, "expert_count"},
	} {
		kv := gguftest.KV{"general.architecture": "nemochonk", "split.count": uint16(2), "split.no": uint16(1),
			"nemochonk.expert_count": tc.count, "nemochonk.expert_group_count": tc.groups}
		if tc.used > 0 {
			kv["nemochonk.expert_group_used_count"] = tc.used
		}
		_, err := gguf.ReadModel(first, 1, writeMetadataFixture(t, kv, nil))
		if tc.problem == "" && err != nil || tc.problem != "" && (!errors.Is(err, gguf.ErrUnsupported) || !strings.Contains(err.Error(), tc.problem)) {
			t.Fatalf("late declaration %+v: %v", tc, err)
		}
	}
}

func TestPackedExpertLimits(t *testing.T) {
	for _, tc := range []struct {
		arch, kind   string
		count, width uint64
		valid        bool
	}{
		{"qwen4exp", "model", 8, 7, false}, // fused gate and up must split evenly
		{"qwen4exp", "model", 6, 8, false}, // all projections must agree with the declaration
		{"qwen4exp", "adapter", 6, 8, true},
		{"custom", "model", 6, 8, true},
		{"nemotron_h_moe", "model", 2, 8, false}, // cannot route four experts into a bank of two
		{"nemotron_h_moe", "model", 6, 8, true},
	} {
		kv := gguftest.KV{"general.architecture": tc.arch, "general.type": tc.kind,
			tc.arch + ".expert_count": uint32(8), tc.arch + ".expert_used_count": uint32(4)}
		path := writeMetadataFixture(t, kv, []*gguftest.Tensor{
			{Name: "blk.0.ffn_gate_up_exps.weight", Type: gguf.TensorTypeF32, Shape: []uint64{2, tc.width, tc.count}},
			{Name: "blk.1.ffn_down_exps.weight", Type: gguf.TensorTypeF32, Shape: []uint64{6, 2, 8}},
		})
		_, err := gguf.ReadModel(path, 1)
		if tc.valid && err != nil || !tc.valid && (!errors.Is(err, gguf.ErrUnsupported) || !strings.Contains(err.Error(), "blk.0.")) {
			t.Fatalf("layout %+v: %v", tc, err)
		}
	}
}

func TestPackedExpertsAcrossFiles(t *testing.T) {
	tensor := func(name string, dims ...uint64) *gguftest.Tensor {
		return &gguftest.Tensor{Name: name, Type: gguf.TensorTypeF32, Shape: dims}
	}
	for _, tc := range []struct {
		name, arch string
		down       []uint64
		valid      bool
	}{
		{"fused", "qwen4exp", []uint64{4, 2, 8}, true},
		{"wrong expert count", "qwen4exp", []uint64{4, 2, 7}, false},
		{"wrong width", "qwen4exp", []uint64{8, 2, 8}, false},
		{"wrong embedding", "qwen4exp", []uint64{4, 3, 8}, false},
		{"projection uses latent width", "nemochonk", []uint64{4, 2, 8}, true},
		{"pruned layer", "nemotron_h_moe", []uint64{4, 2, 6}, true},
		{"pruned router mismatch", "nemotron_h_moe", []uint64{4, 2, 5}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			kv := gguftest.KV{"general.architecture": tc.arch, tc.arch + ".expert_count": uint32(8)}
			count := uint64(8)
			if tc.arch == "nemotron_h_moe" {
				count = 6
			}
			up := []*gguftest.Tensor{tensor("blk.3.ffn_gate_inp.weight", 3, count)}
			if tc.arch == "qwen4exp" {
				up = append(up, tensor("blk.3.ffn_gate_up_exps.weight", 2, 8, count))
			} else {
				up = append(up, tensor("blk.3.ffn_up_exps.weight", 2, 4, count))
			}
			down := []*gguftest.Tensor{tensor("blk.3.ffn_down_exps.weight", tc.down...)}
			single := writeMetadataFixture(t, kv, append(up, down...))
			kv["split.count"], kv["split.no"] = uint16(2), uint16(0)
			first := writeMetadataFixture(t, kv, up)
			last := writeMetadataFixture(t, gguftest.KV{"general.architecture": tc.arch, "split.count": uint16(2), "split.no": uint16(1)}, down)
			for _, files := range [][]string{{single}, {first, last}} {
				_, err := gguf.ReadModel(files[0], 1, files[1:]...)
				if tc.valid && err != nil || !tc.valid && (!errors.Is(err, gguf.ErrUnsupported) || !strings.Contains(err.Error(), "blk.3.")) {
					t.Fatalf("%d parts: %v", len(files), err)
				}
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
