package gguf_test

import (
	"bytes"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
)

// Draft identification reads up to one element, then launch uses the
// scheduler's default. The vocabulary is omitted in both views.
func BenchmarkBlobCacheDraftCatalog(b *testing.B) {
	const count = 8
	tensors := make([]*gguftest.Tensor, 2048)
	for i := range tensors {
		tensors[i] = &gguftest.Tensor{Name: fmt.Sprintf("blk.%d.attn_q.weight", i),
			Type: gguf.TensorTypeF32, Shape: []uint64{2, 2}, WriterTo: bytes.NewReader(make([]byte, 16))}
	}
	path := writeMetadataFixture(b, gguftest.KV{
		"general.architecture": "dflash", "tokenizer.ggml.tokens": make([]string, 4096),
	}, tensors)
	data, err := os.ReadFile(path)
	if err != nil {
		b.Fatal(err)
	}
	dir := b.TempDir()
	var paths [count]string
	for i := range paths {
		paths[i] = filepath.Join(dir, fmt.Sprintf("draft-%d.gguf", i))
		if err := os.WriteFile(paths[i], data, 0600); err != nil {
			b.Fatal(err)
		}
	}
	for _, limit := range []int{1, 1024} {
		b.Run(fmt.Sprintf("secondLimit=%d", limit), func(b *testing.B) {
			var cache gguf.BlobCache
			read := func(path string) {
				for _, size := range []int{1, limit} {
					m, err := cache.ReadModel(path, size)
					if err != nil || m.Tensors().Len() != len(tensors) {
						b.Fatal(err)
					}
				}
			}
			for _, path := range paths {
				read(path)
			}
			b.ReportAllocs()
			i := 0
			for b.Loop() {
				read(paths[i%count])
				i++
			}
		})
	}
}

// Compare two requests to the active model interleaved with a pass over
// other model headers. Cover slot pressure and byte pressure separately.
func BenchmarkBlobCacheCatalogScan(b *testing.B) {
	for _, tc := range []struct {
		name            string
		others, tensors int
	}{
		{"fits", 4, 32}, {"slots", 36, 32}, {"bytes", 12, 1792},
	} {
		b.Run(tc.name, func(b *testing.B) {
			active := expertShardFixture(b, 1, 8192)[0]
			src, err := os.ReadFile(expertShardFixture(b, 1, tc.tensors)[0])
			if err != nil {
				b.Fatal(err)
			}
			dir := b.TempDir()
			paths := make([]string, tc.others)
			for i := range paths {
				paths[i] = filepath.Join(dir, fmt.Sprintf("part-%d.gguf", i))
				if err := os.WriteFile(paths[i], src, 0600); err != nil {
					b.Fatal(err)
				}
			}
			var cache gguf.BlobCache
			load := func(p string, expected int) {
				m, err := cache.ReadModel(p, 1)
				if err != nil || m.Tensors().Len() != expected {
					b.Fatal("unexpected header", err)
				}
			}
			cycle := func() {
				load(active, 8192)
				load(active, 8192)
				for _, p := range paths {
					load(p, tc.tensors)
				}
			}
			cycle()
			b.ReportAllocs()
			for b.Loop() {
				cycle()
			}
		})
	}
}

func TestBlobCacheArrayLimitRanges(t *testing.T) {
	path := writeMetadataFixture(t, gguftest.KV{
		"general.architecture":          "qwen4exp",
		"qwen4exp.attention.head_count": []uint32{8, 4, 16},
		"tokenizer.ggml.tokens":         []string{"a", "b", "c", "d", "e"},
	}, nil)
	var cache gguf.BlobCache
	for _, limit := range []int{1, 2, 4, 3, 5, 1024, 3, 1, 5} {
		m, err := cache.ReadModel(path, limit)
		if err != nil {
			t.Fatal(err)
		}
		kv := m.KV()
		heads, h := kv.KeyValue("attention.head_count").Any().([]uint32)
		tokens, v := kv.KeyValue("tokenizer.ggml.tokens").Any().([]string)
		if h != (limit >= 3) || v != (limit >= 5) || kv.HeadCountMax() != 16 ||
			h && heads[0] != 8 || v && tokens[0] != "a" {
			t.Fatalf("limit %d returned the wrong view: %v", limit, kv.Values())
		}
		clear(heads)
		clear(tokens)
		clear(kv.Values())
	}
}

func BenchmarkBlobCacheWorkingSet(b *testing.B) {
	for _, size := range [][2]int{{1, 1024}, {13, 1024}, {1, 4096}} {
		b.Run(fmt.Sprintf("models=%d/tensors=%d", size[0], size[1]), func(b *testing.B) {
			paths := make([]string, size[0])
			var cache gguf.BlobCache
			for i := range paths {
				paths[i] = expertShardFixture(b, 1, size[1])[0]
				if _, err := cache.ReadModel(paths[i], 1); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportAllocs()
			n := 0
			for b.Loop() {
				m, err := cache.ReadModel(paths[n], 1)
				if err != nil || m.Tensors().Len() != size[1] {
					b.Fatal(err)
				}
				n = (n + 1) % len(paths)
			}
		})
	}
}

func TestBlobCacheShardIdentity(t *testing.T) {
	var cache gguf.BlobCache
	shard := func(i uint16, name string) string {
		return writeMetadataFixture(t, gguftest.KV{
			"general.architecture": "qwen4exp", "split.count": uint16(2), "split.no": i,
			"split.tensors.count": int32(2),
		}, []*gguftest.Tensor{{Name: name, Shape: []uint64{1}, Type: gguf.TensorTypeF32, WriterTo: bytes.NewReader(make([]byte, 4))}})
	}
	a, b := shard(0, "one"), shard(1, "two")
	for _, path := range []string{a, b} {
		md, err := cache.ReadFileMetadata(path, 0)
		if err != nil || md.NumTensors() != 1 || md.Has("general.parameter_count") {
			t.Fatalf("physical shard: %v", err)
		}
		if _, err := cache.ReadModel(path, 0); err == nil {
			t.Fatal("physical header accepted as a complete model")
		}
	}
	for _, limit := range []int{0, 1024} {
		m, err := cache.ReadModel(a, limit, b)
		if err != nil || !m.Tensors().HasPrefix("two") {
			t.Fatal("missing second part", err)
		}
	}
	if _, err := cache.ReadModel(a, 0); err == nil {
		t.Fatal("cached a partial model")
	}
	if _, err := cache.ReadModel(b, 0, a); err == nil {
		t.Fatal("cached a permuted model")
	}
	old, err := os.Stat(b)
	if err != nil {
		t.Fatal(err)
	}
	replacement := shard(1, "new")
	if err := os.Chtimes(replacement, old.ModTime(), old.ModTime()); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(replacement, b); err != nil {
		t.Fatal(err)
	}
	md, err := cache.ReadFileMetadata(b, 1)
	if err != nil || len(md.TensorInfos("new")) != 1 {
		t.Fatalf("stale physical shard: %v", err)
	}
	m, err := cache.ReadModel(a, 1, b)
	if err != nil || !m.Tensors().HasPrefix("new") {
		t.Fatal("reused same-size replacement", err)
	}
	if err := os.Truncate(b, 16); err != nil {
		t.Fatal(err)
	}
	if _, err := cache.ReadFileMetadata(b, 0); err == nil {
		t.Fatal("header survived truncation")
	}
	if _, err := cache.ReadModel(a, 0, b); err == nil {
		t.Fatal("accepted truncated shard")
	}
	if err := os.Remove(b); err != nil {
		t.Fatal(err)
	}
	if _, err := cache.ReadModel(a, 0, b); err == nil {
		t.Fatal("accepted missing shard")
	}
}

func TestBlobCacheImportArrayIsolation(t *testing.T) {
	var cache gguf.BlobCache
	path := writeMetadataFixture(t, gguftest.KV{
		"general.architecture": "qwen4exp", "qwen4exp.expert_count": uint32(16),
		"qwen4exp.expert_used_count": []uint32{4, 8},
	}, nil)
	var wg sync.WaitGroup
	for range 12 {
		wg.Go(func() {
			m, err := cache.ReadFileMetadata(path, 0)
			if err != nil {
				t.Error(err)
				return
			}
			routes := m.KeyValue("expert_used_count").Any().([]uint32)
			if routes[0] != 4 {
				t.Error("importers shared mutable routes")
			}
			routes[0] = 1
		})
	}
	wg.Wait()
	m, err := cache.ReadFileMetadata(path, 1)
	if err != nil || len(m.OmittedKeys()) != 1 {
		t.Fatalf("import ignored array limit: %v", err)
	}
}

func TestBlobCacheConcurrentReaders(t *testing.T) {
	var cache gguf.BlobCache
	path := writeMetadataFixture(t, gguftest.KV{
		"general.architecture": "qwen4exp", "qwen4exp.expert_used_count": []uint32{4, 8},
		"tokenizer.ggml.tokens": []string{"one", "two"},
	}, nil)
	var wg sync.WaitGroup
	for i := range 24 {
		wg.Go(func() {
			limit := []int{1, 2, 1024}[i%3]
			m, err := cache.ReadModel(path, limit)
			if err != nil {
				t.Error(err)
				return
			}
			if limit == 1 {
				if len(m.KV().OmittedKeys()) != 2 {
					t.Error("concurrent lookup ignored the smaller array limit")
				}
				return
			}
			used := m.KV().KeyValue("expert_used_count").Any().([]uint32)
			tokens := m.KV().Values()["tokenizer.ggml.tokens"].([]string)
			if used[0] != 4 || tokens[0] != "one" {
				t.Error("mutated a shared header")
			}
			used[0], tokens[0] = 0, "changed"
		})
	}
	wg.Wait()
	for _, limit := range []int{1, -1, 0} {
		m, err := cache.ReadModel(path, limit)
		if err != nil {
			t.Fatal(err)
		}
		if limit == 1 {
			if len(m.KV().OmittedKeys()) != 2 {
				t.Fatal("array limit ignored")
			}
		} else if n, ok := m.KV().KeyValue("expert_used_count").LayerUint(0, 2); !ok || n != 4 {
			t.Fatal("wrong array data", limit, n)
		}
	}
}
