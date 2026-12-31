package gguf_test

import (
	"bytes"
	"fmt"
	"os"
	"sync"
	"testing"

	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
)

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
	md, err := cache.ReadFileMetadata(b, 0)
	if err != nil || len(md.TensorInfos("new")) != 1 {
		t.Fatalf("stale physical shard: %v", err)
	}
	m, err := cache.ReadModel(a, 0, b)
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
	for range 24 {
		wg.Go(func() {
			m, err := cache.ReadModel(path, 0)
			if err != nil {
				t.Error(err)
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
