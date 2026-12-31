package server

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func TestGGUFMetadataReuseSnapshots(t *testing.T) {
	path := filepath.Join(t.TempDir(), "metadata.json")
	data := []byte(`{"kv":{"name":"first","layers":[{"n":9007199254740993}],"template":"` + strings.Repeat("a", 1024) + `"},"omitted":["tokens"]}`)
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	m, ok := loadGGUFMetadata(path)
	if !ok {
		t.Fatal("uncached metadata missing")
	}
	delete(m.KV, "name")
	m.KV["layers"].([]any)[0].(map[string]any)["n"] = 0
	m.Omitted[0] = "changed"
	again, ok := loadGGUFMetadata(path)
	want, err := decodeGGUFMetadata(data)
	if err != nil || !ok || !reflect.DeepEqual(again, want) || again.KV["layers"].([]any)[0].(map[string]any)["n"] != json.Number("9007199254740993") {
		t.Fatal("mutable alias or precision loss")
	}
	if err := os.WriteFile(path, bytes.Replace(data, []byte("first"), []byte("other"), 1), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(path, info.ModTime(), info.ModTime()); err != nil {
		t.Fatal(err)
	}
	if next, ok := loadGGUFMetadata(path); !ok || next.KV["name"] != "other" {
		t.Fatal("stale metadata after same-size replacement")
	}
	if err := os.WriteFile(path, append(data, '!'), 0600); err != nil {
		t.Fatal(err)
	}
	if _, ok := loadGGUFMetadata(path); ok {
		t.Fatal("corrupt metadata accepted after warm hit")
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if _, ok := loadGGUFMetadata(path); ok {
		t.Fatal("deleted metadata returned from cache")
	}
}

func TestGGUFMetadataReuseBounded(t *testing.T) {
	var cache ggufMetadataCache
	for i := range 96 {
		n := []int{2048, 80000, ggufMetadataBudget/8 + 1}[i/32]
		data := []byte(fmt.Sprintf(`{"kv":{"id":%d,"tpl":"%s"}}`, i, strings.Repeat("z", n)))
		before := cache.used
		md, err := cache.decode(data)
		if err != nil || md.KV["id"] != json.Number(fmt.Sprint(i)) || len(md.KV["tpl"].(string)) != n {
			t.Fatalf("entry %d not complete: %v", i, err)
		}
		if len(cache.items) > len(cache.queue) || cache.used <= 0 || cache.used > ggufMetadataBudget || (n > ggufMetadataBudget/8 && cache.used != before) {
			t.Fatalf("cache budget, entry %d: %d bytes", i, cache.used)
		}
	}
}

func TestGGUFMetadataReuseConcurrent(t *testing.T) {
	var cache ggufMetadataCache
	data := []byte(`{"kv":{"tpl":"` + strings.Repeat("a", 2048) + `"}}`)
	for i := range 10 {
		t.Run(fmt.Sprint(i), func(t *testing.T) {
			t.Parallel()
			for range 12 {
				m, err := cache.decode(data)
				if err != nil || m.KV["tpl"] == nil {
					t.Fatal("shared map was changed")
				}
				delete(m.KV, "tpl")
			}
		})
	}
}
