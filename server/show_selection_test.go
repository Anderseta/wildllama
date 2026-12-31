package server

import (
	"errors"
	"fmt"
	"os"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func showSelectionFixture(t testing.TB, name string, n uint32) {
	t.Helper()
	writeShowManifestVariant(t, name, manifest.RunnerLlamaCPP, manifest.FormatGGUF, model.ConfigV2{ModelFormat: manifest.FormatGGUF}, map[string]any{
		"general.architecture": "qwen35", "qwen35.context_length": n, "tokenizer.chat_template": "{% for message in messages %}{{ message.content }}{% endfor %}",
	})
}

func TestShowSelectionLocalOriginAndReplacement(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const name = "Author/LocalModel:Latest"
	cache := newModelShowCache()
	for _, n := range []uint32{4096, 8192} {
		showSelectionFixture(t, name, n)
		for _, alias := range []string{name, "author/localModel", "huggingface.co/author/localmodel:latest"} {
			response, err := cache.GetLocal(api.ShowRequest{Model: alias})
			if err != nil {
				t.Fatal(err)
			}
			if got := fmt.Sprint(response.ModelInfo["qwen35.context_length"]); got != fmt.Sprint(n) {
				t.Fatalf("%q reports %s, expected %d", alias, got, n)
			}
		}
	}
	if _, err := cache.GetLocal(api.ShowRequest{Model: name, Runner: manifest.RunnerMLX}); !errors.Is(err, manifest.ErrNoCompatibleManifest) {
		t.Fatalf("ignored explicit runner: %v", err)
	}
	if _, err := cache.GetLocal(api.ShowRequest{Model: "author/localmodel:Other"}); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("reused different tag: %v", err)
	}
}

func TestShowSelectionPinsMetadataButDoesNotPublishStaleTag(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	req := api.ShowRequest{Model: "replace-mid-request"}
	showSelectionFixture(t, req.Model, 4096)
	selected, err := selectShowManifest(model.ParseName(req.Model), "")
	if err != nil {
		t.Fatal(err)
	}
	showSelectionFixture(t, req.Model, 8192)
	c := newModelShowCache()
	old, err := c.localResponse(t.Context(), req, selected, cloneShowResponse)
	if err != nil || fmt.Sprint(old.ModelInfo["qwen35.context_length"]) != "4096" {
		t.Fatalf("in-flight lookup resolved a different tag: %v", err)
	}
	if len(c.local) != 0 {
		t.Fatal("published stale entry")
	}
	current, err := c.GetLocal(req)
	if err != nil || fmt.Sprint(current.ModelInfo["qwen35.context_length"]) != "8192" {
		t.Fatalf("next request missed replacement: %v", err)
	}
}

func BenchmarkShowSelection(b *testing.B) {
	b.Setenv("OLLAMA_MODELS", b.TempDir())
	for i := range 13 {
		showSelectionFixture(b, fmt.Sprintf("Author/Model%d:Latest", i), 4096)
	}
	name := model.ParseName("Author/Model0:Latest")
	for _, tc := range []string{"warm", "cold", "missing"} {
		b.Run(tc, func(b *testing.B) {
			c := newModelShowCache()
			req := api.ShowRequest{Model: "author/model0"}
			if _, err := c.GetLocal(req); err != nil {
				b.Fatal(err)
			}
			if tc == "missing" {
				req.Model = "author/not-installed"
			}
			b.ReportAllocs()
			for b.Loop() {
				if tc == "cold" {
					c.invalidateLocal(name)
				}
				resp, err := c.GetLocal(req)
				if tc == "missing" {
					if !errors.Is(err, os.ErrNotExist) {
						b.Fatal(err)
					}
				} else if err != nil || resp.ModelInfo["qwen35.context_length"] == nil {
					b.Fatal(err)
				}
			}
		})
	}
}
