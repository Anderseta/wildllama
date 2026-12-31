package server

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/thinking"
	"github.com/ollama/ollama/types/model"
)

func BenchmarkGGUFMetadataCatalog(b *testing.B) {
	dir := b.TempDir()
	tpl, err := os.ReadFile("testdata/qwen35_chat_template.jinja")
	if err != nil {
		b.Fatal(err)
	}
	for _, n := range []int{1, 13} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			files := make([]string, n)
			for i := range files {
				files[i] = filepath.Join(dir, fmt.Sprintf("%d.json", i))
				kv := map[string]any{
					"general.name": fmt.Sprint(i), "general.architecture": "qwen35",
					"tokenizer.chat_template": string(tpl), "qwen35.block_count": 40,
					"qwen35.context_length": 131072, "qwen35.rope.dimension_sections": []int{11, 11, 10},
				}
				buf, err := json.Marshal(ggufMetadata{KV: kv, Omitted: []string{"tokenizer.ggml.tokens"}})
				if err != nil || os.WriteFile(files[i], buf, 0600) != nil {
					b.Fatal("metadata fixture")
				}
			}
			b.ReportAllocs()
			for b.Loop() {
				for _, path := range files {
					m, ok := loadGGUFMetadata(path)
					if !ok || m.Int("context_length") != 131072 || len(m.String("tokenizer.chat_template")) != len(tpl) {
						b.Fatal("metadata mismatch")
					}
				}
			}
		})
	}
}

func BenchmarkThinkingRotation(b *testing.B) {
	tpl, err := os.ReadFile("../model/renderers/testdata/qwen38_chat_template.jinja")
	if err != nil {
		b.Fatal(err)
	}
	dir := b.TempDir()
	for _, n := range []int{1, 13} {
		sources, paths := make([]string, n), make([]string, n)
		for i := range sources {
			sources[i] = string(tpl) + strings.Repeat(" ", i)
			paths[i] = filepath.Join(dir, fmt.Sprintf("%d.json", i))
			saveThinkingProbe(paths[i], &model.Thinking{Values: []any{false, "high"}, Default: "high"})
		}
		b.Run(fmt.Sprintf("template-%d", n), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				for _, source := range sources {
					if !thinking.TemplateControls(source).Supports("xhigh") {
						b.Fatal("missing controls")
					}
				}
			}
		})
		b.Run(fmt.Sprintf("probe-%d", n), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				for _, path := range paths {
					if controls, ok := loadThinkingProbe(path); !ok || !controls.Supports("high") {
						b.Fatal("missing cached probe")
					}
				}
			}
		})
	}
}
