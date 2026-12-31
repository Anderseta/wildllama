package server

import (
	"context"
	"log/slog"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

func reasoningHistory(pos int) []api.Message {
	msgs := longTruncationHistory()[:98:98]
	msgs[pos].Thinking = strings.Repeat("analysis step ", 8192)
	return msgs
}

func TestPromptReasoningTruncation(t *testing.T) {
	tokens := make([]int, 1<<16)
	for _, tc := range []struct{ renderer, path string }{
		{"qwen3.8", "../model/renderers/testdata/qwen38_chat_template.jinja"},
		{"d3", "../model/renderers/testdata/d3_chat_template.jinja"},
		{"qwen3.5", "testdata/qwen35_chat_template.jinja"},
	} {
		source, err := os.ReadFile(tc.path)
		if err != nil {
			t.Fatal(err)
		}
		m := &Model{Config: testConfigWithRenderer(tc.renderer), metadata: ggufMetadata{KV: map[string]any{
			"general.architecture": "qwen35", "tokenizer.chat_template": string(source),
		}}}
		for _, pos := range []int{2, 46, 96} {
			msgs := reasoningHistory(pos)
			// Include a tool call and its indivisible result.
			if pos < 96 {
				msgs[pos].ToolCalls = []api.ToolCall{{ID: "x", Function: api.ToolCallFunction{Name: "read"}}}
				msgs[pos+1] = api.Message{Role: "tool", ToolCallID: "x", Content: "data"}
			}
			for _, budget := range []int{800, 12000, 200000} {
				opts := &api.Options{Runner: api.Runner{NumCtx: budget}}
				r := &mockRunner{TemplateFn: func(_ context.Context, req llm.ChatRequest) (string, error) {
					return renderPrompt(m, req.Messages, nil, nil)
				}, TokenizeFn: func(_ context.Context, text string) ([]int, error) {
					return tokens[:len(text)/4], nil
				}}
				req := llm.ChatRequest{Messages: msgs}
				linear, _, err := truncateNativeChatMessages(t.Context(), nil, r, opts, &req, true, "", nil)
				if err != nil {
					t.Fatal(err)
				}
				got, _, err := truncateNativeChatMessages(t.Context(), m, r, opts, &req, true, "", nil)
				if err != nil || !reflect.DeepEqual(got, linear) {
					t.Fatalf("%s position=%d budget=%d retained %d messages, want %d, err=%v", tc.renderer, pos, budget, len(got), len(linear), err)
				}
				want, err := renderPrompt(m, linear, nil, nil)
				if err != nil {
					t.Fatal(err)
				}
				text, _, err := chatPrompt(t.Context(), m, promptTokenCounter(r), opts, msgs, nil, nil, true)
				if err != nil || text != want {
					t.Fatalf("%s position=%d budget=%d different rendered text, err=%v", tc.renderer, pos, budget, err)
				}
			}
		}
	}
}

func BenchmarkPromptReasoningHistory(b *testing.B) {
	previous := slog.Default()
	slog.SetDefault(slog.New(slog.DiscardHandler))
	b.Cleanup(func() { slog.SetDefault(previous) })
	for _, tc := range []struct {
		name, renderer string
		pos            int
	}{
		{"early", "qwen3.8", 14},
		{"middle", "qwen3.8", 46},
		{"late", "qwen3.8", 82},
		{"omitted", "qwen3.5", 46},
	} {
		b.Run(tc.name, func(b *testing.B) {
			m := &Model{Config: testConfigWithRenderer(tc.renderer)}
			msgs := reasoningHistory(tc.pos)
			opts := &api.Options{Runner: api.Runner{NumCtx: 2000}}
			if tc.renderer == "qwen3.5" {
				opts.NumCtx = 512 // Still force a search when earlier thinking is omitted.
			}
			var calls, rendered int64
			count := func(_ context.Context, text string) (int, error) {
				calls++
				rendered += int64(len(text))
				return len(text) / 4, nil
			}
			b.ReportAllocs()
			for b.Loop() {
				text, _, err := chatPrompt(b.Context(), m, count, opts, msgs, nil, nil, true)
				if err != nil || text == "" || strings.Contains(text, "analysis step") {
					b.Fatalf("unexpected prompt, err=%v", err)
				}
			}
			b.ReportMetric(float64(calls)/float64(b.N), "counts/op")
			b.ReportMetric(float64(rendered)/float64(b.N), "rendered-B/op")
		})
	}
}
