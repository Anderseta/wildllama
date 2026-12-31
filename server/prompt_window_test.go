package server

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"reflect"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

// Exercise the real renderer and native history selection, using a fixed
// byte-count tokenizer so the exact cut can also be computed independently.
type windowSizingRunner struct {
	mockRunner
	model *Model
	calls int
}

func (r *windowSizingRunner) ApplyChatTemplateWithTokenCount(_ context.Context, req llm.ChatRequest) (string, int, error) {
	r.calls++
	p, err := renderPrompt(r.model, req.Messages, req.Tools, req.Think)
	return p, len(p), err
}

func windowHistory(t testing.TB, rounds int, tools, media bool) (*Model, []api.Message) {
	t.Helper()
	source, err := os.ReadFile("testdata/qwen35_chat_template.jinja")
	if err != nil {
		t.Fatal(err)
	}
	m := &Model{Config: testConfigWithRenderer("qwen3.5"), metadata: ggufMetadata{KV: map[string]any{
		"general.architecture": "qwen35", "tokenizer.chat_template": string(source),
	}}}
	msgs := []api.Message{{Role: "system", Content: "Instructions"}}
	for i := range rounds {
		id := fmt.Sprintf("id-%d", i)
		msgs = append(msgs, api.Message{Role: "user", Content: "Read " + id})
		body := strings.Repeat("file contents\n", 100+i%7)
		if tools {
			msgs = append(msgs, api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{ID: id, Function: api.ToolCallFunction{Name: "read"}}}},
				api.Message{Role: "tool", ToolCallID: id, ToolName: "read", Content: body})
		} else {
			msgs = append(msgs, api.Message{Role: "assistant", Content: body})
		}
	}
	msgs = append(msgs, api.Message{Role: "user", Content: "Continue"})
	if media {
		m.ProjectorPaths = []string{"fixture"}
		msgs[len(msgs)-1].Images = []api.ImageData{[]byte("fixture")}
	}
	return m, msgs
}

func TestNativeWindowMatchesEveryLinearBoundary(t *testing.T) {
	for _, tc := range []struct{ tools, media bool }{{}, {true, false}, {false, true}, {true, true}} {
		m, msgs := windowHistory(t, 11, tc.tools, tc.media)
		r := &windowSizingRunner{model: m}
		req := &llm.ChatRequest{Messages: msgs}
		opts := &api.Options{}
		media, err := estimateChatMedia(t.Context(), m, msgs, false, opts)
		if err != nil {
			t.Fatal(err)
		}
		// The unreviewed template follows the original linear search but
		// the runner and projector are identical for both candidates.
		slow := *m
		slow.metadata = ggufMetadata{KV: map[string]any{"general.architecture": "qwen35", "tokenizer.chat_template": "custom"}}
		maxCalls := 0
		for i, legal := range promptTruncationStarts(msgs) {
			if !legal {
				continue
			}
			p, err := renderPrompt(m, promptMessagesFrom(msgs, i), nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			for _, offset := range []int{-1, 0, 1} {
				opts.NumCtx = len(p) + media.at(i) + offset
				want, _, err := truncateNativeChatMessages(t.Context(), &slow, r, opts, req, true, "", nil)
				if err != nil {
					t.Fatal(err)
				}
				r.calls = 0
				got, _, err := truncateNativeChatMessages(t.Context(), m, r, opts, req, true, "", nil)
				if err != nil || !reflect.DeepEqual(got, want) {
					t.Fatalf("case=%+v start=%d delta=%d got=%d want=%d err=%v", tc, i, offset, len(got), len(want), err)
				}
				maxCalls = max(maxCalls, r.calls)
			}
		}
		if maxCalls > 9 {
			t.Fatalf("too many sizing calls for %+v: %d", tc, maxCalls)
		}
	}
}

type variableMediaCost struct {
	windowSizingRunner
}

func (r *variableMediaCost) ChatMediaTokenCount(_ context.Context, req llm.ChatRequest) (int, error) {
	if len(req.Messages) == 19 {
		return 1, nil
	}
	return 100000, nil
}

func TestNativeWindowCustomMediaCounterKeepsFirstFit(t *testing.T) {
	m, msgs := windowHistory(t, 24, false, true)
	r := &variableMediaCost{windowSizingRunner{model: m}}
	opts := &api.Options{Runner: api.Runner{NumCtx: 50000}}
	got, _, err := truncateNativeChatMessages(t.Context(), m, r, opts, &llm.ChatRequest{Messages: msgs}, true, "", nil)
	if err != nil || len(got) != 19 {
		t.Fatalf("got=%d err=%v", len(got), err)
	}
}

func TestReviewedSourceCacheChecksArchitectureAndTemplate(t *testing.T) {
	m, _ := windowHistory(t, 8, false, false)
	source := strings.ReplaceAll(m.metadata.String("tokenizer.chat_template"), "\r\n", "\n")
	if !knownHistorySource(source, "qwen35") || !knownHistorySource(strings.ReplaceAll(source, "\n", "\r\n"), "qwen35") {
		t.Fatal("reviewed source not recognized")
	}
	if knownHistorySource(source, "nemochonk") || knownHistorySource(source+" ", "qwen35") {
		t.Fatal("incorrect family or changed source reached the fast path")
	}
}

func BenchmarkNativeWindowSizing(b *testing.B) {
	previous := slog.Default()
	slog.SetDefault(slog.New(slog.DiscardHandler))
	b.Cleanup(func() { slog.SetDefault(previous) })
	for _, tc := range []struct {
		name         string
		rounds, cut  int
		tools, media bool
	}{
		{"short", 13, 21, false, false},
		{"tool-groups", 12, 28, true, false},
		{"latest-image", 48, 81, false, true},
		{"one-cut", 13, 2, false, false},
	} {
		b.Run(tc.name, func(b *testing.B) {
			m, msgs := windowHistory(b, tc.rounds, tc.tools, tc.media)
			r := &windowSizingRunner{model: m}
			want := promptMessagesFrom(msgs, tc.cut)
			p, err := renderPrompt(m, want, nil, nil)
			if err != nil {
				b.Fatal(err)
			}
			opts := &api.Options{}
			media, err := estimateChatMedia(b.Context(), m, msgs, false, opts)
			if err != nil {
				b.Fatal(err)
			}
			opts.NumCtx = len(p) + media.at(tc.cut)
			req := &llm.ChatRequest{Messages: msgs}
			var got []api.Message
			b.ReportAllocs()
			for b.Loop() {
				got, _, err = truncateNativeChatMessages(b.Context(), m, r, opts, req, true, "", nil)
				if err != nil {
					b.Fatal(err)
				}
			}
			if !reflect.DeepEqual(got, want) {
				b.Fatalf("got %d messages, want %d", len(got), len(want))
			}
			b.ReportMetric(float64(r.calls)/float64(b.N), "probes/op")
		})
	}
}
