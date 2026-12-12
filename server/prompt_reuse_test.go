package server

import (
	"context"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/template"
)

type promptRenderProbe struct{ calls *int }

func (p promptRenderProbe) MarshalJSON() ([]byte, error) {
	*p.calls++
	return []byte(`"tracked"`), nil
}

func TestChatPromptCountsNumberedImageTagsBeforeChoosingHistory(t *testing.T) {
	tmpl, err := template.Parse(`{{range .Messages}}{{.Content}};{{end}}`)
	if err != nil {
		t.Fatal(err)
	}
	model := &Model{Template: tmpl, ProjectorPaths: []string{"vision"}}
	msgs := []api.Message{
		{Role: "user", Content: "old"},
		{Role: "assistant", Content: "ok"},
		{Role: "user", Content: "see [img]", Images: []api.ImageData{[]byte("new")}},
	}
	const want = "ok;see [img-0];"
	var counted string
	count := func(_ context.Context, p string) (int, error) {
		counted = p
		return len(p), nil
	}
	// The full unnumbered prompt fits, but the actual numbered input does not.
	opts := &api.Options{Runner: api.Runner{NumCtx: 768 + len("old;ok;see [img];")}}
	got, media, err := chatPrompt(t.Context(), model, count, opts, msgs, nil, nil, true)
	if err != nil || got != want || counted != got || len(media) != 1 || media[0].ID != 0 || string(media[0].Data) != "new" {
		t.Fatalf("submitted %q, counted %q, media %v, error %v", got, counted, media, err)
	}
	if msgs[2].Content != "see [img]" {
		t.Fatalf("numbering modified the original history: %q", msgs[2].Content)
	}
}

func TestChatPromptReusesExactlyCountedText(t *testing.T) {
	tmpl, err := template.Parse(`{{range .Messages}}{{.Role}}:{{.Content}}{{json .ToolCalls}};{{end}}`)
	if err != nil {
		t.Fatal(err)
	}
	for _, truncate := range []bool{true, false} {
		calls := 0
		args := api.NewToolCallFunctionArguments()
		args.Set("probe", promptRenderProbe{calls: &calls})
		messages := []api.Message{
			{Role: "assistant", ToolCalls: []api.ToolCall{{Function: api.ToolCallFunction{Name: "lookup", Arguments: args}}}},
			{Role: "user", Content: "continue"},
		}
		var counted string
		count := func(_ context.Context, text string) (int, error) { counted = text; return 1, nil }
		prompt, media, err := chatPrompt(t.Context(), &Model{Template: tmpl}, count, &api.Options{Runner: api.Runner{NumCtx: 4096}}, messages, nil, nil, truncate)
		if err != nil || len(media) != 0 || calls != 1 {
			t.Fatalf("truncate=%v renders=%d media=%d error=%v", truncate, calls, len(media), err)
		}
		if truncate && prompt != counted {
			t.Fatal("the submitted prompt differs from the text whose tokens were counted")
		}
	}
}

func BenchmarkChatPromptPreparedText(b *testing.B) {
	benchmarkChatPromptText(b, false)
}

func BenchmarkChatPromptAlternatingText(b *testing.B) {
	benchmarkChatPromptText(b, true)
}

func benchmarkChatPromptText(b *testing.B, alternating bool) {
	tmpl, err := template.Parse(`{{json .Tools}}{{range .Messages}}{{.Role}}:{{.Content}};{{end}}`)
	if err != nil {
		b.Fatal(err)
	}
	m := &Model{Template: tmpl}
	messages := make([]api.Message, 128)
	for i := range messages {
		messages[i] = api.Message{Role: "user", Content: strings.Repeat("texto código ação contexto; ", 32)}
		if alternating && i%2 != 0 {
			messages[i].Role = "assistant"
		}
	}
	opts := &api.Options{Runner: api.Runner{NumCtx: 65536}}
	count := func(context.Context, string) (int, error) { return 1, nil }
	b.ReportAllocs()
	for b.Loop() {
		prompt, _, err := chatPrompt(b.Context(), m, count, opts, messages, nil, nil, true)
		if err != nil || prompt == "" {
			b.Fatalf("prompt preparation failed: %v", err)
		}
	}
}
