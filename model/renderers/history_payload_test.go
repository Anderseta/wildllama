package renderers

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestQwenCoderSimpleSchemaMatchesGeneric(t *testing.T) {
	render := func(required []string, items any) string {
		props := api.NewToolPropertiesMap()
		props.Set("file", api.ToolProperty{Type: api.PropertyType{"string", "null"}, Description: "é, <x>&", Items: items})
		tool := api.Tool{Type: "function", Function: api.ToolFunction{Name: "read",
			Parameters: api.ToolFunctionParameters{Type: "object", Properties: props, Required: required, Items: items},
		}}
		got, err := (&Qwen3CoderRenderer{}).Render([]api.Message{{Role: "user", Content: "ok"}}, []api.Tool{tool}, nil)
		if err != nil {
			t.Fatal(err)
		}
		return got
	}
	for _, required := range [][]string{nil, {}, {"file", "a\nb", "<&>\"ç"}} {
		// Null keys require the generic path but are skipped in its output.
		if got, want := render(required, nil), render(required, json.RawMessage("null")); got != want {
			t.Fatalf("different prompt for required %q\n%s\nwant\n%s", required, got, want)
		}
	}
}

func TestSpacedPromptWriterMatchesToolEncoding(t *testing.T) {
	data := []any{map[string]any{"a,b:c": "olá \"x\", &, <é>, \\\":,,\n", "n": []any{"end\\", 0.2, nil}}, "hello"}
	for _, html := range []bool{false, true} {
		var buf bytes.Buffer
		enc := json.NewEncoder(&buf)
		enc.SetEscapeHTML(html)
		if err := enc.Encode(data); err != nil {
			t.Fatal(err)
		}
		want := string(AddJSONSpaces(bytes.TrimSuffix(buf.Bytes(), []byte("\n"))))
		for step := 1; step <= buf.Len(); step++ {
			var sb promptBuilder
			w := spacedPromptWriter{dst: &sb}
			for pos := 0; pos < buf.Len(); pos += step {
				w.Write(buf.Bytes()[pos:min(pos+step, buf.Len())])
			}
			if got := sb.String(); got != want {
				t.Fatalf("escape=%t step=%d got %q want %q", html, step, got, want)
			}
		}
	}
}

func TestLargeToolHistoryMatchesInlineLayout(t *testing.T) {
	for _, renderer := range []Renderer{
		&Qwen3VLRenderer{isThinking: true, useImgTags: true},
		&Gemma4Renderer{useImgTags: true},
		&Gemma4Renderer{useImgTags: true, contentBeforeToolCalls: true},
	} {
		render := func(count int) string {
			text := func(tag string) string { return strings.Repeat(tag, count) }
			msgs := []api.Message{
				{Role: "system", Content: text("@system@")},
				{Role: "user", Content: "  " + text("@query@") + "  "},
				{Role: "assistant", Content: text("@answer@"), Thinking: text("@thinking@"), ToolCalls: []api.ToolCall{{ID: "x", Function: api.ToolCallFunction{Name: "read"}}}},
				{Role: "tool", ToolCallID: "x", Content: "\n" + text("@result@") + "[img]\n", Images: []api.ImageData{{1}}},
				{Role: "tool", ToolName: "other", Content: text("@other@")},
				{Role: "assistant", Content: text("@prefix@")},
			}
			got, err := renderer.Render(msgs, nil, &api.ThinkValue{Value: true})
			if err != nil {
				t.Fatal(err)
			}
			return got
		}
		want := render(1)
		for _, tag := range []string{"@system@", "@query@", "@answer@", "@thinking@", "@result@", "@other@", "@prefix@"} {
			want = strings.ReplaceAll(want, tag, strings.Repeat(tag, 256))
		}
		if got := render(256); got != want {
			t.Fatalf("%T changed the layout for long messages", renderer)
		}
	}
}

func BenchmarkToolHistoryPayload(b *testing.B) {
	var messages []api.Message
	for i := range 16 {
		id := fmt.Sprint(i)
		messages = append(messages, api.Message{Role: "user", Content: "Leia o arquivo."},
			api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{ID: id, Function: api.ToolCallFunction{Name: "read"}}}},
			api.Message{Role: "tool", ToolCallID: id, Content: strings.Repeat("resultado da ferramenta\n", 512)},
			api.Message{Role: "assistant", Content: strings.Repeat("resposta\n", 384)})
	}
	tools := make([]api.Tool, 32)
	for i := range tools {
		properties := api.NewToolPropertiesMap()
		for j := range 8 {
			properties.Set(fmt.Sprintf("arg%d", j), api.ToolProperty{Type: api.PropertyType{"string"}, Description: "Informe um caminho de arquivo."})
		}
		tools[i] = api.Tool{Type: "function", Function: api.ToolFunction{Name: fmt.Sprintf("fs.read%d", i), Description: "Inspecione o arquivo.", Parameters: api.ToolFunctionParameters{Type: "object", Properties: properties, Required: []string{"arg1", "arg2"}}}}
	}
	for _, tc := range []struct {
		name string
		r    Renderer
		ms   []api.Message
		ts   []api.Tool
	}{
		{"Gemma4", &Gemma4Renderer{}, messages, nil},
		{"Qwen3VL", &Qwen3VLRenderer{}, messages, nil},
		{"CoderTools", &Qwen3CoderRenderer{}, messages[:1], tools},
		{"Qwen38Tools", newQwen38Renderer(), messages[:1], tools},
		{"GlimmerTools", &GlimmerRenderer{currentDate: "2026-01-01"}, messages[:1], tools},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, err := tc.r.Render(tc.ms, tc.ts, nil); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
