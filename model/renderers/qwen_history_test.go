package renderers

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestQwen3VLDeveloperHistory(t *testing.T) {
	msgs := []api.Message{
		{Role: "system", Content: "one"},
		{Role: "user", Content: "question"},
		{Role: "developer", Content: "two"},
		{Role: "assistant", Content: "answer"},
	}
	for _, name := range []string{"qwen3-vl-instruct", "qwen3-vl-thinking"} {
		got, err := RenderWithRenderer(name, msgs, nil, nil)
		if err != nil || !strings.HasPrefix(got, "<|im_start|>system\none\n\ntwo<|im_end|>\n<|im_start|>user\nquestion<|im_end|>\n") {
			t.Errorf("%s lost instructions: prompt %q, error %v", name, got, err)
		}
	}
}

func TestQwen3VLClosesThinkingBeforeToolCall(t *testing.T) {
	msgs := []api.Message{
		{Role: "user", Content: "question"},
		{Role: "assistant", Thinking: "lookup needed", ToolCalls: []api.ToolCall{
			{Function: api.ToolCallFunction{Name: "lookup"}},
		}},
		{Role: "tool", Content: "found"},
	}
	for _, history := range [][]api.Message{msgs[:2], msgs} {
		got, err := RenderWithRenderer("qwen3-vl-thinking", history, nil, nil)
		if err != nil || !strings.Contains(got, "<think>\nlookup needed\n</think>\n\n<tool_call>") {
			t.Errorf("tool call in unfinished thinking block: prompt %q, error %v", got, err)
		}
	}
}

func TestQwen3CoderAdditionalKeysPreserveNumbersAndOrder(t *testing.T) {
	prop := api.ToolProperty{
		Type:     api.PropertyType{"array"},
		Items:    map[string]any{"type": "integer"},
		Enum:     []any{int64(9007199254740993)},
		Required: []string{"id"},
	}
	const want = "\n<items>{\"type\":\"integer\"}</items>\n<enum>[9007199254740993]</enum>\n<required>[\"id\"]</required>"
	properties := testPropsMap(map[string]api.ToolProperty{"value": prop})
	tools := []api.Tool{{Function: api.ToolFunction{Parameters: api.ToolFunctionParameters{Properties: properties}}}}
	for range 10 {
		prompt, err := (&Qwen3CoderRenderer{}).Render(nil, tools, nil)
		if err != nil {
			t.Fatal(err)
		}
		_, after, _ := strings.Cut(prompt, "<type>array</type>")
		if got, _, ok := strings.Cut(after, "\n</parameter>"); !ok || got != want {
			t.Fatalf("got %q, want %q", got, want)
		}
	}
}

func TestQwenLargeHistoryPreservesContentOrder(t *testing.T) {
	history := func(expand func(string) string) []api.Message {
		return []api.Message{
			{Role: "system", Content: expand("@system@")},
			{Role: "user", Content: expand("@user@")},
			{Role: "assistant", Content: expand("@answer@"), Thinking: expand("@thought@"), ToolCalls: []api.ToolCall{
				{Function: api.ToolCallFunction{Name: "read", Arguments: testArgsOrdered([]orderedArg{{Key: "path", Value: expand("@arg@")}})}},
			}},
			{Role: "tool", Content: expand("@tool@")},
			{Role: "tool", Content: expand("@tool@")},
			{Role: "assistant", Content: expand("@prefill@")},
		}
	}
	short := history(func(s string) string { return s })
	large := history(func(s string) string { return strings.Repeat(s, 300) })
	for _, r := range []Renderer{&Qwen35Renderer{isThinking: true}, newQwen38Renderer(), &Qwen3CoderRenderer{}} {
		reference, err := r.Render(short, nil, nil)
		if err != nil {
			t.Fatal(err)
		}
		for _, marker := range []string{"@system@", "@user@", "@answer@", "@thought@", "@arg@", "@tool@", "@prefill@"} {
			reference = strings.ReplaceAll(reference, marker, strings.Repeat(marker, 300))
		}
		got, err := r.Render(large, nil, nil)
		if err != nil || got != reference {
			t.Fatalf("%T changed large prompt content or delimiters (error %v)", r, err)
		}
	}
}

func TestQwen3CoderIgnoresSystemTurnsInToolGroupsAndPrefill(t *testing.T) {
	r := &Qwen3CoderRenderer{}
	turns := []api.Message{
		{Role: "user", Content: "question"},
		{Role: "tool", Content: "first"},
		{Role: "tool", Content: "second"},
		{Role: "assistant", Content: "prefix"},
	}
	instruction := api.Message{Role: "system", Content: "chosen"}
	want, err := r.Render(append([]api.Message{instruction}, turns...), nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	mixed := []api.Message{{Role: "system"}, turns[0], instruction, turns[1], {Role: "system", Content: "ignored"}, turns[2], turns[3], {Role: "system"}}
	got, err := r.Render(mixed, nil, nil)
	if err != nil || got != want {
		t.Fatalf("interleaved system turns: %v\nwant %q\ngot  %q", err, want, got)
	}
}

func TestQwenConversationLayout(t *testing.T) {
	for _, r := range []Renderer{&Qwen35Renderer{}, newQwen38Renderer(), &Qwen3VLRenderer{}} {
		msgs := []api.Message{{Role: "system", Content: "rules"}}
		var want strings.Builder
		want.WriteString("<|im_start|>system\nrules<|im_end|>\n")
		for range 32 {
			msgs = append(msgs, api.Message{Role: "user", Content: "pergunta"}, api.Message{Role: "assistant", Content: "resposta"})
			want.WriteString("<|im_start|>user\npergunta<|im_end|>\n<|im_start|>assistant\n")
			if q, ok := r.(*Qwen35Renderer); ok && q.alwaysRenderAssistantThinkBlock {
				want.WriteString("<think>\n\n</think>\n\n")
			}
			want.WriteString("resposta<|im_end|>\n")
		}
		msgs = append(msgs, api.Message{Role: "assistant", Content: "prefix"})
		want.WriteString("<|im_start|>assistant\n")
		if q, ok := r.(*Qwen35Renderer); ok && q.alwaysRenderAssistantThinkBlock {
			want.WriteString("<think>\n\n</think>\n\n")
		}
		want.WriteString("prefix")
		if got, err := r.Render(msgs, nil, &api.ThinkValue{Value: false}); err != nil || got != want.String() {
			t.Fatalf("%T: conversation layout changed (err=%v)", r, err)
		}
	}
}

func BenchmarkQwenConversation(b *testing.B) {
	messages := []api.Message{{Role: "system", Content: "Answer in Portuguese."}}
	for range 128 {
		messages = append(messages, api.Message{Role: "user", Content: "Qual é o próximo passo?"},
			api.Message{Role: "assistant", Content: strings.Repeat("Revise os resultados dos testes.\n", 16)})
	}
	for _, model := range []string{"qwen3.5", "qwen3.8", "qwen3-vl-instruct"} {
		b.Run(model, func(b *testing.B) {
			r := rendererForName(model)
			b.ReportAllocs()
			for b.Loop() {
				if _, err := r.Render(messages, nil, nil); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkQwenHistory(b *testing.B) {
	transcript := []api.Message{{Role: "system", Content: "Answer in Portuguese."}}
	toolOutput := strings.Repeat("resultado da ferramenta\n", 512)
	for range 16 {
		transcript = append(transcript,
			api.Message{Role: "user", Content: "Examine o arquivo."},
			api.Message{Role: "tool", Content: toolOutput},
			api.Message{Role: "assistant", Content: "Pronto."},
		)
	}
	for _, model := range []struct {
		name     string
		renderer Renderer
	}{{"Qwen35", &Qwen35Renderer{}}, {"Qwen38", newQwen38Renderer()}, {"Coder", &Qwen3CoderRenderer{}}} {
		for _, history := range []struct {
			name     string
			messages []api.Message
		}{{"Short", transcript[:2]}, {"ToolHistory", transcript}} {
			b.Run(model.name+"/"+history.name, func(b *testing.B) {
				b.ReportAllocs()
				for b.Loop() {
					if _, err := model.renderer.Render(history.messages, nil, nil); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
