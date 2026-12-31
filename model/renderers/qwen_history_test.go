package renderers

import (
	"encoding/json"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestQwenInstructionPrefix(t *testing.T) {
	system, developer := strings.Repeat("ação ", 512), strings.Repeat("texto ", 256)
	history := []api.Message{
		{Role: "user", Content: "question [img]", Images: []api.ImageData{{1}}},
		{Role: "assistant", Thinking: "plan", ToolCalls: []api.ToolCall{{Function: api.ToolCallFunction{Name: "read"}}}},
		{Role: "tool", Content: "one"}, {Role: "tool", Content: "two"},
		{Role: "assistant", Content: "prefix"},
	}
	tools := []api.Tool{{Type: "function", Function: api.ToolFunction{Name: "read"}}}
	for _, tc := range []struct {
		prefix []api.Message
		want   string
	}{
		{[]api.Message{{Role: "developer", Content: " \t"}}, ""},
		{[]api.Message{{Role: "developer", Content: " hi \n"}}, "hi"},
		{[]api.Message{{Role: "system", Content: system}, {Role: "developer", Content: "\u3000"}, {Role: "developer", Content: developer}},
			strings.TrimSpace(system) + "\n\n" + strings.TrimSpace(developer)},
	} {
		for _, n := range []int{0, 1, 4, 5} {
			msgs := slices.Concat(tc.prefix, history[:n])
			saved := slices.Clone(msgs)
			want := append([]api.Message{{Role: "system", Content: tc.want}}, history[:n]...)
			normalized, err := NormalizeQwenInstructionMessages(msgs)
			if err != nil || !reflect.DeepEqual(normalized, want) {
				t.Fatalf("normalized history differs (%v)", err)
			}
			if n > 0 {
				normalized[1].Content = "independent"
			}
			for _, name := range []string{"qwen3.5", "qwen3.8", "qwen3-vl-thinking", "qwen3-vl-instruct", "ornith"} {
				for _, catalog := range [][]api.Tool{nil, tools} {
					r := rendererForName(name)
					canonical, wantErr := r.Render(want, catalog, nil)
					got, err := r.Render(msgs, catalog, nil)
					if got != canonical || !reflect.DeepEqual(err, wantErr) {
						t.Fatalf("%s with %d turns, %d tools: prompt or error changed (%v, want %v)", name, n, len(catalog), err, wantErr)
					}
				}
			}
			if !reflect.DeepEqual(msgs, saved) {
				t.Fatal("caller history changed")
			}
		}
	}
}

func BenchmarkQwenInstructionPrefix(b *testing.B) {
	var history []api.Message
	for range 128 {
		history = append(history, api.Message{Role: "user", Content: "What is next?"},
			api.Message{Role: "assistant", Content: "Confirm the results of the latest test."})
	}
	for _, tc := range []struct {
		name          string
		prefix, turns []api.Message
	}{
		{"turns", []api.Message{{Role: "developer", Content: "Reply in Portuguese."}}, history},
		{"instructions", []api.Message{{Role: "system", Content: strings.Repeat("Project guidance. ", 2048)},
			{Role: "developer", Content: strings.Repeat("Convenções do projeto. ", 2048)}}, history[:1]},
	} {
		msgs := slices.Concat(tc.prefix, tc.turns)
		for _, name := range []string{"qwen3.5", "qwen3.8", "qwen3-vl-thinking"} {
			b.Run(name+"/"+tc.name, func(b *testing.B) {
				r := rendererForName(name)
				b.ReportAllocs()
				for b.Loop() {
					if _, err := r.Render(msgs, nil, nil); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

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

func TestQwenXMLToolHistory(t *testing.T) {
	var fn api.ToolCallFunction
	fn.Name = "dispatch"
	fn.Arguments.Set("body", strings.Repeat("a", promptSpanThreshold))
	fn.Arguments.Set("flag", true)
	fn.Arguments.Set("count", 3)
	fn.Arguments.Set("score", 1.25e-7)
	fn.Arguments.Set("seed", json.Number("18446744073709551616"))
	fn.Arguments.Set("payload", []any{nil, "a&b", map[string]any{"k": "<ok>"}})
	fn.Arguments.Set("empty", nil)
	want := "<tool_call>\n<function=dispatch>\n" +
		"<parameter=body>\n" + strings.Repeat("a", promptSpanThreshold) + "\n</parameter>\n" +
		"<parameter=flag>\ntrue\n</parameter>\n" +
		"<parameter=count>\n3\n</parameter>\n" +
		"<parameter=score>\n1.25e-07\n</parameter>\n" +
		"<parameter=seed>\n18446744073709551616\n</parameter>\n" +
		"<parameter=payload>\n[null,\"a\\u0026b\",{\"k\":\"\\u003cok\\u003e\"}]\n</parameter>\n" +
		"<parameter=empty>\nnull\n</parameter>\n</function>\n</tool_call>"
	messages := []api.Message{
		{Role: "user", Content: "go"},
		{Role: "assistant", Content: "calling", ToolCalls: []api.ToolCall{
			{Function: fn}, {Function: api.ToolCallFunction{Name: "next"}},
		}},
		{Role: "tool", Content: "done"},
	}
	for _, model := range []string{"qwen3.5", "qwen3.8", "qwen3-coder"} {
		got, err := rendererForName(model).Render(messages, nil, nil)
		if err != nil || !strings.Contains(got, "calling\n\n"+want+"\n<tool_call>\n<function=next>\n</function>\n</tool_call><|im_end|>") {
			t.Errorf("%s: unexpected calls in %q, err = %v", model, got, err)
		}
	}
}

func BenchmarkQwenToolCalls(b *testing.B) {
	for _, nested := range []bool{false, true} {
		name := "Scalar"
		var fn api.ToolCallFunction
		fn.Name = "search_project_files"
		fn.Arguments.Set("pattern", "context.WithCancel")
		fn.Arguments.Set("recursive", true)
		fn.Arguments.Set("limit", float64(50))
		if nested {
			name = "Structured"
			fn.Arguments.Set("filters", map[string]any{"extensions": []string{"go", "py"}, "ignored": false})
		}
		messages := []api.Message{{Role: "system", Content: "Help with code."}, {Role: "user", Content: "Search the project."}}
		for range 128 {
			messages = append(messages,
				api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{Function: fn}}},
				api.Message{Role: "tool", Content: "No matches."},
			)
		}
		for _, model := range []string{"qwen3.5", "qwen3.8", "qwen3-coder", "qwen3-vl-instruct"} {
			b.Run(model+"/"+name, func(b *testing.B) {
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
}
