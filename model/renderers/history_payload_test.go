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
		// Explicit JSON nulls and omitted fields have identical output.
		if got, want := render(required, nil), render(required, json.RawMessage("null")); got != want {
			t.Fatalf("different prompt for required %q\n%s\nwant\n%s", required, got, want)
		}
	}
}

func TestQwenCoderNestedSchema(t *testing.T) {
	nested := api.NewToolPropertiesMap()
	nested.Set("z", api.ToolProperty{Type: api.PropertyType{"string"}, Description: "a<&b"})
	nested.Set("a", api.ToolProperty{Type: api.PropertyType{"integer"}})
	prop := api.ToolProperty{
		AnyOf:       []api.ToolProperty{{Type: api.PropertyType{"object"}}, {Type: api.PropertyType{"null"}}},
		Description: "value <&>",
		Items:       json.RawMessage("\"<item>\\n\""),
		Enum:        []any{json.Number("9007199254740993"), nil},
		Properties:  nested, Required: []string{"a", "z"},
	}
	props := api.NewToolPropertiesMap()
	props.Set("data", prop)
	params := api.ToolFunctionParameters{
		Properties: props, Required: []string{"data"},
		Defs: map[string]any{"value": nested}, Items: "name & path",
	}
	tools := []api.Tool{{Function: api.ToolFunction{Parameters: params}}}
	prompt, err := (&Qwen3CoderRenderer{}).Render(nil, tools, nil)
	if err != nil {
		t.Fatal(err)
	}
	const object = `{"z":{"type":"string","description":"a\u003c\u0026b"},"a":{"type":"integer"}}`
	want := "<parameters>\n<parameter>\n<name>data</name>\n<description>value <&></description>" +
		"\n<anyOf>[{\"type\":\"object\"},{\"type\":\"null\"}]</anyOf>" +
		"\n<items><item>\n</items>\n<enum>[9007199254740993,null]</enum>" +
		"\n<properties>" + object + "</properties>\n<required>[\"a\",\"z\"]</required>\n</parameter>" +
		"\n<$defs>{\"value\":" + object + "}</$defs>\n<items>name & path</items>" +
		"\n<required>[\"data\"]</required>\n</parameters>"
	if !strings.Contains(prompt, want) {
		t.Fatalf("missing ordered schema %q in %q", want, prompt)
	}
}

func TestQwenCoderUnencodableSchema(t *testing.T) {
	props := api.NewToolPropertiesMap()
	props.Set("bad", api.ToolProperty{Items: "omit", Enum: []any{make(chan int)}, Required: []string{"x"}})
	props.Set("good", api.ToolProperty{Enum: []any{"keep"}})
	params := api.ToolFunctionParameters{Properties: props, Defs: "omit", Required: []string{"good"}}
	tools := []api.Tool{{Function: api.ToolFunction{Parameters: params}}}
	prompt, err := (&Qwen3CoderRenderer{}).Render(nil, tools, nil)
	want := "<parameters>\n<parameter>\n<name>bad</name>\n</parameter>" +
		"\n<parameter>\n<name>good</name>\n<enum>[\"keep\"]</enum>\n</parameter>\n</parameters>"
	if err != nil || !strings.Contains(prompt, want) {
		t.Fatalf("unexpected schema for invalid enum: %q, %v", prompt, err)
	}
}

func BenchmarkQwen3CoderToolSchemas(b *testing.B) {
	for _, kind := range []string{"enum", "nested"} {
		b.Run(kind, func(b *testing.B) {
			tools := make([]api.Tool, 32)
			for i := range tools {
				props := api.NewToolPropertiesMap()
				for j := range 8 {
					prop := api.ToolProperty{
						Type: api.PropertyType{"string"}, Description: "Choose a supported file format.",
						Enum: []any{"csv", "json", "xml"},
					}
					if kind == "nested" {
						prop = api.ToolProperty{
							Type: api.PropertyType{"object"}, Description: "File settings.",
							Properties: testPropsMap(map[string]api.ToolProperty{"format": prop}),
							Required:   []string{"format"},
						}
					}
					props.Set(fmt.Sprintf("arg%d", j), prop)
				}
				tools[i].Function = api.ToolFunction{Name: fmt.Sprintf("tool%d", i),
					Parameters: api.ToolFunctionParameters{Type: "object", Properties: props, Required: []string{"arg1"}}}
			}
			r := &Qwen3CoderRenderer{}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := r.Render(nil, tools, nil); err != nil {
					b.Fatal(err)
				}
			}
		})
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
		&CogitoRenderer{isThinking: true},
		&DeepSeek3Renderer{IsThinking: true},
		&LFM2Renderer{IsThinking: true, useImgTags: true},
		&Qwen3VLRenderer{isThinking: true, useImgTags: true},
		&Gemma4Renderer{useImgTags: true},
		&Gemma4Renderer{useImgTags: true, contentBeforeToolCalls: true},
		&GLM47Renderer{},
		&GlmOcrRenderer{useImgTags: true},
		&LagunaRenderer{},
		&LagunaV8Renderer{},
		&Nemotron3NanoRenderer{},
		&Nemotron3NanoRenderer{v35: true, imageLabels: true},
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

func TestToolSchemaLinesPreserveMissingEntries(t *testing.T) {
	tools := []api.Tool{
		{Type: "function", Function: api.ToolFunction{Name: "first", Description: "olá, \"a:b\" <&> \\"}},
		{Type: "function", Items: make(chan int)},
		{Type: "function", Function: api.ToolFunction{Name: "last", Parameters: api.ToolFunctionParameters{Required: []string{"a", "b"}}}},
	}
	for _, name := range []string{"glm-4.7", "glm-ocr", "laguna", "poolside-v1"} {
		keepBlank := strings.HasPrefix(name, "glm")
		tag := "available_tools"
		if keepBlank {
			tag = "tools"
		}
		want := "<" + tag + ">\n"
		for _, tool := range tools {
			data, err := marshalWithSpaces(tool)
			if err == nil || keepBlank {
				want += string(data) + "\n"
			}
		}
		want += "</" + tag + ">"
		got, err := RenderWithRenderer(name, nil, tools, nil)
		if err != nil || !strings.Contains(got, want) {
			t.Fatalf("%s: missing schema block %q in %q (%v)", name, want, got, err)
		}
	}
}

func TestNemotronHistoricalReasoningBoundaries(t *testing.T) {
	for _, name := range []string{"nemotron-3-nano", "nemotron-3.5-nano", "nemotron-3.5-super"} {
		for _, tc := range []struct{ content, want string }{
			{"  answer  ", "  answer"},
			{"prefix</think>first</think> last  ", " last"},
		} {
			messages := []api.Message{
				{Role: "assistant", Thinking: "old</think><think>notes", Content: tc.content},
				{Role: "user", Content: "new query"},
				{Role: "assistant", Thinking: "current", Content: "final"},
			}
			want := tc.want
			if name == "nemotron-3-nano" && !strings.Contains(tc.content, "</think>") {
				want = "\n" + want
			}
			got, err := RenderWithRenderer(name, messages, nil, nil)
			if err != nil || !strings.Contains(got, "<think></think>"+want+"<|im_end|>") ||
				strings.Contains(got, "notes") || !strings.Contains(got, "current") {
				t.Fatalf("%s: historical reasoning changed in %q (%v)", name, got, err)
			}
		}
	}
}

func BenchmarkSegmentedToolHistory(b *testing.B) {
	var msgs []api.Message
	for range 16 {
		args := testArgsOrdered([]orderedArg{{Key: "patch", Value: strings.Repeat("if a < b { return x }\n", 128)}})
		msgs = append(msgs,
			api.Message{Role: "user", Content: "Revise as mudanças."},
			api.Message{Role: "assistant", Thinking: strings.Repeat("Consider the implementation.\n", 256),
				ToolCalls: []api.ToolCall{{Function: api.ToolCallFunction{Name: "verify", Arguments: args}}}},
			api.Message{Role: "tool", Content: strings.Repeat("resultado da ferramenta\n", 256)},
			api.Message{Role: "assistant", Content: "Pronto."})
	}
	for _, name := range []string{"glm-4.7", "glm-ocr", "laguna", "poolside-v1", "nemotron-3-nano", "nemotron-3.5-super"} {
		b.Run(name, func(b *testing.B) {
			r := rendererForName(name)
			think := &api.ThinkValue{Value: true}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := r.Render(msgs, nil, think); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestCombinedSystemToolPrompts(t *testing.T) {
	system := strings.Repeat("instruções\n", 512)
	messages := []api.Message{{Role: "system", Content: system}}
	tools := []api.Tool{
		{Type: "function", Function: api.ToolFunction{Name: "read", Description: "ç, <&> \"a:b\" \\"}},
		{Type: "function", Items: make(chan int)}, // unencodable, keep the original empty entry
		{Type: "function", Function: api.ToolFunction{Name: "save", Parameters: api.ToolFunctionParameters{Required: []string{"x", "y"}}}},
	}

	var blocks, schemas []string
	for _, tool := range tools {
		data, _ := json.MarshalIndent(tool, "", "    ")
		blocks = append(blocks, "```json\n"+string(data)+"\n```\n")
		var buf bytes.Buffer
		enc := json.NewEncoder(&buf)
		enc.SetEscapeHTML(false)
		_ = enc.Encode(lfm2ToolSchema(tool))
		schemas = append(schemas, string(AddJSONSpaces(bytes.TrimSuffix(buf.Bytes(), []byte("\n")))))
	}
	got, err := (&CogitoRenderer{isThinking: true}).Render(messages, tools, &api.ThinkValue{Value: true})
	want := "\n\n" + system + "\n\n\nYou have the following functions available:\n" + strings.Join(blocks, "") + "<｜Assistant｜><think>\n"
	if err != nil || !strings.HasSuffix(got, want) {
		t.Fatalf("Cogito combined system and tool layout changed (error %v)", err)
	}
	got, err = (&LFM2Renderer{}).Render(messages, tools, nil)
	want = "<|startoftext|><|im_start|>system\n" + system + "\nList of tools: <|tool_list_start|>[" + strings.Join(schemas, ", ") + "]<|tool_list_end|><|im_end|>\n<|im_start|>assistant\n"
	if err != nil || got != want {
		t.Fatalf("LFM2 combined system and tool layout changed (error %v)", err)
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
		{"Cogito", &CogitoRenderer{}, messages, nil},
		{"DeepSeek31", &DeepSeek3Renderer{}, messages, nil},
		{"LFM2", &LFM2Renderer{}, messages, nil},
		{"CogitoTools", &CogitoRenderer{}, messages[:1], tools},
		{"LFM2Tools", &LFM2Renderer{}, messages[:1], tools},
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
