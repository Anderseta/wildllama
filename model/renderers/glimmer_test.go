package renderers

import (
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestGlimmerRenderImages(t *testing.T) {
	tests := []struct {
		name        string
		renderTags  bool
		messages    []api.Message
		wantContent string
	}{
		{
			name: "reference patch token",
			messages: []api.Message{{
				Role:    "user",
				Content: "Describe.",
				Images:  []api.ImageData{{1}},
			}},
			wantContent: "<|start|>user<|message|><|patch|>Describe.<|eot|>",
		},
		{
			name:       "runner tags across turns",
			renderTags: true,
			messages: []api.Message{
				{Role: "user", Content: "First.", Images: []api.ImageData{{1}}},
				{Role: "assistant", Content: "Done."},
				{Role: "user", Content: "Compare.", Images: []api.ImageData{{2}, {3}}},
			},
			wantContent: "<|start|>user<|message|>[img-0] First.<|eot|>" +
				"<|start|>assistant to=user<|message|>Done.<|eot|>" +
				"<|start|>user<|message|>[img-1][img-2] Compare.<|eot|>",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := (&GlimmerRenderer{useImgTags: tt.renderTags}).Render(tt.messages, nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(got, tt.wantContent) {
				t.Fatalf("rendered prompt missing image content:\ngot:  %q\nwant: %q", got, tt.wantContent)
			}
		})
	}
}

func TestGlimmerRenderATEMValues(t *testing.T) {
	arguments := api.NewToolCallFunctionArguments()
	arguments.Set("text", "keep  spaces")
	arguments.Set("count", 3)
	arguments.Set("enabled", true)
	arguments.Set("fallback", nil)
	arguments.Set("items", []any{"one", "two"})
	arguments.Set("config", map[string]any{"mode": "fast"})

	got, err := (&GlimmerRenderer{}).Render([]api.Message{
		{Role: "user", Content: "Run it."},
		{Role: "assistant", ToolCalls: []api.ToolCall{{
			Function: api.ToolCallFunction{Name: "tools.run", Arguments: arguments},
		}}},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}

	want := `<atem:function_calls>
<atem:invoke name="tools.run">
<atem:parameter name="text">keep  spaces</atem:parameter>
<atem:parameter name="count">3</atem:parameter>
<atem:parameter name="enabled">true</atem:parameter>
<atem:parameter name="fallback">null</atem:parameter>
<atem:parameter name="items">["one", "two"]</atem:parameter>
<atem:parameter name="config">{"mode": "fast"}</atem:parameter>
</atem:invoke>
</atem:function_calls>`
	if !strings.Contains(got, want) {
		t.Fatalf("rendered prompt missing ATEM call:\ngot:  %q\nwant: %q", got, want)
	}
}

func TestGlimmerRenderReasoningStrength(t *testing.T) {
	tests := []struct {
		name  string
		think *api.ThinkValue
		want  string
	}{
		{name: "default", want: "Reasoning strength: high."},
		{name: "enabled", think: &api.ThinkValue{Value: true}, want: "Reasoning strength: high."},
		{name: "disabled", think: &api.ThinkValue{Value: false}, want: "Reasoning strength: none."},
		{name: "level", think: &api.ThinkValue{Value: "medium"}, want: "Reasoning strength: medium."},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := (&GlimmerRenderer{}).Render([]api.Message{{Role: "user", Content: "Hello"}}, nil, tt.think)
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(got, tt.want) {
				t.Fatalf("rendered prompt missing %q:\n%s", tt.want, got)
			}
		})
	}
}

func TestGlimmerRenderToolResultName(t *testing.T) {
	arguments := api.NewToolCallFunctionArguments()
	got, err := (&GlimmerRenderer{}).Render([]api.Message{
		{Role: "assistant", ToolCalls: []api.ToolCall{{
			ID:       "call_1",
			Function: api.ToolCallFunction{Name: "get_weather", Arguments: arguments},
		}}},
		{Role: "tool", ToolCallID: "call_1", Content: `{"temp":65}`},
		{Role: "tool", ToolCallID: "missing", Content: "not found"},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}

	for _, want := range []string{
		`<|start|>tool get_weather<|message|><tool_output name="get_weather">` + "\n" + `{"temp":65}` + "\n</tool_output><|eot|>",
		`<|start|>tool missing<|message|><tool_output name="missing">` + "\nnot found\n</tool_output><|eot|>",
	} {
		if !strings.Contains(got, want) {
			t.Fatalf("rendered prompt missing tool result %q:\n%s", want, got)
		}
	}
}

func TestGlimmerRendererRegistered(t *testing.T) {
	if rendererForName("glimmer") == nil {
		t.Fatal("glimmer renderer is not registered")
	}
	if got := LeadingBOSForRenderer("glimmer"); got != glimmerBOS {
		t.Fatalf("LeadingBOSForRenderer(glimmer) = %q, want %q", got, glimmerBOS)
	}
}

func TestGlimmerToolResultPrecedence(t *testing.T) {
	// The template searches all calls in order, even when the result precedes
	// a call. The last matching ID wins unless the result has an explicit name.
	messages := []api.Message{
		{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "repeat", Function: api.ToolCallFunction{Name: "first"}}}},
		{Role: "tool", ToolCallID: "repeat", Content: "inferred"},
		{Role: "tool", ToolCallID: "repeat", ToolName: "given", Content: "explicit"},
		{Role: "tool", ToolCallID: "empty", Content: "empty name"},
		{Role: "tool", Content: "no ID"},
		{Role: "assistant", ToolCalls: []api.ToolCall{
			{ID: "repeat", Function: api.ToolCallFunction{Name: "last"}},
			{ID: "empty"},
			{Function: api.ToolCallFunction{Name: "no_id"}},
		}},
	}
	got, err := (&GlimmerRenderer{}).Render(messages, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	for _, result := range []struct{ name, content string }{
		{"last", "inferred"}, {"given", "explicit"}, {"", "empty name"}, {"", "no ID"},
	} {
		want := glimmerRefMsg("tool "+result.name, `<tool_output name="`+result.name+"\">\n"+result.content+"\n</tool_output>", glimmerRefEOT)
		if !strings.Contains(got, want) {
			t.Errorf("missing %q in %q", want, got)
		}
	}
}

func TestGlimmerLongToolHistory(t *testing.T) {
	body := strings.Repeat("with spaces, ç: \"<&>\n", 128)
	tool := glimmerReferenceWeatherTool()
	tool.Function.Description = ""
	tool.Function.Name = "tools.weather"
	args := api.NewToolCallFunctionArguments()
	args.Set("city", body)
	messages := []api.Message{
		{Role: "system", Content: body},
		{Role: "user", Content: body},
		{Role: "assistant", Thinking: body, ToolCalls: []api.ToolCall{{
			ID: "weather", Function: api.ToolCallFunction{Name: "tools.weather", Arguments: args},
		}}},
		{Role: "tool", ToolCallID: "weather", Content: body},
	}
	got, err := (&GlimmerRenderer{}).Render(messages, []api.Tool{tool}, nil)
	if err != nil {
		t.Fatal(err)
	}
	tools := strings.NewReplacer(
		`"get_weather", "description": ""`, `"tools", "description": ""`,
		`"get_weather", "description": "Get the weather"`, `"tools.weather", "description": ""`,
	).Replace(glimmerRefWeatherToolDefinitions)
	want := glimmerRefPrompt(
		glimmerRefMsg("system", body+"\n\nReasoning strength: high.\n\n"+tools+"\n\n"+`# Valid recipients: "self", "tools.*", "user".`, glimmerRefEOT),
		glimmerRefMsg("user", body, glimmerRefEOT),
		glimmerRefMsg("assistant to=self", body, glimmerRefEOM),
		glimmerRefMsg("assistant to=tools.weather", "<atem:function_calls>\n<atem:invoke name=\"tools.weather\">\n<atem:parameter name=\"city\">"+body+"</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", glimmerRefEOT),
		glimmerRefMsg("tool tools.weather", "<tool_output name=\"tools.weather\">\n"+body+"\n</tool_output>", glimmerRefEOT),
	)
	if got != want {
		t.Fatalf("long history differed from reference (got %d bytes, want %d)", len(got), len(want))
	}
}

func TestGlimmerSystemReasoningMatchesTemplate(t *testing.T) {
	for _, input := range []string{
		"", "Reasoning effort: medium.", "Reasoning Effort", "REASONING EFFORT",
		"reasoning effort. ReASonING StReNgTh.", "ReaSONing effort", "rEASonİng strength",
		"reaſoning strength", "reasoning streasoning strength", "\xffr", "R",
		"effort without a label", strings.Repeat("instruções\n", 256) + "reasoning strength",
	} {
		want := glimmerSystemReasoningReplacer.Replace(input)
		has := strings.Contains(strings.ToLower(want), "reasoning strength")
		got := glimmerNormalizeSystemReasoning(input)
		if got != want || glimmerHasSystemReasoning(got) != has {
			t.Fatalf("system %q: got %q, want %q (has strength: %t)", input, got, want, has)
		}
	}
}

func BenchmarkGlimmerSystemPrompt(b *testing.B) {
	r := &GlimmerRenderer{}
	for _, tc := range []struct{ name, prefix string }{
		{"default", ""}, {"explicit", "Reasoning strength: high.\n"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			system := tc.prefix + strings.Repeat("Read the requested files. Preserve os dados do usuário.\n", 1024)
			messages := []api.Message{{Role: "system", Content: system}, {Role: "user", Content: "Review."}}
			b.ReportAllocs()
			for b.Loop() {
				if prompt, err := r.Render(messages, nil, nil); err != nil || len(prompt) < len(system) {
					b.Fatal("missing prompt", err)
				}
			}
		})
	}
}

func BenchmarkGlimmerRender(b *testing.B) {
	r := GlimmerRenderer{useImgTags: true, currentDate: glimmerRefCurrentDate}
	tools := make([]api.Tool, 32)
	for i := range tools {
		tools[i] = glimmerReferenceWeatherTool()
		tools[i].Function.Name = "tools.run" + strconv.Itoa(i)
	}
	history := []api.Message{{Role: "user", Content: "Review code"}}
	for i := range 256 {
		id := "call_" + strconv.Itoa(i)
		args := api.NewToolCallFunctionArguments()
		args.Set("path", "src/file.go")
		fn := api.ToolCallFunction{Name: tools[i%len(tools)].Function.Name, Arguments: args}
		history = append(history,
			api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{ID: id, Function: fn}}},
			api.Message{Role: "tool", ToolCallID: id, Content: strings.Repeat("test\n", 256)},
		)
	}
	for _, tc := range []struct {
		name     string
		messages []api.Message
		tools    []api.Tool
	}{
		{"single", history[:1], nil},
		{"definitions", history[:1], tools},
		{"history", history, tools},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if _, err := r.Render(tc.messages, tc.tools, nil); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
