package parsers

import (
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
)

func TestStreamDeltasPreserveUTF8(t *testing.T) {
	const answer = "Ação → 👋!"
	const reason = "É útil 🚅"
	for _, tc := range []struct{ name, input, thought string }{
		{"passthrough", answer, ""},
		{"harmony", "<|channel|>analysis<|message|>" + reason + "<|end|><|start|>assistant<|channel|>final<|message|>" + answer + "<|end|>", reason},
		{"glimmer", " to=self<|message|>" + reason + "<|start|>assistant to=user<|message|>" + answer + "<|eot|>", reason},
		{"nemotron-3-nano", " \n" + reason + "</think>\u2003" + answer, reason},
		{"glm-4.7", reason + "</think>" + answer, reason},
		{"flint", reason + "</think>" + answer, reason},
		{"laguna", reason + "</think>" + answer, reason},
		{"poolside-v1", reason + "</think>" + answer, reason},
		{"deepseek3", reason + "</think>" + answer, reason},
		{"cogito", reason + "</think>" + answer, reason},
		{"olmo3-think", reason + "</think>" + answer, reason},
		{"cohere", reason + cohereEndThinking + cohereStartText + answer + cohereEndText, reason},
		{"gemma4-no-thinking", answer, ""},
		{"functiongemma", answer, ""},
		{"ministral", answer, ""},
		{"lfm2", answer, ""},
		{"olmo3", answer, ""},
		{"qwen3.5", reason + "</think>" + answer, reason},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := ParserForName(tc.name)
			for _, step := range []int{1, 3, len(tc.input)} {
				think := &api.ThinkValue{Value: tc.thought != ""}
				p.Init(nil, nil, think)
				// Abandon a split character before reusing the parser.
				if _, _, _, err := p.Add("\xf0\x9f", false); err != nil {
					t.Fatal(err)
				}
				p.Init(nil, nil, think)
				var text, thought strings.Builder
				for i := 0; i < len(tc.input); i += step {
					end := min(len(tc.input), i+step)
					c, r, calls, cut, err := AddWithLimit(p, tc.input[i:end], end == len(tc.input), true)
					if err != nil || cut || len(calls) != 0 || !utf8.ValidString(c) || !utf8.ValidString(r) {
						t.Fatalf("step %d byte %d invalid delta: %q %q calls=%v cut=%t err=%v", step, i, c, r, calls, cut, err)
					}
					text.WriteString(c)
					thought.WriteString(r)
				}
				if text.String() != answer || thought.String() != tc.thought {
					t.Fatalf("step %d content=%q thought=%q", step, text.String(), thought.String())
				}
			}
		})
	}
}

func TestLiteralToolEndInArguments(t *testing.T) {
	tools := []api.Tool{glimmerTestTool("write", nil)}
	const value = "code: </tool_call> & </atem:function_calls><|eom|>fim"
	const glm = "<tool_call>write<arg_key>code</arg_key><arg_value>" + value + "</arg_value></tool_call>"
	atem := glimmerTestATEM("write", `<atem:parameter name="code">`+value+`</atem:parameter>`)
	for _, tc := range []struct{ name, input, partial string }{
		{"glm-4.7", glm, "</tool_call>"},
		{"glm-ocr", glm, "</tool_call>"},
		{"flint", glm, "</tool_call>"},
		{"glimmer", " to=write<|message|>" + atem, glimmerATEMCallsClose},
		{"glimmer", " to=user<|message|>" + atem, glimmerATEMCallsClose},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := ParserForName(tc.name)
			off := &api.ThinkValue{Value: false}
			p.Init(tools, nil, off)
			prefix, _, _ := strings.Cut(tc.input, tc.partial)
			if c, r, calls, cut, err := AddWithLimit(p, prefix+tc.partial, true, true); err != nil || !cut || len(calls) != 0 || c+r != "" {
				t.Fatalf("incomplete: calls=%v cut=%t err=%v content=%q", calls, cut, err, c+r)
			}
			for i := 0; i <= len(tc.input); i++ {
				p.Init(tools, nil, off)
				c, r, calls, err := p.Add(tc.input[:i], false)
				if err != nil {
					t.Fatal(err)
				}
				b, y, more, cut, err := AddWithLimit(p, tc.input[i:], true, true)
				calls = append(calls, more...)
				if err != nil || cut || c+r+b+y != "" || len(calls) != 1 {
					t.Fatalf("split %d: %q calls=%v cut=%t err=%v", i, c+r+b+y, calls, cut, err)
				}
				if got, ok := calls[0].Function.Arguments.Get("code"); !ok || got != value {
					t.Fatalf("split %d: code=%q", i, got)
				}
			}
		})
	}
}

func TestGlimmerATEMFormattedArguments(t *testing.T) {
	tools := []api.Tool{glimmerTestTool("write", nil)}
	const value = "  início\r\nfim  "
	const arg = `<atem:parameter name="code">` + value + `</atem:parameter>`
	for _, tc := range []struct {
		body  string
		valid bool
	}{
		{"  " + arg + "\r\n  " + `<atem:parameter name="lang">go</atem:parameter>` + "\r\n", true},
		{arg + arg, false},
		{`<atem:parameter name=" ">value</atem:parameter>`, false},
		{`<atem:parameter name="broken` + arg, false},
	} {
		p := ParserForName("glimmer")
		p.Init(tools, nil, nil)
		_, _, calls, err := p.Add(" to=write<|message|>"+glimmerTestATEM("write", tc.body), true)
		if !tc.valid {
			if err == nil || len(calls) != 0 {
				t.Fatalf("accepted malformed arguments %q", tc.body)
			}
			continue
		}
		if err != nil || len(calls) != 1 {
			t.Fatalf("calls=%v error=%v", calls, err)
		}
		if got, _ := calls[0].Function.Arguments.Get("code"); got != value {
			t.Fatalf("code=%q, want %q", got, value)
		}
	}
}

func TestGLMToolEndAndWhitespace(t *testing.T) {
	p := ParserForName("glm-4.7")
	p.Init(glm46FinalizationTestTools(), nil, &api.ThinkValue{Value: false})
	// Missing the required content argument. Normal EOF recovery may
	// close a tag but must not synthesize the rest of a request.
	if _, _, calls, err := p.Add("<tool_call>write<arg_key>path</arg_key><arg_value>out.txt</tool_call>", true); err == nil || len(calls) != 0 {
		t.Fatalf("accepted incomplete arguments: %v %v", calls, err)
	}
	for _, tc := range []struct{ suffix, want string }{
		{"</arg_value></tool_call>\n  pronto", "pronto"},
		{"</tool_call>\n", ""}, // Missing </arg_value> can be repaired on a normal stop.
	} {
		s := "<tool_call>write<arg_key>code</arg_key><arg_value>ok" + tc.suffix
		for i := 0; i <= len(s); i++ {
			p.Init([]api.Tool{tool("write", nil)}, nil, &api.ThinkValue{Value: false})
			c, r, calls := lagunaParseChunks(t, p, s[:i], s[i:])
			if c != tc.want || r != "" || len(calls) != 1 {
				t.Fatalf("split %d content=%q thought=%q calls=%v", i, c, r, calls)
			}
			if got, _ := calls[0].Function.Arguments.Get("code"); got != "ok" {
				t.Fatalf("split %d code=%q", i, got)
			}
		}
	}
}

func TestDeepSeekCogitoLiteralEndsInJSON(t *testing.T) {
	for _, f := range nestedTools {
		t.Run(f.parser, func(t *testing.T) {
			p := ParserForName(f.parser)
			const value = "quote \"" + deepseekToolCallsEndTag + " x " + deepseekToolCallEndTag + " y " + deepseekToolCallsEndTag
			partial := deepseekToolCallsBeginTag + f.callOpen + strings.ReplaceAll(value, `"`, `\"`)
			full := partial + f.callArgsEnd + deepseekToolCallEndTag + f.callOpen + "b" + f.callArgsEnd + deepseekToolCallEndTag + deepseekToolCallsEndTag + "fim"
			p.Init(nil, nil, nil)
			if c, r, calls, cut, err := AddWithLimit(p, partial, true, true); err != nil || !cut || c+r != "" || len(calls) != 0 {
				t.Fatalf("incomplete call: text=%q calls=%v cut=%t err=%v", c+r, calls, cut, err)
			}
			for i := 0; i <= len(full); i++ {
				p.Init(nil, nil, nil)
				c, r, calls := lagunaParseChunks(t, p, full[:i], full[i:])
				if c != "fim" || r != "" || len(calls) != 2 {
					t.Fatalf("split %d content=%q thought=%q calls=%v", i, c, r, calls)
				}
				for j, want := range []string{value, "b"} {
					if got, _ := calls[j].Function.Arguments.Get("value"); got != want || calls[j].Function.Index != j {
						t.Fatalf("split %d call %d value=%q", i, j, got)
					}
				}
			}
		})
	}
}

func TestLagunaPrimedReasoningToolBoundary(t *testing.T) {
	for _, name := range []string{"laguna", "poolside-v1"} {
		p := ParserForName(name)
		init := func() { p.Init(lagunaTestTools(), nil, &api.ThinkValue{Value: true}) }
		init()
		if _, thought, _, err := p.Add("Consultar", false); err != nil || thought != "Consultar" {
			t.Fatalf("%s delayed reasoning %q %v", name, thought, err)
		}
		const s = "<think>\nConsultar \n<tool_call>get_weather<arg_key>location</arg_key><arg_value>Lima</think></arg_value></tool_call>"
		for i := 0; i <= len(s); i++ {
			init()
			c, r, calls := lagunaParseChunks(t, p, s[:i], s[i:])
			if c != "" || r != "Consultar" || len(calls) != 1 {
				t.Fatalf("%s split %d: content=%q thought=%q calls=%v", name, i, c, r, calls)
			}
			if got, _ := calls[0].Function.Arguments.Get("location"); got != "Lima</think>" {
				t.Fatalf("%s split %d: location=%q", name, i, got)
			}
		}
	}
}
