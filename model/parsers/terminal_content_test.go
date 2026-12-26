package parsers

import (
	"github.com/ollama/ollama/api"
	"strings"
	"testing"
)

func TestPythonToolArgumentPrecision(t *testing.T) {
	for _, name := range []string{"lfm2", "olmo3"} {
		const body = "lookup(data={'ids': [9007199254740993, 18446744073709551615, 18446744073709551616]}, tiny=1e-400, precise=1.234567890123456789)"
		s := "<function_calls>" + body + "</function_calls>"
		if name == "lfm2" {
			s = "<|tool_call_start|>[" + body + "]<|tool_call_end|>"
		}
		p := ParserForName(name)
		p.Init(nil, nil, nil)
		_, _, calls, err := p.Add(s, true)
		if err != nil || len(calls) != 1 {
			t.Fatalf("%s: %v %v", name, calls, err)
		}
		got := calls[0].Function.Arguments.String()
		const want = `{"data":{"ids":[9007199254740993,18446744073709551615,18446744073709551616]},"tiny":1e-400,"precise":1.234567890123456789}`
		if got != want {
			t.Errorf("%s: rounded arguments %s", name, got)
		}
	}
}

func TestTerminalContentKeptInOriginalChannel(t *testing.T) {
	for _, tc := range []struct{ parser, input, content, thought string }{
		{"glm-4.7", "fim<tool_", "fim<tool_", ""},
		{"glm-ocr", "fim<tool_", "fim<tool_", ""},
		{"olmo3-think", "fim</thi", "", "fim</thi"},
		{"ministral", "fim[TOOL_CA", "fim[TOOL_CA", ""},
		{"ministral", "[THINK][TOOL_CALLS]lookup[ARGS]{}[/THINK]fim", "fim", "[TOOL_CALLS]lookup[ARGS]{}"},
		{"lfm2", "fim<|tool_call_sta", "fim<|tool_call_sta", ""},
		{"lfm2-thinking", "<think>fim</thi", "", "fim</thi"},
	} {
		t.Run(tc.parser, func(t *testing.T) {
			p := ParserForName(tc.parser)
			for _, limited := range []bool{true, false} {
				for i := 0; i <= len(tc.input); i++ {
					p.Init(nil, nil, &api.ThinkValue{Value: tc.parser == "lfm2-thinking"})
					a, x, calls, _, err := AddWithLimit(p, tc.input[:i], false, false)
					if err != nil || len(calls) != 0 {
						t.Fatalf("split %d: early %v %v", i, calls, err)
					}
					b, y, calls, cut, err := AddWithLimit(p, tc.input[i:], true, limited)
					if err != nil || len(calls) != 0 || cut || a+b != tc.content || x+y != tc.thought {
						t.Fatalf("split %d limited=%t: content=%q thought=%q calls=%v cut=%t err=%v", i, limited, a+b, x+y, calls, cut, err)
					}
				}
			}
		})
	}
}

func TestLFM2BareCallsIndependentOfChunkBoundary(t *testing.T) {
	p := ParserForName("lfm2")
	const call = "lookup(q='São Paulo')"
	for _, s := range []string{"[" + call + "]", call, "Exemplo: " + call, "[outro(x=1)]", call + ",", "[" + call, call + "lookup(q=1)", "[img-0]" + call} {
		t.Run(s, func(t *testing.T) {
			for i := 0; i <= len(s); i++ {
				p.Init([]api.Tool{{Type: "function", Function: api.ToolFunction{Name: "lookup"}}}, nil, nil)
				a, _, first, _, err := AddWithLimit(p, s[:i], false, false)
				if err != nil || len(first) != 0 {
					t.Fatalf("split %d: premature %v %v", i, first, err)
				}
				b, _, calls, cut, err := AddWithLimit(p, s[i:], true, true)
				valid := s == call || s == "["+call+"]"
				if err != nil || cut || (valid && (len(calls) != 1 || a+b != "")) || (!valid && (len(calls) != 0 || a+b != s)) {
					t.Fatalf("split %d: %q calls=%v cut=%t err=%v", i, a+b, calls, cut, err)
				}
			}
		})
	}
}

func TestLFM2WrappedArguments(t *testing.T) {
	const begin = "<|tool_call_start|>"
	const end = "<|tool_call_end|>"
	p := ParserForName("lfm2")
	for _, bad := range []string{"lookup(q=1,q=2)", "lookup(q=,x=1)", "lookup(q=[2,})", "lookup(q=NaN)", "lookup(q=1e999)", "lookup(q='a'ignore)", "lookup(q=1),", "[lookup(q=1)", "lookup(q=1)lookup(q=2)", "lookup(q=[no json])"} {
		p.Init(nil, nil, nil)
		_, _, calls, err := p.Add(begin+bad+end, true)
		if len(calls) != 0 || err == nil {
			t.Errorf("bad input %q accepted, calls=%v err=%v", bad, calls, err)
		}
	}
	p.Init(nil, nil, nil)
	if _, _, calls, err := p.Add(begin+"lookup(q=1)", true); err == nil || len(calls) != 0 {
		t.Fatalf("unclosed wrapper %v %v", calls, err)
	}
	const value = "Olá <|tool_call_end|> e tchau"
	input := begin + "[lookup(q='" + value + "', nested={'x': [True, None, 1]})]" + end
	for i := 0; i <= len(input); i++ {
		p.Init(nil, nil, nil)
		_, _, first, _, err := AddWithLimit(p, input[:i], false, false)
		if err != nil {
			t.Fatal(err)
		}
		text, _, last, cut, err := AddWithLimit(p, input[i:], true, true)
		calls := append(first, last...)
		if err != nil || cut || strings.TrimSpace(text) != "" || len(calls) != 1 {
			t.Fatalf("split %d: %v %t %v", i, calls, cut, err)
		}
		if q, ok := calls[0].Function.Arguments.Get("q"); !ok || q != value {
			t.Fatalf("split %d: %v", i, q)
		}
	}
}
