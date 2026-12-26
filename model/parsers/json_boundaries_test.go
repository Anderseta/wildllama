package parsers

import (
	"github.com/ollama/ollama/api"
	"strings"
	"testing"
)

func TestCohereBlocksAndQuotedActionBoundary(t *testing.T) {
	const call = "<|START_ACTION|>[{\"tool_name\":\"lookup\",\"parameters\":{\"q\":\"Olá <|END_ACTION|> \\\"xyz\\\" <|START_TEXT|>\"}}]<|END_ACTION|>"
	const text = "<|START_RESPONSE|>old<|END_RESPONSE|><|START_TEXT|>new<|END_TEXT|>"
	for _, tc := range []struct {
		input, want string
		count       int
	}{
		{call, "", 1},
		{call + text, "oldnew", 1},
		{text + call, "oldnew", 1},
		{text, "oldnew", 0},
		{"Exemplo: " + call, "Exemplo: " + call, 0},
		{"<|START_ACTION|>[null,{}, {\"tool_name\":\" \"}]<|END_ACTION|>", "", 0},
	} {
		p := &CohereParser{}
		for i := 0; i <= len(tc.input); i++ {
			p.Init(nil, nil, &api.ThinkValue{Value: false})
			text, _, calls := cohereAddAll(t, p, []string{tc.input[:i], tc.input[i:]})
			if text != tc.want || len(calls) != tc.count {
				t.Errorf("split %d: %q -> %q calls=%v", i, tc.input, text, calls)
				break
			}
			if tc.count > 0 {
				q, _ := calls[0].Function.Arguments.Get("q")
				if q != "Olá <|END_ACTION|> \"xyz\" <|START_TEXT|>" {
					t.Fatalf("split %d: %q", i, q)
				}
			}
		}
	}
	p := &CohereParser{}
	p.Init(nil, nil, nil)
	if a, b, c, err := p.Add("Olá <|END_TH", true); err != nil || a != "" || b != "Olá <|END_TH" || len(c) != 0 {
		t.Fatalf("lost text %q %q %v %v", a, b, c, err)
	}
}

func TestCompleteOrInvalidJSONBatch(t *testing.T) {
	tools := []api.Tool{{Type: "function", Function: api.ToolFunction{Name: "lookup"}}}
	for _, tc := range []struct{ parser, bad string }{
		{"cohere", "<|START_ACTION|>[{\"tool_name\":\"lookup\",\"parameters\":{}}, "},
		{"cohere", "<|START_ACTION|>"},
		{"ministral", "[TOOL_CALLS]lookup[ARGS]{}[TOOL_CALLS]lookup[ARGS]{\"q\":"},
		{"ministral", "[TOOL_CALLS]lookup[ARGS]"},
	} {
		p := ParserForName(tc.parser)
		t.Run(tc.parser, func(t *testing.T) {
			for i := 0; i <= len(tc.bad); i++ {
				p.Init(tools, nil, &api.ThinkValue{Value: false})
				if _, _, _, err := p.Add(tc.bad[:i], false); err != nil {
					t.Fatal(err)
				}
				if _, _, calls, err := p.Add(tc.bad[i:], true); err == nil || len(calls) != 0 {
					t.Fatalf("split %d: calls=%v err=%v", i, calls, err)
				}
			}
		})
	}
}

func TestMinistralJSONAcrossDeltas(t *testing.T) {
	tools := []api.Tool{{Type: "function", Function: api.ToolFunction{Name: "lookup"}}}
	const call = "[TOOL_CALLS]lookup[ARGS]{\"q\":\"São \\\"Paulo\\\" } [\",\"z\":[1,{}]}"
	for i := 0; i <= len(call); i++ {
		p := &MinistralParser{}
		p.Init(tools, nil, nil)
		_, _, a, err := p.Add(call[:i], false)
		if err != nil {
			t.Fatal(err)
		}
		_, _, b, err := p.Add(call[i:]+call, true)
		calls := append(a, b...)
		if err != nil || len(calls) != 2 {
			t.Fatalf("split %d: calls=%v err=%v", i, calls, err)
		}
		for j, c := range calls {
			q, _ := c.Function.Arguments.Get("q")
			if q != "São \"Paulo\" } [" || c.Function.Index != j {
				t.Fatalf("split %d: %v %d", i, q, c.Function.Index)
			}
		}
	}
}

func BenchmarkMinistralStreamLargeArguments(b *testing.B) {
	input := "[TOOL_CALLS]lookup[ARGS]{\"text\":\"" + strings.Repeat("x", 32<<10) + "\"}"
	tools := []api.Tool{{Type: "function", Function: api.ToolFunction{Name: "lookup"}}}
	b.ReportAllocs()
	b.SetBytes(int64(len(input)))
	for b.Loop() {
		p := &MinistralParser{}
		p.Init(tools, nil, nil)
		for j := 0; j < len(input); j += 16 {
			end := min(j+16, len(input))
			_, _, calls, err := p.Add(input[j:end], end == len(input))
			if err != nil || end == len(input) && len(calls) != 1 {
				b.Fatal(err, len(calls))
			}
		}
	}
}
