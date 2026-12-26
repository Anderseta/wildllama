package parsers

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestTokenLimitRecognizesOpenCallByFormat(t *testing.T) {
	const qwenXML = "<tool_call><function=lookup><parameter=q>Olá 👋</parameter></function></tool_call>"
	const qwenJSON = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"Olá 👋\"}}</tool_call>"
	const glm = "<tool_call>lookup<arg_key>q</arg_key><arg_value>Olá</arg_value></tool_call>"
	const glimmer = "<|message|><atem:function_calls><atem:invoke name=\"lookup\"><atem:parameter name=\"q\">Olá</atem:parameter></atem:invoke></atem:function_calls>"
	const deep = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>"
	const deepEnd = "<｜tool▁call▁end｜><｜tool▁calls▁end｜>"
	for _, tc := range []struct {
		parser, full, partial string
	}{
		{"qwen3", qwenJSON, "<tool_call>{\"name\":"},
		{"qwen3-vl-instruct", qwenJSON, "<tool_call>{\"name\":"},
		{"qwen3.5", qwenXML, "<tool_call><function=lookup>"},
		{"qwen3-coder", qwenXML, "<tool_call>"},
		{"nemotron-3-nano", qwenXML, "<tool_call><function=lookup><parameter=q>literal </tool_call>"},
		{"gemma4-no-thinking", "<|tool_call>call:lookup{q:1}<tool_call|>", "<|tool_call>call:lookup{q:1"},
		{"functiongemma", "<start_function_call>call:lookup{q:1}<end_function_call>", "<start_function_call>call:lookup{q:"},
		{"glm-4.7", glm, "<tool_call>lookup<arg_key>q</arg_key><arg_value>"},
		{"flint", glm, "<tool_call>lookup<arg_key>q</arg_key>"},
		{"laguna", glm, "<tool_call>lookup<arg_key>q</arg_key><arg_value>"},
		{"poolside-v1", glm, "<tool_call>lookup<arg_key>q</arg_key><arg_value>"},
		{"glimmer", " to=lookup" + glimmer, " to=lookup<|message|><atem:function_calls>"},
		{"glimmer", " to=user" + glimmer, " to=user<|message|><atem:function_calls><atem:invoke name=\"lookup\">"},
		{"lfm2", "<|tool_call_start|>[lookup(q=1)]<|tool_call_end|>", "<|tool_call_start|>[lookup(q=1)"},
		{"olmo3", "<function_calls>lookup(q=1)</function_calls>", "<function_calls>lookup(q="},
		{"ministral", "[TOOL_CALLS]lookup[ARGS]{\"q\":1}", "[TOOL_CALLS]lookup[ARGS]{\"q\":"},
		{"harmony", "<|channel|>analysis to=functions.lookup<|message|>{\"q\":1}", "<|channel|>analysis to=functions.lookup<|message|>{\"q\":"},
		{"cohere", "<|START_ACTION|>[{\"tool_name\":\"lookup\",\"parameters\":{\"q\":1}}]<|END_ACTION|>", "<|START_ACTION|>[{\"tool_name\":\"lookup\",\"parameters\":{\"q\":1}},"},
		{"deepseek3", deep + "lookup<｜tool▁sep｜>{\"q\":1}" + deepEnd, deep + "lookup<｜tool▁sep｜>{\"q\":"},
		{"cogito", deep + "function<｜tool▁sep｜>lookup\n```json\n{\"q\":1}\n```" + deepEnd, deep + "function<｜tool▁sep｜>lookup\n"},
	} {
		t.Run(tc.parser, func(t *testing.T) {
			p := ParserForName(tc.parser)
			for _, cut := range []bool{true, false} {
				s := tc.full
				if cut {
					s = tc.partial
				}
				for split := 0; split <= len(s); split++ {
					p.Init([]api.Tool{{Type: "function", Function: api.ToolFunction{Name: "lookup", Parameters: api.ToolFunctionParameters{Type: "object"}}}}, nil, &api.ThinkValue{Value: false})
					a, x, first, early, err := AddWithLimit(p, s[:split], false, false)
					if err != nil || early {
						t.Fatalf("premature completion at %d: %v, %v", split, early, err)
					}
					b, y, last, truncated, err := AddWithLimit(p, s[split:], true, true)
					calls := append(first, last...)
					if err != nil || cut != truncated || strings.TrimSpace(a+b+x+y) != "" || (cut && len(calls) != 0) || (!cut && (len(calls) != 1 || calls[0].Function.Name != "lookup")) {
						t.Fatalf("split %d, cut=%t: truncated=%t text=%q calls=%v error=%v", split, cut, truncated, a+b+x+y, calls, err)
					}
				}
			}
		})
	}
}

func TestTokenLimitPreservesTextAndCompleteCalls(t *testing.T) {
	for _, name := range []string{"qwen3", "qwen3.5", "qwen3-coder", "qwen3-vl-instruct", "nemotron-3-nano"} {
		p := ParserForName(name)
		for _, input := range []string{"análise 👋 <tool_", "exemplo de JSON {\"name\":\"texto\"} \n", "resultado \t"} {
			for split := 0; split <= len(input); split++ {
				p.Init(nil, nil, &api.ThinkValue{Value: false})
				head, _, _, _, err := AddWithLimit(p, input[:split], false, false)
				if err != nil {
					t.Fatal(err)
				}
				tail, _, calls, cut, err := AddWithLimit(p, input[split:], true, true)
				if cut || err != nil || len(calls) > 0 || head+tail != input {
					t.Fatalf("%s split %d: %q %q cut=%t err=%v", name, split, head, tail, cut, err)
				}
			}
		}
	}
	p := ParserForName("lfm2")
	p.Init([]api.Tool{{Type: "function", Function: api.ToolFunction{Name: "lookup"}}}, nil, nil)
	content, _, calls, cut, err := AddWithLimit(p, "[lookup(q=1)]", true, true)
	if err != nil || cut || content != "" || len(calls) != 1 {
		t.Fatalf("lost unwrapped call: %q %v %t %v", content, calls, cut, err)
	}
}
