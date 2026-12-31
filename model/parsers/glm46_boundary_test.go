package parsers

import (
	"testing"

	"github.com/ollama/ollama/api"
)

func TestGLMUnclosedValueBeforeNextCall(t *testing.T) {
	const first = "<tool_call>write<arg_key>code</arg_key><arg_value>A</tool_call>"
	for _, second := range []string{
		"<tool_call>write<arg_key>code</arg_key><arg_value>B</arg_value></tool_call>",
		"\n<tool_call>read<arg_key>path</arg_key><arg_value>B</arg_value></tool_call>",
		"<tool_call>flush</tool_call>",
	} {
		input := first + second
		for i := 0; i <= len(input); i++ {
			p := ParserForName("glm-4.7")
			p.Init([]api.Tool{tool("write", nil), tool("read", nil), tool("flush", nil)}, nil, &api.ThinkValue{Value: false})
			_, _, calls, err := p.Add(input[:i], false)
			if err == nil {
				_, _, last, finalErr := p.Add(input[i:], true)
				calls, err = append(calls, last...), finalErr
			}
			if err == nil || len(calls) != 0 {
				t.Fatalf("split %d of %q: expected ambiguous batch rejection, calls=%v err=%v", i, input, calls, err)
			}
		}
	}
}

func TestGLMLiteralWrapperThenNextCall(t *testing.T) {
	const code = "print(\"</tool_call><tool_call>\")"
	const input = "<tool_call>write<arg_key>code</arg_key><arg_value>" + code + "</arg_value></tool_call>" +
		"<tool_call>read<arg_key>path</arg_key><arg_value>B</arg_value></tool_call>"
	for i := 0; i <= len(input); i++ {
		p := ParserForName("glm-4.7")
		p.Init([]api.Tool{tool("write", nil), tool("read", nil)}, nil, &api.ThinkValue{Value: false})
		c, r, calls := lagunaParseChunks(t, p, input[:i], input[i:])
		if c+r != "" || len(calls) != 2 || calls[0].Function.Name != "write" || calls[1].Function.Name != "read" {
			t.Fatalf("split %d: content=%q calls=%v", i, c+r, calls)
		}
		if got, _ := calls[0].Function.Arguments.Get("code"); got != code {
			t.Fatalf("split %d: changed literal delimiters: %q", i, got)
		}
	}
}
