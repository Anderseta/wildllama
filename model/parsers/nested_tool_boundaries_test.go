package parsers

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestDeepSeekCogitoToolBoundaries(t *testing.T) {
	for _, f := range nestedTools {
		call := func(value string) string {
			return deepseekToolCallsBeginTag + f.callOpen + value + f.callArgsEnd + deepseekToolCallEndTag + deepseekToolCallsEndTag
		}
		output := f.outputsOpen + "result" + f.outputsClose
		var quoted string
		if f.visibleOutput != "" {
			quoted = call("quoted")
		}
		for _, tc := range []struct {
			name, input, text string
			values            []string
		}{
			{"call", "start" + call("ação") + "end", "startend", []string{"ação"}},
			{"output", "start" + output + "end", "start" + f.visibleOutput + "end", nil},
			{"output before call", output + "next" + call("a"), f.visibleOutput + "next", []string{"a"}},
			{"call quoted in output", f.outputsOpen + call("quoted") + f.outputsClose, quoted, nil},
			{"separate calls", call("a") + "next" + call("b"), "next", []string{"a", "b"}},
			{"separate outputs", output + "next" + output, f.visibleOutput + "next" + f.visibleOutput, nil},
		} {
			t.Run(f.parser+"/"+tc.name, func(t *testing.T) {
				// Compare a single delta with all possible two-delta cuts, including inside UTF-8 tags.
				for cut := 0; cut <= len(tc.input); cut++ {
					p := ParserForName(f.parser)
					p.Init(nil, nil, nil)
					var text strings.Builder
					var calls []api.ToolCall
					for i, chunk := range []string{tc.input[:cut], tc.input[cut:]} {
						content, thinking, got, err := p.Add(chunk, i == 1)
						if err != nil || thinking != "" {
							t.Fatalf("cut %d: thinking = %q, err = %v", cut, thinking, err)
						}
						text.WriteString(content)
						calls = append(calls, got...)
					}
					if text.String() != tc.text || len(calls) != len(tc.values) {
						t.Fatalf("cut %d: content = %q, calls = %d, want %q and %d calls", cut, text.String(), len(calls), tc.text, len(tc.values))
					}
					for i, value := range tc.values {
						fn := calls[i].Function
						if got, _ := fn.Arguments.Get("value"); fn.Index != i || fn.Name != "write" || got != value {
							t.Fatalf("cut %d: call %d = %#v, want write(%q)", cut, i, fn, value)
						}
					}
				}
			})
		}
	}
}

func TestDeepSeekCogitoLiteralToolPrefix(t *testing.T) {
	for _, f := range nestedTools {
		t.Run(f.parser, func(t *testing.T) {
			p := ParserForName(f.parser)
			const prefix = "<｜tool▁calls▁beg"
			for _, tail := range []string{"", "an", "<literal>"} {
				p.Init(nil, nil, nil)
				content, _, calls, err := p.Add("1 < 2 "+prefix, false)
				if err != nil || content != "1 < 2 " || len(calls) != 0 {
					t.Fatalf("pending tag: content = %q, calls = %d, err = %v", content, len(calls), err)
				}
				content, _, calls, err = p.Add(tail, true)
				if err != nil || content != prefix+tail || len(calls) != 0 {
					t.Fatalf("literal tag: content = %q, calls = %d, err = %v", content, len(calls), err)
				}
			}
		})
	}
}

func TestDeepSeekCogitoByteStreamAndReuse(t *testing.T) {
	for _, f := range nestedTools {
		t.Run(f.parser, func(t *testing.T) {
			p := ParserForName(f.parser)
			block := deepseekToolCallsBeginTag + f.callOpen + "ação" + f.callArgsEnd + deepseekToolCallEndTag
			// Abandon a partial opening tag, then a block with one complete
			// call and a second unfinished call. Init must reset both cases.
			for _, abandoned := range []string{"old<｜tool▁calls", block + f.callOpen} {
				p.Init(nil, nil, nil)
				if _, _, _, err := p.Add(abandoned, false); err != nil {
					t.Fatal(err)
				}
				p.Init(nil, nil, &api.ThinkValue{Value: true})
				stream := "plan</think>start" + block + deepseekToolCallsEndTag + "end"
				var text, thought strings.Builder
				var calls []api.ToolCall
				for i := range len(stream) {
					content, thinking, got, err := p.Add(stream[i:i+1], i == len(stream)-1)
					if err != nil {
						t.Fatalf("byte %d: %v", i, err)
					}
					text.WriteString(content)
					thought.WriteString(thinking)
					calls = append(calls, got...)
				}
				if thought.String() != "plan" || text.String() != "startend" || len(calls) != 1 || calls[0].Function.Index != 0 {
					t.Fatalf("after Init: thinking = %q, content = %q, calls = %#v", thought.String(), text.String(), calls)
				}
				if value, _ := calls[0].Function.Arguments.Get("value"); value != "ação" {
					t.Fatalf("value = %v", value)
				}
			}
		})
	}
}
