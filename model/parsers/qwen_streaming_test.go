package parsers

import (
	"fmt"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
)

func TestQwenUTF8StreamBoundaries(t *testing.T) {
	const answer = "olá 🙂"
	const thought = "分解ação"
	const gap = "\u3000\u00a0"
	const xmlCall = "<tool_call><function=write><parameter=x>東京</parameter></function></tool_call>"
	const jsonCall = `<tool_call>{"name":"write","arguments":{"x":"東京"}}</tool_call>`
	for _, tt := range []struct{ name, prefix, reasoning, call string }{
		{"qwen3.5", gap + "<think>" + gap, thought, xmlCall},
		{"qwen3-coder", "", "", xmlCall},
		{"qwen3-thinking", gap + "<think>" + gap, thought, jsonCall},
		{"qwen3", "", "", jsonCall},
		{"qwen3-vl-thinking", "", thought, jsonCall},
		{"qwen3-vl-instruct", "", "", jsonCall},
	} {
		t.Run(tt.name, func(t *testing.T) {
			input := answer + gap + tt.call + gap + "ok"
			if tt.reasoning != "" {
				input = tt.prefix + tt.reasoning + gap + "</think>" + gap + input
			}
			for _, size := range []int{1, 2, 3, 5, len(input)} {
				p := ParserForName(tt.name)
				p.Init(nil, nil, nil)
				var text, reasoning strings.Builder
				var calls []api.ToolCall
				for i := 0; i < len(input); i += size {
					end := min(i+size, len(input))
					c, th, got, err := p.Add(input[i:end], end == len(input))
					if err != nil {
						t.Fatal(err)
					}
					// Each streamed chunk is encoded into JSON independently.
					if !utf8.ValidString(c) || !utf8.ValidString(th) {
						t.Fatalf("size %d, byte %d: invalid UTF-8 content=%q reasoning=%q", size, i, c, th)
					}
					text.WriteString(c)
					reasoning.WriteString(th)
					calls = append(calls, got...)
				}
				if text.String() != answer+"ok" || reasoning.String() != tt.reasoning || len(calls) != 1 {
					t.Fatalf("size %d: text=%q reasoning=%q calls=%v", size, text.String(), reasoning.String(), calls)
				}
				if value, _ := calls[0].Function.Arguments.Get("x"); value != "東京" {
					t.Fatalf("size %d: value=%v", size, value)
				}
			}
		})
	}
}

func TestQwenUTF8TailOnEOFAndReuse(t *testing.T) {
	for _, name := range []string{"qwen3.5", "qwen3-coder", "qwen3-thinking", "qwen3-vl-thinking"} {
		t.Run(name, func(t *testing.T) {
			p := ParserForName(name)
			p.Init(nil, nil, nil)
			if c, th, _, err := p.Add("\xf0\x9f", false); c+th != "" || err != nil {
				t.Fatalf("premature output: %q %q %v", c, th, err)
			}
			if c, th, _, err := p.Add("", true); c+th != "\xf0\x9f" || err != nil {
				t.Fatalf("lost partial bytes at EOF: %q %q %v", c, th, err)
			}
			p.Init(nil, nil, nil)
			p.Add("\xf0", false)
			p.Init(nil, nil, nil)
			if c, th, _, err := p.Add("fresh", true); c+th != "fresh" || err != nil {
				t.Fatalf("previous stream escaped Init: %q %q %v", c, th, err)
			}
		})
	}
}

func TestQwenLiteralToolDelimiters(t *testing.T) {
	for _, name := range []string{"qwen3", "qwen3-vl-instruct", "qwen3-coder", "qwen3.5"} {
		t.Run(name, func(t *testing.T) {
			value := `print("</tool_call>", "<x=abc>", "<function=f></function>")\`
			call := `<tool_call>{"name":"write","arguments":{"value":"print(\"</tool_call>\", \"<x=abc>\", \"<function=f></function>\")\\"}}</tool_call>`
			if name == "qwen3-coder" || name == "qwen3.5" {
				value += `"<parameter=x>literal</parameter>" "<function="`
				call = "<tool_call><function=write><parameter=value>" + value + "</parameter></function></tool_call>"
			}
			input := "before" + call + call + "after"
			for _, step := range []int{len(input), 1, 3, 11, 17} {
				p := ParserForName(name)
				p.Init(nil, nil, &api.ThinkValue{Value: false})
				var text strings.Builder
				var calls []api.ToolCall
				for i := 0; i < len(input); i += step {
					end := min(len(input), i+step)
					c, th, got, err := p.Add(input[i:end], end == len(input))
					if err != nil || th != "" {
						t.Fatalf("step %d, byte %d: thinking=%q, err=%v", step, i, th, err)
					}
					text.WriteString(c)
					calls = append(calls, got...)
				}
				if text.String() != "beforeafter" || len(calls) != 2 {
					t.Fatalf("step %d: text=%q, calls=%v", step, text.String(), calls)
				}
				for i, call := range calls {
					got, _ := call.Function.Arguments.Get("value")
					if got != value || call.Function.Index != i || call.Function.Name != "write" {
						t.Fatalf("step %d, call %d: got %q, want %q", step, i, got, value)
					}
				}
			}
		})
	}
}

func TestQwenMalformedToolDelimiterAndReuse(t *testing.T) {
	for _, test := range []struct{ name, bad, good string }{
		{"qwen3", `{"name":"  ","arguments":{}}`, `{"name":"ok","arguments":{}}`},
		{"qwen3-vl-instruct", `{"arguments":{}}`, `{"name":"ok","arguments":{}}`},
		{"qwen3-vl-instruct", `null`, `{"name":"ok","arguments":{}}`},
		{"qwen3-vl-thinking", `{"name":"  ","arguments":{}}`, `{"name":"ok","arguments":{}}`},
		{"qwen3-coder", "<function=write><parameter>missing</parameter></function>", "<function=ok></function>"},
		{"qwen3.5", "<function=write><parameter= >empty</parameter></function>", "<function=ok></function>"},
		{"qwen3.5", "<function=write><parameter=x>first</parameter><parameter=x>last</parameter></function>", "<function=ok></function>"},
		{"qwen3", `{"name":"read","arguments":{"value":"unclosed`, `{"name":"ok","arguments":{}}`},
		{"qwen3-vl-instruct", `{"name":"read","arguments":{"value":"unclosed`, `{"name":"ok","arguments":{}}`},
		{"qwen3-coder", "<function=read><parameter=value>unclosed", "<function=ok></function>"},
		{"qwen3.5", "<function=read></function><function=extra></function>", "<function=ok></function>"},
		{"qwen3-coder", "<function=read><function=extra></function></function>", "<function=ok></function>"},
		{"qwen3.5", "<function=read>unexpected text</function>", "<function=ok></function>"},
	} {
		t.Run(test.name, func(t *testing.T) {
			p := ParserForName(test.name)
			off := &api.ThinkValue{Value: false}
			p.Init(nil, nil, off)
			if _, _, calls, err := p.Add(toolOpenTag+test.bad+toolCloseTag, true); err == nil || len(calls) != 0 {
				t.Fatalf("malformed tool: calls=%v, err=%v", calls, err)
			}
			p.Init(nil, nil, off)
			_, _, calls, err := p.Add(toolOpenTag+test.good+toolCloseTag, true)
			if err != nil || len(calls) != 1 || calls[0].Function.Index != 0 || calls[0].Function.Name != "ok" {
				t.Fatalf("parser reuse: calls=%v, err=%v", calls, err)
			}
		})
	}
}

func TestQwenWhitespaceAfterToolCall(t *testing.T) {
	for _, name := range []string{"qwen3", "qwen3-vl-instruct", "qwen3-coder", "qwen3.5"} {
		t.Run(name, func(t *testing.T) {
			call := `<tool_call>{"name":"f","arguments":{}}</tool_call>`
			if name == "qwen3-coder" || name == "qwen3.5" {
				call = "<tool_call><function=f></function></tool_call>"
			}
			for _, tail := range []string{"", "after  "} {
				for _, chunks := range [][]string{{call + " \n\t" + tail}, {call, " ", "\n", "\t" + tail}, {call, " \n\t" + tail, ""}} {
					p := ParserForName(name)
					p.Init(nil, nil, &api.ThinkValue{Value: false})
					var text string
					var count int
					for i, chunk := range chunks {
						c, th, calls, err := p.Add(chunk, i == len(chunks)-1)
						if err != nil || th != "" {
							t.Fatalf("chunks %q: %q, %v", chunks, th, err)
						}
						count += len(calls)
						text += c
					}
					if text != tail || count != 1 {
						t.Fatalf("chunks %q: text=%q, calls=%d", chunks, text, count)
					}
				}
			}
		})
	}
}

func TestQwenTerminalWhitespaceAfterBufferedText(t *testing.T) {
	for _, name := range []string{"qwen3-coder", "qwen3.5", "qwen3", "qwen3-thinking", "qwen3-vl-instruct", "qwen3-vl-thinking"} {
		t.Run(name, func(t *testing.T) {
			p := ParserForName(name)
			p.Init(nil, nil, nil)
			for _, step := range []struct {
				input, want string
				done        bool
			}{
				{"first\n", "first", false},
				{"  ", "", false},
				{"next\u2003", "\n  next", false},
				{"\t", "", false},
				{"end \n", "\u2003\tend \n", true},
				{"", "", true},
			} {
				c, th, calls, err := p.Add(step.input, step.done)
				if c+th != step.want || err != nil || len(calls) != 0 || (p.HasThinkingSupport() && c != "") || (!p.HasThinkingSupport() && th != "") {
					t.Fatalf("input %q: content=%q thinking=%q calls=%v err=%v", step.input, c, th, calls, err)
				}
			}
		})
	}
}

func TestQwenJSONFinalText(t *testing.T) {
	for _, name := range []string{"qwen3", "qwen3-thinking", "qwen3-vl-instruct", "qwen3-vl-thinking"} {
		t.Run(name, func(t *testing.T) {
			for _, input := range []string{"answer <tool_", "answer \n", "code: x <"} {
				for split := 0; split <= len(input); split++ {
					p := ParserForName(name)
					p.Init(nil, nil, nil)
					var c, th string
					for i, chunk := range []string{input[:split], input[split:], ""} {
						text, thoughts, calls, err := p.Add(chunk, i > 0)
						if err != nil || len(calls) != 0 || i == 2 && text+thoughts != "" {
							t.Fatalf("split %d, terminal chunk %d: %q/%q %v %v", split, i, text, thoughts, calls, err)
						}
						c += text
						th += thoughts
					}
					if c+th != input || (th != "") != strings.HasSuffix(name, "-thinking") {
						t.Fatalf("split %d, input=%q: content=%q, thinking=%q", split, input, c, th)
					}
				}
			}
		})
	}
}

func TestQwen3SplitOpeningWhitespace(t *testing.T) {
	p := ParserForName("qwen3-thinking")
	p.Init(nil, nil, nil)
	p.Add("<think>", false)
	c, th, _, err := p.Add("\n  reason</think>answer", true)
	if err != nil || c != "answer" || th != "reason" {
		t.Fatalf("content=%q, thinking=%q, err=%v", c, th, err)
	}
}

func TestQwenLongToolCallChunkBoundaries(t *testing.T) {
	payload := strings.Repeat("ação 🙂 </tool_callx> </tool_ ", 512)
	input := "before<tool_call><function=write><parameter=content>" + payload +
		"</parameter></function></tool_call>between<tool_call><function=next>" +
		"<parameter=value>ok</parameter></function></tool_call>after"
	for _, name := range []string{"qwen3-coder", "qwen3.5"} {
		for _, size := range []int{1, 3, 11, 32, 4096, len(input)} {
			t.Run(fmt.Sprintf("%s/%d", name, size), func(t *testing.T) {
				parser := ParserForName(name)
				parser.Init(nil, nil, &api.ThinkValue{Value: false})
				var text strings.Builder
				var calls []api.ToolCall
				for start := 0; start < len(input); start += size {
					end := min(start+size, len(input))
					content, thinking, got, err := parser.Add(input[start:end], end == len(input))
					if err != nil || thinking != "" {
						t.Fatalf("Add at %d: thinking=%q, err=%v", start, thinking, err)
					}
					text.WriteString(content)
					calls = append(calls, got...)
				}
				if text.String() != "beforebetweenafter" || len(calls) != 2 {
					t.Fatalf("content=%q, calls=%d", text.String(), len(calls))
				}
				want := []api.ToolCall{
					{Function: api.ToolCallFunction{Name: "write", Arguments: testArgs(map[string]any{"content": payload}), Index: 0}},
					{Function: api.ToolCallFunction{Name: "next", Arguments: testArgs(map[string]any{"value": "ok"}), Index: 1}},
				}
				for i := range want {
					if !toolCallEqual(calls[i], want[i]) {
						t.Fatalf("call %d differs from the complete tool arguments", i)
					}
				}
			})
		}
	}
}

func TestQwenCoderInitDiscardsIncompletePreviousStream(t *testing.T) {
	for _, previous := range []string{"<tool_", "<tool_call><function=abandoned>" + strings.Repeat("x", 4096)} {
		parser := &Qwen3CoderParser{}
		parser.Init(nil, nil, nil)
		if _, _, _, err := parser.Add(previous, false); err != nil {
			t.Fatal(err)
		}
		parser.Init(nil, nil, nil)
		content, _, calls, err := parser.Add("new answer<tool_call><function=current></function></tool_call>", true)
		if err != nil || content != "new answer" || len(calls) != 1 || calls[0].Function.Name != "current" || calls[0].Function.Index != 0 {
			t.Fatalf("previous stream leaked after Init: content=%q, calls=%v, err=%v", content, calls, err)
		}
	}
}

func TestQwenToolStreamEmptyFinalChunk(t *testing.T) {
	for _, name := range []string{"qwen3-coder", "qwen3.5"} {
		for _, suffix := range []string{"answer \n", "answer <tool_", "<tool_call><function=incomplete>"} {
			t.Run(name+"/"+suffix, func(t *testing.T) {
				parser := ParserForName(name)
				parser.Init(nil, nil, &api.ThinkValue{Value: false})
				content, _, calls, err := parser.Add(suffix, false)
				if err != nil || len(calls) != 0 {
					t.Fatalf("nonterminal chunk: calls=%v, err=%v", calls, err)
				}
				tail, _, calls, err := parser.Add("", true)
				if err != nil || len(calls) != 0 || content+tail != suffix {
					t.Fatalf("terminal chunk lost content: got=%q, want=%q, calls=%v, err=%v", content+tail, suffix, calls, err)
				}
			})
		}
	}
}

func TestQwenToolBatchBoundaries(t *testing.T) {
	const first = "<tool_call><function=read><parameter=file>a.go</parameter></function></tool_call>"
	const second = "<tool_call><function=write><parameter=text>\r\n東京 🙂\r\n</parameter></function></tool_call>"
	const input = "before \n" + first + "\u3000between\t" + second + " after <tool_"
	for split := 0; split <= len(input); split++ {
		p := &Qwen3CoderParser{}
		p.Init(nil, nil, nil)
		var text string
		var calls []api.ToolCall
		for i, chunk := range []string{input[:split], input[split:], ""} {
			content, thinking, batch, err := p.Add(chunk, i == 2)
			if err != nil || thinking != "" {
				t.Fatalf("split %d, chunk %d: thinking=%q err=%v", split, i, thinking, err)
			}
			text += content
			calls = append(calls, batch...)
		}
		if text != "beforebetweenafter <tool_" || len(calls) != 2 || calls[0].Function.Name != "read" ||
			calls[0].Function.Index != 0 || calls[1].Function.Name != "write" || calls[1].Function.Index != 1 {
			t.Fatalf("split %d: text=%q calls=%v", split, text, calls)
		}
		if v, _ := calls[1].Function.Arguments.Get("text"); v != "東京 🙂" {
			t.Fatalf("split %d: text argument=%q", split, v)
		}
	}
	// A malformed later call must still suppress the complete batch.
	p := &Qwen3CoderParser{}
	p.Init(nil, nil, nil)
	if c, _, calls, err := p.Add(first+"between<tool_call><function=bad></tool_call>", true); err == nil || calls != nil || c != "" {
		t.Fatalf("partial batch escaped: text=%q calls=%v err=%v", c, calls, err)
	}
}

func BenchmarkQwenToolBatch(b *testing.B) {
	const call = "<tool_call><function=read><parameter=file>example.go</parameter></function></tool_call>"
	for _, tc := range []struct {
		name         string
		input        string
		count, chunk int
	}{
		{"Single", call, 1, len(call)},
		{"Parallel", strings.Repeat(call+"\n", 8), 8, 8 * (len(call) + 1)},
		{"Streamed", strings.Repeat(call+"\n", 8), 8, 16},
	} {
		b.Run(tc.name, func(b *testing.B) {
			p := &Qwen3CoderParser{}
			b.SetBytes(int64(len(tc.input)))
			b.ReportAllocs()
			for b.Loop() {
				p.Init(nil, nil, nil)
				count := 0
				for start := 0; start < len(tc.input); start += tc.chunk {
					end := min(start+tc.chunk, len(tc.input))
					_, _, calls, err := p.Add(tc.input[start:end], end == len(tc.input))
					if err != nil {
						b.Fatal(err)
					}
					count += len(calls)
				}
				if count != tc.count {
					b.Fatalf("got %d calls, want %d", count, tc.count)
				}
			}
		})
	}
}

func BenchmarkQwenStreamedToolCall(b *testing.B) {
	for _, name := range []string{"qwen3-coder", "qwen3.5"} {
		for _, size := range []int{8 << 10, 64 << 10, 256 << 10} {
			b.Run(fmt.Sprintf("%s/%dKiB", name, size>>10), func(b *testing.B) {
				payload := strings.Repeat("abcdefgh", size/8)
				input := "<tool_call><function=write><parameter=content>" + payload + "</parameter></function></tool_call>"
				b.SetBytes(int64(len(input)))
				b.ReportAllocs()
				b.ResetTimer()
				for b.Loop() {
					parser := ParserForName(name)
					parser.Init(nil, nil, &api.ThinkValue{Value: false})
					count := 0
					for start := 0; start < len(input); start += 32 {
						end := min(start+32, len(input))
						_, _, calls, err := parser.Add(input[start:end], end == len(input))
						if err != nil {
							b.Fatal(err)
						}
						count += len(calls)
					}
					if count != 1 {
						b.Fatalf("got %d complete tool calls", count)
					}
				}
			})
		}
	}
}

func TestQwenJSONMissingToolClose(t *testing.T) {
	for _, name := range []string{"qwen3", "qwen3-vl-instruct"} {
		t.Run(name, func(t *testing.T) {
			for _, suffix := range []string{"", `{"name":"lookup"`, `{"name":"lookup","arguments":{}}`} {
				p := ParserForName(name)
				p.Init(nil, nil, nil)
				if _, _, calls, err := p.Add(toolOpenTag+suffix, false); err != nil || len(calls) != 0 {
					t.Fatalf("early dispatch: %v %v", calls, err)
				}
				if _, _, calls, err := p.Add("", true); err == nil || len(calls) != 0 {
					t.Errorf("incomplete call %q: %v %v", suffix, calls, err)
				}
			}
		})
	}
}
