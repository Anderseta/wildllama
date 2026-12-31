package parsers

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

var streamedToolFormats = []struct{ parser, prefix, suffix, close string }{
	{"qwen3", `<tool_call>{"name":"write","arguments":{"value":"`, `"}}`, "</tool_call>"},
	{"laguna", `<tool_call>{"name":"write","arguments":{"value":"`, `"}}`, "</tool_call>"},
	{"qwen3-vl-instruct", `<tool_call>{"name":"write","arguments":{"value":"`, `"}}`, "</tool_call>"},
	{"glm-4.7", "<tool_call>write<arg_key>value</arg_key><arg_value>", "</arg_value>", "</tool_call>"},
	{"gemma4", `<|tool_call>call:write{value:<|"|>`, `<|"|>}`, "<tool_call|>"},
	{"functiongemma", `<start_function_call>call:write{value:<escape>`, `<escape>}`, "<end_function_call>"},
	{"cohere", `<|START_ACTION|>[{"tool_name":"write","parameters":{"value":"`, `"}}]`, "<|END_ACTION|>"},
}

func TestStreamedToolTerminatorSplits(t *testing.T) {
	off := &api.ThinkValue{Value: false}
	for _, f := range streamedToolFormats {
		t.Run(f.parser, func(t *testing.T) {
			value := "not a delimiter " + f.close[:len(f.close)-1] + "x"
			for i := 0; i <= len(f.close); i++ {
				p := ParserForName(f.parser)
				p.Init(nil, nil, off)
				var calls []api.ToolCall
				for _, s := range []string{f.prefix, value, f.suffix + f.close[:i], f.close[i:], f.prefix + "ok" + f.suffix + f.close} {
					text, thinking, got, err := p.Add(s, false)
					if text != "" || thinking != "" || err != nil {
						t.Fatalf("split %d: %q, %q, %v", i, text, thinking, err)
					}
					calls = append(calls, got...)
				}
				if len(calls) != 2 {
					t.Fatalf("split %d: %d calls", i, len(calls))
				}
				for j, want := range []string{value, "ok"} {
					got, _ := calls[j].Function.Arguments.Get("value")
					if got != want || calls[j].Function.Name != "write" || calls[j].Function.Index != j {
						t.Fatalf("split %d, call %d: %#v", i, j, calls[j])
					}
				}
			}
		})
	}
}

func TestToolParserReuseAfterIncompleteCall(t *testing.T) {
	off := &api.ThinkValue{Value: false}
	for _, f := range streamedToolFormats {
		t.Run(f.parser, func(t *testing.T) {
			p := ParserForName(f.parser)
			p.Init(nil, nil, off)
			if _, _, _, err := p.Add(f.prefix+"abandoned", false); err != nil {
				t.Fatal(err)
			}
			p.Init(nil, nil, off)
			text, thinking, calls, err := p.Add(f.prefix+"fresh"+f.suffix+f.close, true)
			if err != nil || text != "" || thinking != "" || len(calls) != 1 {
				t.Fatalf("reused parser returned %q, %q, %v, %v", text, thinking, calls, err)
			}
			if value, _ := calls[0].Function.Arguments.Get("value"); value != "fresh" || calls[0].Function.Index != 0 {
				t.Fatalf("unexpected call: %#v", calls[0])
			}
		})
	}
}

func TestFunctionGemmaContentBetweenCallsInOneChunk(t *testing.T) {
	p := ParserForName("functiongemma")
	p.Init(nil, nil, nil)
	call := "<start_function_call>call:write{}<end_function_call>"
	text, _, calls, err := p.Add("before"+call+"between"+call+"after", true)
	if err != nil || text != "beforebetweenafter" || len(calls) != 2 {
		t.Fatalf("got %q, %v, %v", text, calls, err)
	}
}

func TestFunctionGemmaUnmatchedEscape(t *testing.T) {
	p := ParserForName("functiongemma")
	p.Init(nil, nil, nil)
	_, _, calls, err := p.Add("<start_function_call>call:write{value:<escape>}<end_function_call>", true)
	if err != nil || len(calls) != 1 {
		t.Fatalf("got %v, %v", calls, err)
	}
	if value, _ := calls[0].Function.Arguments.Get("value"); value != "<escape>" {
		t.Fatalf("incomplete escape returned %q", value)
	}
}

func TestGemmaMixedStringSyntaxPreservesLiteralToolContent(t *testing.T) {
	raw := `{raw:"say \"hi\", key: raw",nested:{value:<|"|>quote", path:C:\tmp, {key: 1},
line2<|"|>},list:[<|"|>x<|"|>,"y"]}`
	got := gemma4ArgsToJSON(raw)
	var out struct {
		Raw    string
		Nested struct{ Value string }
		List   []string
	}
	if err := json.Unmarshal([]byte(got), &out); err != nil {
		t.Fatal(err)
	}
	if out.Raw != `say "hi", key: raw` || out.Nested.Value != "quote\", path:C:\\tmp, {key: 1},\nline2" || len(out.List) != 2 || out.List[0] != "x" || out.List[1] != "y" {
		t.Fatalf("unexpected decoded values: %#v", out)
	}
}

func TestBatchedToolsAfterThinkingAtEverySplit(t *testing.T) {
	const jsonCall = "<tool_call> \n" + `{"name":"write","arguments":{"value":"ação </tool_call> 🌍"}}` + "\n </tool_call>"
	const gemmaCall = `<|tool_call>call:write{value:<|"|>ação 🌍<|"|>}<tool_call|>`
	for _, tc := range []struct{ name, reasoning, call, value string }{
		{"qwen3-thinking", "why\u2003</think>", jsonCall, "ação </tool_call> 🌍"},
		{"qwen3-vl-thinking", "why\u2003</think>", jsonCall, "ação </tool_call> 🌍"},
		{"glm-4.7", "why\u2003</think>", "<tool_call> \nwrite<arg_key>value</arg_key><arg_value>ação </tool_call> 🌍</arg_value></tool_call>", "ação </tool_call> 🌍"},
		{"nemotron-3-nano", "<think>\nwhy\u2003</think>", "<tool_call><function=write><parameter=value>ação </tool_call> 🌍</parameter></function></tool_call>", "ação </tool_call> 🌍"},
		{"gemma4", "<|channel>thought\nwhy\u2003<channel|>", gemmaCall + "\n<tool_call|> <|tool_response>", "ação 🌍"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			input := tc.reasoning + "first" + tc.call + "\t" + tc.call + "middle" + tc.call + "end<"
			p := ParserForName(tc.name)
			for split := 0; split <= len(input); split++ {
				p.Init(nil, nil, &api.ThinkValue{Value: true})
				var text, thoughts string
				var calls []api.ToolCall
				for i, chunk := range []string{input[:split], input[split:], ""} {
					c, th, batch, err := p.Add(chunk, i == 2)
					if err != nil {
						t.Fatalf("split %d: %v", split, err)
					}
					text += c
					thoughts += th
					calls = append(calls, batch...)
				}
				if text != "firstmiddleend<" || thoughts != "why" || len(calls) != 3 {
					t.Fatalf("split %d: text %q, thinking %q, %d calls", split, text, thoughts, len(calls))
				}
				for i, call := range calls {
					value, _ := call.Function.Arguments.Get("value")
					if call.Function.Name != "write" || call.Function.Index != i || value != tc.value {
						t.Fatalf("split %d, call %d: %+v", split, i, call)
					}
				}
			}
		})
	}
}

func TestReasoningDeltasAroundTags(t *testing.T) {
	for _, name := range []string{"glm-4.7", "nemotron-3-nano"} {
		t.Run(name, func(t *testing.T) {
			p := ParserForName(name)
			p.Init(nil, nil, nil)
			steps := []struct{ input, text, thinking string }{
				{"one ", "", "one"},
				{"\t", "", ""},
				{"\u2003", "", ""},
				{"two\n", "", " \t\u2003two"},
				{"</th", "", ""},
				{"ree ", "", "\n</three"},
				{"\t</th", "", ""},
				{"ink>\n", "", ""},
				{"  answer ", "answer", ""},
				{" \u2003", "", ""},
				{"<tool_", "", ""},
				{"example> ", "  \u2003<tool_example>", ""},
				{"done\n", " done\n", ""},
			}
			for i, step := range steps {
				text, thinking, calls, err := p.Add(step.input, i == len(steps)-1)
				if text != step.text || thinking != step.thinking || len(calls) != 0 || err != nil {
					t.Fatalf("delta %d: got text %q, thinking %q, calls %v, error %v", i, text, thinking, calls, err)
				}
			}
		})
	}
}

func BenchmarkReasoningStream(b *testing.B) {
	enabled := &api.ThinkValue{Value: true}
	for _, name := range []string{"glm-4.7", "nemotron-3-nano", "deepseek3", "cogito"} {
		b.Run(name+"/text", func(b *testing.B) {
			p := ParserForName(name)
			chunks := []string{"a", " small", " step", " ", "🌍", "\n"}
			b.ReportAllocs()
			for b.Loop() {
				p.Init(nil, nil, enabled)
				n := 0
				for range 128 {
					for _, chunk := range chunks {
						_, reasoning, _, _ := p.Add(chunk, false)
						n += len(reasoning)
					}
				}
				text, reasoning, calls, err := p.Add("</think>done", true)
				if n != 128*len("a small step 🌍\n")-1 || text != "done" || reasoning != "" || len(calls) != 0 || err != nil {
					b.Fatalf("got %d reasoning bytes, %q/%q, %v, %v", n, text, reasoning, calls, err)
				}
			}
		})
		b.Run(name+"/spaces", func(b *testing.B) {
			p := ParserForName(name)
			b.ReportAllocs()
			for b.Loop() {
				p.Init(nil, nil, enabled)
				p.Add("begin", false)
				for range 512 {
					p.Add("    ", false)
				}
				text, reasoning, calls, err := p.Add("</think>done", true)
				if text != "done" || reasoning != "" || len(calls) != 0 || err != nil {
					b.Fatalf("got %q/%q, %v, %v", text, reasoning, calls, err)
				}
			}
		})
	}
}

func BenchmarkParserToolBatch(b *testing.B) {
	for _, f := range streamedToolFormats {
		switch f.parser {
		case "qwen3", "qwen3-vl-instruct", "gemma4", "glm-4.7":
		default:
			continue
		}
		b.Run(f.parser, func(b *testing.B) {
			call := f.prefix + strings.Repeat("abcdefgh", 128) + f.suffix + f.close
			input := strings.Repeat(call+"\n", 32)
			p := ParserForName(f.parser)
			var think *api.ThinkValue
			if f.parser == "glm-4.7" {
				think = &api.ThinkValue{Value: false}
			}
			b.ReportAllocs()
			for b.Loop() {
				p.Init(nil, nil, think)
				c, th, calls, err := p.Add(input, true)
				if err != nil || len(calls) != 32 || c != "" || th != "" {
					b.Fatalf("got %d calls, %q/%q, %v", len(calls), c, th, err)
				}
			}
		})
	}
}

func BenchmarkGemma4TextStream(b *testing.B) {
	for _, prefix := range []string{"", "<|channel>thought\n"} {
		name := "content"
		if prefix != "" {
			name = "thinking"
		}
		b.Run(name, func(b *testing.B) {
			p := ParserForName("gemma4")
			enabled := &api.ThinkValue{Value: true}
			chunks := []string{"a", " small", " step", " ", "🌍", "\n"}
			b.ReportAllocs()
			for b.Loop() {
				p.Init(nil, nil, enabled)
				p.Add(prefix, false)
				for range 128 {
					for _, chunk := range chunks {
						p.Add(chunk, false)
					}
				}
				p.Add("", true)
			}
		})
	}
}

func TestQwenTextSplitWithinRune(t *testing.T) {
	for _, name := range []string{"qwen3.5", "qwen3-coder", "qwen3-thinking", "qwen3-vl-thinking"} {
		t.Run(name, func(t *testing.T) {
			p := ParserForName(name)
			p.Init(nil, nil, nil)
			input := "aÃ§Ã£o ðŸ™‚!"
			var content, thinking strings.Builder
			for i := range len(input) {
				delta := input[i : i+1]
				if delta[0] >= 0x80 && plainQwenDelta(delta) {
					t.Fatalf("partial rune bypassed parser: %x", delta)
				}
				c, th, calls, err := p.Add(delta, i == len(input)-1)
				if err != nil || len(calls) != 0 {
					t.Fatalf("byte %d: calls=%v, err=%v", i, calls, err)
				}
				content.WriteString(c)
				thinking.WriteString(th)
			}
			if name == "qwen3-coder" {
				if content.String() != input || thinking.Len() != 0 {
					t.Fatalf("incorrect content: %q, %q", content.String(), thinking.String())
				}
			} else if thinking.String() != input || content.Len() != 0 {
				t.Fatalf("incorrect thinking: %q, %q", content.String(), thinking.String())
			}
		})
	}
}

func TestQwenHeldWhitespacePerDelta(t *testing.T) {
	for _, name := range []string{"qwen3-coder", "qwen3.5", "qwen3-thinking", "qwen3-vl-thinking"} {
		t.Run(name, func(t *testing.T) {
			p := ParserForName(name)
			p.Init(nil, nil, nil)
			for _, step := range []struct{ input, output string }{
				{"begin", "begin"}, {" \t", ""}, {"\u2003", ""}, {"line\n", " \t\u2003line"},
				{"  ", ""}, {"next ", "\n  next"}, {"<", ""}, {"xyz", " <xyz"},
				{"\n", ""}, {"<", ""}, {"tool_", ""}, {"call>", ""},
			} {
				c, th, calls, err := p.Add(step.input, false)
				if err != nil || len(calls) != 0 || c+th != step.output {
					t.Fatalf("%q: content=%q thinking=%q calls=%v err=%v; want %q", step.input, c, th, calls, err, step.output)
				}
				if (name == "qwen3-coder" && th != "") || (name != "qwen3-coder" && c != "") {
					t.Fatalf("%q emitted in wrong channel", step.input)
				}
			}
		})
	}
}

func BenchmarkChunkedToolArguments(b *testing.B) {
	// The closing delimiter usually arrives thousands of deltas after the call starts.
	const chunkSize = 16
	value := strings.Repeat("abcde", 13000)
	for _, f := range streamedToolFormats {
		b.Run(f.parser, func(b *testing.B) {
			input := f.prefix + value + f.suffix + f.close
			b.SetBytes(int64(len(input)))
			for b.Loop() {
				p := ParserForName(f.parser)
				p.Init(nil, nil, &api.ThinkValue{Value: false})
				n := 0
				for start := 0; start < len(input); start += chunkSize {
					end := min(start+chunkSize, len(input))
					_, _, calls, err := p.Add(input[start:end], end == len(input))
					if err != nil {
						b.Fatal(err)
					}
					n += len(calls)
				}
				if n != 1 {
					b.Fatalf("got %d calls", n)
				}
			}
		})
	}
}

func TestBatchedToolsKeepIncompleteSuffix(t *testing.T) {
	tools := []api.Tool{tool("write", map[string]api.ToolProperty{
		"content": {Type: api.PropertyType{"string"}},
	})}
	for _, name := range []string{"qwen3.5", "glimmer"} {
		t.Run(name, func(t *testing.T) {
			p := ParserForName(name)
			p.Init(tools, nil, &api.ThinkValue{Value: false})
			block := func(value string) string {
				if name == "glimmer" {
					return "<|start|>assistant to=write<|message|>" + glimmerTestATEM("write", `<atem:parameter name="content">`+value+`</atem:parameter>`) + "<|eom|>"
				}
				return "<tool_call><function=write><parameter=content>" + value + "</parameter></function></tool_call>\n"
			}
			const literal = "literal </atem:function_calls> </tool_call> 👋"
			last := block(literal)
			split := strings.Index(last, "👋") + 1
			first := block("a") + block("b") + last[:split]
			text, thinking, calls, err := p.Add(first, false)
			if err != nil || text != "" || thinking != "" || len(calls) != 2 {
				t.Fatalf("first delta: %q %q %v %v", text, thinking, calls, err)
			}
			text, thinking, rest, err := p.Add(last[split:], true)
			if err != nil || text != "" || thinking != "" || len(rest) != 1 {
				t.Fatalf("second delta: %q %q %v %v", text, thinking, rest, err)
			}
			for i, call := range append(calls, rest...) {
				want := []string{"a", "b", literal}[i]
				value, ok := call.Function.Arguments.Get("content")
				if !ok || value != want || call.Function.Index != i || call.Function.Name != "write" {
					t.Fatalf("call %d: got %v, want write(%q)", i, call, want)
				}
			}
		})
	}
}

func BenchmarkBatchedToolCalls(b *testing.B) {
	tools := []api.Tool{tool("write", map[string]api.ToolProperty{
		"content": {Type: api.PropertyType{"string"}},
	})}
	value := strings.Repeat("abcd", 1024)
	for _, test := range []struct{ name, block string }{
		{"qwen3.5", "<tool_call><function=write><parameter=content>" + value + "</parameter></function></tool_call>\n"},
		{"glimmer", "<|start|>assistant to=write<|message|>" + glimmerTestATEM("write", `<atem:parameter name="content">`+value+`</atem:parameter>`) + "<|eom|>"},
	} {
		b.Run(test.name, func(b *testing.B) {
			const count = 16
			input := strings.Repeat(test.block, count)
			b.ReportAllocs()
			b.SetBytes(int64(len(input)))
			for b.Loop() {
				p := ParserForName(test.name)
				p.Init(tools, nil, &api.ThinkValue{Value: false})
				if _, _, calls, err := p.Add(input, true); err != nil || len(calls) != count {
					b.Fatalf("got %d calls, err=%v", len(calls), err)
				}
			}
		})
	}
}

func BenchmarkStreamedCodeTool(b *testing.B) {
	tools := []api.Tool{tool("write", map[string]api.ToolProperty{
		"content": {Type: api.PropertyType{"string"}},
	})}
	body := strings.Repeat("if x < limit && y > 0 { return GetValue(x) }\n", 1536)
	for _, test := range []struct{ name, input string }{
		{"qwen3.5", "<tool_call><function=write><parameter=content>\n" + body + "\n</parameter></function></tool_call>"},
		{"glm-4.7", "<tool_call>write<arg_key>content</arg_key><arg_value>\n" + body + "\n</arg_value></tool_call>"},
		{"glimmer", " to=write<|message|>" + glimmerTestATEM("write", "<atem:parameter name=\"content\">"+body+"</atem:parameter>")},
	} {
		b.Run(test.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(test.input)))
			for b.Loop() {
				p := ParserForName(test.name)
				p.Init(tools, nil, &api.ThinkValue{Value: false})
				var calls []api.ToolCall
				for start := 0; start < len(test.input); start += 16 {
					end := min(start+16, len(test.input))
					_, _, got, err := p.Add(test.input[start:end], end == len(test.input))
					if err != nil {
						b.Fatal(err)
					}
					calls = append(calls, got...)
				}
				if len(calls) != 1 {
					b.Fatalf("got %d tool calls", len(calls))
				}
				if value, ok := calls[0].Function.Arguments.Get("content"); !ok || value != body {
					b.Fatal("tool argument changed")
				}
			}
		})
	}
}

func TestMarkupDeltasHoldOnlyPossibleControls(t *testing.T) {
	for _, name := range []string{"qwen3.5", "qwen3-thinking", "qwen3-vl-thinking", "qwen3-coder", "glm-4.7", "nemotron-3-nano"} {
		t.Run(name, func(t *testing.T) {
			p := ParserForName(name)
			p.Init(nil, nil, nil)
			for _, step := range []struct{ chunk, emit string }{
				{"start", "start"}, {" <div> ", " <div>"}, {"<", ""}, {" ", " <"},
				{"x < y</div>\t<", " x < y</div>"}, {"<", "\t<"}, {"tag> ", "<tag>"},
				{" <p>ação</p> <", "  <p>ação</p>"}, {"/tag>\n", " </tag>"},
			} {
				text, thought, calls, err := p.Add(step.chunk, false)
				if err != nil || len(calls) != 0 || text+thought != step.emit || (name == "qwen3-coder" && thought != "") || (name != "qwen3-coder" && text != "") {
					t.Fatalf("chunk %q: got %q/%q, calls=%v err=%v, want %q", step.chunk, text, thought, calls, err, step.emit)
				}
			}
			if name != "qwen3-coder" {
				for _, part := range []string{"</", "thi", "nk>"} {
					if c, th, calls, err := p.Add(part, false); err != nil || c+th != "" || len(calls) != 0 {
						t.Fatalf("split close %q: %q/%q %v %v", part, c, th, calls, err)
					}
				}
			}
			if c, th, calls, err := p.Add("next <tool_", true); err != nil || !strings.HasSuffix(c, "next <tool_") || th != "" || len(calls) != 0 {
				t.Fatalf("partial opener at EOF: %q/%q %v %v", c, th, calls, err)
			}
		})
	}
}

func TestGlimmerMarkupBeforeSplitChannel(t *testing.T) {
	p := ParserForName("glimmer")
	p.Init([]api.Tool{tool("write", nil)}, nil, nil)
	for _, step := range []struct{ chunk, text, thought string }{
		{" to=self<|message|>", "", ""}, {"x < y", "", "x < y"}, {" <b><", "", " <b>"},
		{"|start|>assistant to=user<|message|>", "", ""}, {"<div>ção", "<div>ção", ""},
		{"</div><", "</div>", ""}, {"|eot|>", "", ""},
	} {
		c, th, calls, err := p.Add(step.chunk, false)
		if err != nil || len(calls) != 0 || c != step.text || th != step.thought {
			t.Fatalf("chunk %q: got %q/%q, calls=%v err=%v", step.chunk, c, th, calls, err)
		}
	}
}

func BenchmarkStreamedMarkup(b *testing.B) {
	chunks := []string{" <div", " class=", "\"abc\">", "x", " < ", "y", "</div>", "\n", "    ", "<", "p>", "Olá", "</p>"}
	for _, name := range []string{"qwen3.5", "qwen3-coder", "qwen3-vl-instruct", "glm-4.7", "nemotron-3-nano", "glimmer"} {
		b.Run(name, func(b *testing.B) {
			p := ParserForName(name)
			prefix := "begin"
			if name == "glimmer" {
				prefix = " to=user<|message|>begin"
			}
			want := len("begin") + 64*len(strings.Join(chunks, ""))
			b.ReportAllocs()
			for b.Loop() {
				p.Init(nil, nil, nil)
				c, th, _, _ := p.Add(prefix, false)
				n := len(c) + len(th)
				for range 64 {
					for _, chunk := range chunks {
						c, th, _, _ := p.Add(chunk, false)
						n += len(c) + len(th)
					}
				}
				c, th, calls, err := p.Add("", true)
				if err != nil || len(calls) != 0 || n+len(c)+len(th) != want {
					b.Fatalf("unexpected markup output (bytes=%d, calls=%v, err=%v)", n, calls, err)
				}
			}
		})
	}
}

func BenchmarkQwenTextDelta(b *testing.B) {
	for _, name := range []string{"qwen3.5", "qwen3-coder", "qwen3", "qwen3-vl-instruct"} {
		b.Run(name, func(b *testing.B) {
			p := ParserForName(name)
			p.Init(nil, nil, nil)
			for b.Loop() {
				c, th, _, err := p.Add(" cafÃ©", false)
				if c+th != " cafÃ©" || err != nil {
					b.Fatal(c, th, err)
				}
			}
		})
	}
}

func BenchmarkQwenCodeWhitespace(b *testing.B) {
	for _, name := range []string{"qwen3-coder", "qwen3.5"} {
		b.Run(name, func(b *testing.B) {
			p := ParserForName(name)
			p.Init(nil, nil, nil)
			p.Add("begin", false)
			chunks := []string{"\n", "    ", "if", " ready", ":", "\n", "    ", "    ", "return", " value"}
			b.ReportAllocs()
			for b.Loop() {
				for _, chunk := range chunks {
					if _, _, _, err := p.Add(chunk, false); err != nil {
						b.Fatal(err)
					}
				}
			}
		})
	}
}

// DeepSeek and Cogito delimit individual calls inside an outer block.
var nestedTools = []struct{ parser, callOpen, callArgsEnd, outputsOpen, outputsClose, visibleOutput string }{
	{"deepseek3", deepseekToolCallBeginTag + "write" + deepseekToolSepTag + `{"value":"`, `"}`, deepseekToolOutputBeginTag, deepseekToolOutputEndTag, "result"},
	{"cogito", cogitoToolCallBeginTag + "function" + cogitoToolSepTag + "write\n```json\n" + `{"value":"`, "\"}\n```", cogitoToolOutputsBeginTag + cogitoToolOutputBeginTag, cogitoToolOutputEndTag + cogitoToolOutputsEndTag, ""},
}

func TestNestedToolDelimitersAndReuse(t *testing.T) {
	for _, f := range nestedTools {
		t.Run(f.parser, func(t *testing.T) {
			p := ParserForName(f.parser)
			p.Init(nil, nil, nil)
			p.Add(deepseekToolCallsBeginTag+"abandoned", false)
			p.Init(nil, nil, nil)
			// Split every byte, including the multibyte delimiters. An invalid
			// first call must allow a later valid sibling in the same block.
			text, _, _, _ := p.Add(deepseekToolCallsBeginTag, false)
			if text != "" {
				t.Fatalf("previous request leaked into content: %q", text)
			}
			stream := deepseekToolCallBeginTag + "invalid" + deepseekToolCallEndTag + f.callOpen + "aÃ§Ã£o" + f.callArgsEnd + deepseekToolCallEndTag + deepseekToolCallsEndTag
			var calls []api.ToolCall
			for i := range len(stream) {
				c, th, got, err := p.Add(stream[i:i+1], false)
				if err != nil || c != "" || th != "" {
					t.Fatalf("byte %d: %q, %q, %v", i, c, th, err)
				}
				calls = append(calls, got...)
			}
			if len(calls) != 1 || calls[0].Function.Name != "write" || calls[0].Function.Index != 0 {
				t.Fatalf("unexpected calls: %#v", calls)
			}
			if v, _ := calls[0].Function.Arguments.Get("value"); v != "aÃ§Ã£o" {
				t.Fatalf("argument: %v", v)
			}
			p.Add(f.outputsOpen+"result", false)
			var result strings.Builder
			for i := range len(f.outputsClose) {
				c, _, _, _ := p.Add(f.outputsClose[i:i+1], false)
				result.WriteString(c)
			}
			c, _, _, _ := p.Add("after", true)
			if result.String() != f.visibleOutput || c != "after" {
				t.Fatalf("tool output or trailing text: %q, %q", result.String(), c)
			}
		})
	}
}

func TestNestedToolsAfterThinkingAtEverySplit(t *testing.T) {
	for _, f := range nestedTools {
		t.Run(f.parser, func(t *testing.T) {
			p := ParserForName(f.parser)
			value := "ação " + deepseekToolCallsEndTag + " 🌍 " + deepseekToolCallEndTag
			item := f.callOpen + value + f.callArgsEnd + deepseekToolCallEndTag
			batch := deepseekToolCallsBeginTag + item + "\n" + item + deepseekToolCallsEndTag
			input := "why\u2003</think>first" + batch + f.outputsOpen + "result" + f.outputsClose + "next" + batch + "end<"
			for i := 0; i <= len(input); i++ {
				p.Init(nil, nil, &api.ThinkValue{Value: true})
				var text, thought string
				var calls []api.ToolCall
				for j, part := range []string{input[:i], input[i:], ""} {
					c, th, got, err := p.Add(part, j == 2)
					if err != nil {
						t.Fatalf("split %d: %v", i, err)
					}
					text += c
					thought += th
					calls = append(calls, got...)
				}
				if text != "first"+f.visibleOutput+"nextend<" || thought != "why" || len(calls) != 4 {
					t.Fatalf("split %d: %q/%q, %d calls", i, text, thought, len(calls))
				}
				for j, call := range calls {
					v, _ := call.Function.Arguments.Get("value")
					if call.Function.Name != "write" || call.Function.Index != j || v != value {
						t.Fatalf("split %d, call %d: %+v", i, j, call)
					}
				}
			}
		})
	}
}

func TestNestedReasoningWhitespace(t *testing.T) {
	for _, f := range nestedTools {
		t.Run(f.parser, func(t *testing.T) {
			p := ParserForName(f.parser)
			p.Init(nil, nil, &api.ThinkValue{Value: true})
			steps := []struct{ chunk, want string }{
				{"begin ", "begin"}, {"\t", ""}, {"\u2003", ""}, {"", ""},
				{"step\n", " \t\u2003step"}, {"</thi", ""}, {"s", "\n</this"},
				{"last ", "last"},
			}
			for i, step := range steps {
				c, th, calls, err := p.Add(step.chunk, i == len(steps)-1)
				if c != "" || th != step.want || len(calls) != 0 || err != nil {
					t.Fatalf("step %d: got %q/%q, %v, %v", i, c, th, calls, err)
				}
			}
		})
	}
}

func BenchmarkNestedToolBatch(b *testing.B) {
	for _, f := range nestedTools {
		b.Run(f.parser, func(b *testing.B) {
			item := f.callOpen + strings.Repeat("abcd", 256) + f.callArgsEnd + deepseekToolCallEndTag
			input := deepseekToolCallsBeginTag + strings.Repeat(item+"\n", 32) + deepseekToolCallsEndTag
			p := ParserForName(f.parser)
			b.ReportAllocs()
			for b.Loop() {
				p.Init(nil, nil, nil)
				c, th, calls, err := p.Add(input, true)
				if err != nil || c != "" || th != "" || len(calls) != 32 {
					b.Fatalf("%q/%q, %d calls, %v", c, th, len(calls), err)
				}
			}
		})
	}
}

func BenchmarkNestedToolArguments(b *testing.B) {
	value := strings.Repeat("abcd", 16384)
	for _, f := range nestedTools {
		b.Run(f.parser, func(b *testing.B) {
			tail := f.callArgsEnd + deepseekToolCallEndTag + deepseekToolCallsEndTag
			b.SetBytes(int64(len(value)))
			for b.Loop() {
				p := ParserForName(f.parser)
				p.Init(nil, nil, nil)
				p.Add(deepseekToolCallsBeginTag+f.callOpen, false)
				for i := 0; i < len(value); i += 16 {
					p.Add(value[i:i+16], false)
				}
				_, _, got, err := p.Add(tail, true)
				if err != nil || len(got) != 1 {
					b.Fatalf("calls=%d, err=%v", len(got), err)
				}
			}
		})
	}
}
