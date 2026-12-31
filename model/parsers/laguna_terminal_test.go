package parsers

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

// A closing brace can land before the last delta. Always check the
// complete reply before promoting untagged JSON into a call.
func TestLagunaPoolsideJSONContentAtEveryBoundary(t *testing.T) {
	const call = `{"name":"get_weather","arguments":{"location":"Lima"}}`
	for _, model := range []string{"laguna", "poolside-v1"} {
		for _, text := range []string{
			`{"ok":true}`,
			`{"name":"Lima"}`,
			`{"name":"get_weather"}`,
			`{"arguments":{"city":"Lima"}}`,
			`{"name":"unknown","arguments":{}}`,
			`{"name":"get_weather","arguments":"example"}`,
			`{"name":"get_weather","arguments":{},"example":true}`,
			`{"result":{"name":"get_weather","arguments":{}}}`,
			`{"name":"get_weather","arguments":{},"name":"other"}`,
			"Example: " + call,
			"Example:\n" + call,
			"Use this object " + call + " in a document.",
			"`" + call + "`",
			"```json\n" + call + "\n```",
			"~~~json\n" + call + "\n~~~",
			"```json\n<user>" + call + "</user>\n```",
			"`<user>" + call + "</user>`",
			"```json\n<tool_call>" + call + "</tool_call>\n```",
			"`<tool_call>" + call + "</tool_call>`",
			call + " is an example.",
			`<user>{"name":"unknown","arguments":{}}</user>`,
			`<user>ordinary text</user>`,
			`Hello <user>ordinary text</user>`,
			"<user>get_weather\nThis is prose.</user>",
		} {
			for split := 0; split <= len(text); split++ {
				p := ParserForName(model)
				p.Init(lagunaTestTools(), nil, nil)
				content, thinking, calls := lagunaParseChunks(t, p, text[:split], text[split:], "")
				if content != text || thinking != "" || len(calls) != 0 {
					t.Fatalf("%s split=%d input=%q content=%q thinking=%q calls=%v", model, split, text, content, thinking, calls)
				}
			}
		}
	}
}

func TestLagunaPoolsideCompleteJSONAtEveryBoundary(t *testing.T) {
	const call = `{"name":"get_weather","arguments":{"location":"Lima"}}`
	for _, model := range []string{"laguna", "poolside-v1"} {
		for _, input := range []string{call, "Let me check.\n" + call, `{"arguments":{"location":"Lima"},"name":"get_weather"}`} {
			for split := 0; split <= len(input); split++ {
				p := ParserForName(model)
				p.Init(lagunaTestTools(), nil, nil)
				content, thinking, calls := lagunaParseChunks(t, p, input[:split], input[split:], "")
				want := ""
				if strings.HasPrefix(input, "Let") {
					want = "Let me check."
				}
				if content != want || thinking != "" || len(calls) != 1 || calls[0].Function.Name != "get_weather" {
					t.Fatalf("%s split=%d input=%q content=%q thinking=%q calls=%v", model, split, input, content, thinking, calls)
				}
				if city, ok := calls[0].Function.Arguments.Get("location"); !ok || city != "Lima" {
					t.Fatalf("city=%v", city)
				}
			}
		}
	}
}

func TestLagunaPoolsideDeclaredAliasesAndReset(t *testing.T) {
	const raw = `{"name":"read_file","arguments":{"path":"example.txt"}}`
	tools := []api.Tool{{Function: api.ToolFunction{Name: "read"}}}
	for _, model := range []string{"laguna", "poolside-v1"} {
		p := ParserForName(model)
		for _, input := range []string{raw, "<user>" + raw + "</user>"} {
			p.Init(tools, nil, nil)
			_, _, _, cut, err := AddWithLimit(p, input[:len(input)-1], true, true)
			if err != nil || !cut {
				t.Fatalf("%s missed partial alias: %q, err=%v", model, input, err)
			}
			p.Init(nil, nil, nil)
			text, _, calls, cut, err := AddWithLimit(p, input, true, true)
			if err != nil || text != input || cut || len(calls) != 0 {
				t.Fatalf("%s no tools: text=%q calls=%v cut=%t err=%v", model, text, calls, cut, err)
			}
			p.Init(tools, nil, nil)
			text, _, calls, cut, err = AddWithLimit(p, input, true, true)
			if err != nil || text != "" || cut || len(calls) != 1 || calls[0].Function.Name != "read" || calls[0].Function.Index != 0 {
				t.Fatalf("%s complete alias: text=%q calls=%v cut=%t err=%v", model, text, calls, cut, err)
			}
		}
	}
}

func TestLagunaPoolsideSignalOpenCall(t *testing.T) {
	for _, model := range []string{"laguna", "poolside-v1"} {
		for _, tc := range []struct {
			input string
			open  bool
		}{
			{`Text <tool_call>get_weather`, true},
			{`<tool_call>`, true},
			{`<tool_call>get_weather</tool_call>`, false},
			{`<user>get_weather<arg_key>location</arg_key><arg_value>Lim`, true},
			{`<user>get_weather<arg_ke`, true},
			{`<user>get_weather</us`, true},
			{"<user>get_weather\nThis is prose.", false},
			{`<user>unknown<arg_key>location`, false},
			{`<user>hello`, false},
			{`<user>{"name":"get_weather","arguments":{}`, true},
			{`<user>{"name":"get_weather","arguments":{}}`, true},
			{`<user>{"name":"get_weather","arguments":{}}</us`, true},
			{`<user>{"name":"get_weather","arguments":{}}</user>`, false},
			{`{"name":"get_weather","arguments":{"location":"Li`, true},
			{`{"name":"get_weather","arguments":`, true},
			{`{"arguments":{},"name":"get_weather"`, true},
			{`{"name":"get_weather","arguments":{}}`, false},
			{`{"name":"unknown","arguments":{`, false},
			{`{"name":"get_weather","description":"arguments"`, false},
			{`{"example":{"name":"get_weather","arguments":{`, false},
			{"Example: {\"name\":\"get_weather\",\"arguments\":{", false},
			{"```json\n{\"name\":\"get_weather\",\"arguments\":{", false},
			{"```json\n<tool_call>{\"name\":\"get_weather\",\"arguments\":{", false},
			{`<tool_call>get_weather</tool_call>{"name":"get_weather","arguments":{`, true},
		} {
			p := ParserForName(model)
			p.Init(lagunaTestTools(), nil, &api.ThinkValue{Value: false})
			for _, r := range tc.input {
				if _, _, _, err := p.Add(string(r), false); err != nil {
					t.Fatal(err)
				}
			}
			probe, ok := p.(interface{ ToolCallOpen() bool })
			if !ok || probe.ToolCallOpen() != tc.open {
				t.Fatalf("%s %q missing probe or wrong open flag, want %v", model, tc.input, tc.open)
			}
		}
	}
}

func TestLagunaHeldCandidateSplitMarkers(t *testing.T) {
	for _, model := range []string{"laguna", "poolside-v1"} {
		for _, tc := range []struct{ head, tail, marker, text, name string }{
			{`<user>{"name":"get_weather","arguments":{"location":"a > b"}}`, "", "</user>", "", "get_weather"},
			{`<user>ordinary > text`, "plain", "<think>", "<user>ordinary > text", ""},
			{`<user>ordinary > text`, "get_weather</tool_call>", "<tool_call>", "<user>ordinary > text", "get_weather"},
			{`{"name":"example","arguments":{"x":">"}}`, "get_weather</user>", "<user>", `{"name":"example","arguments":{"x":">"}}`, "get_weather"},
		} {
			for split := 0; split <= len(tc.marker); split++ {
				p := ParserForName(model)
				p.Init(lagunaTestTools(), nil, nil)
				c, th, calls := lagunaParseChunks(t, p, tc.head[:9], tc.head[9:], tc.marker[:split], tc.marker[split:], tc.tail, "")
				if c != tc.text || th != "" || (tc.name == "" && len(calls) != 0) ||
					(tc.name != "" && (len(calls) != 1 || calls[0].Function.Name != tc.name)) {
					t.Fatalf("%s %s split %d: got %q/%q calls=%v", model, tc.marker, split, c, th, calls)
				}
			}
		}
	}
}

func BenchmarkLagunaPendingCode(b *testing.B) {
	tools := []api.Tool{tool("write", nil)}
	code := strings.Repeat("if (x > y) return z; ", 1024)
	for _, name := range []string{"bare", "alias"} {
		b.Run(name, func(b *testing.B) {
			input := `{"name":"write","arguments":{"content":"` + code + `"}}`
			if name == "alias" {
				input = "<user>" + input + "</user>"
			}
			p := ParserForName("poolside-v1")
			b.ReportAllocs()
			for b.Loop() {
				p.Init(tools, nil, nil)
				for start := 0; start < len(input); start += 16 {
					end := min(start+16, len(input))
					c, th, calls, err := p.Add(input[start:end], end == len(input))
					if c+th != "" || err != nil || (end == len(input) && len(calls) != 1) {
						b.Fatal("unexpected tool output", err)
					}
				}
			}
		})
	}
}

func TestLagunaPoolsideMixedCallsAtTokenLimit(t *testing.T) {
	const tag = "<tool_call>get_weather</tool_call>"
	const call = `{"name":"get_weather","arguments":{"location":"Lima"}}`
	for _, model := range []string{"laguna", "poolside-v1"} {
		for _, tc := range []struct {
			input, text string
			count       int
			cut         bool
		}{
			{tag + call, "", 2, false},
			{"Checking. " + tag + call[:len(call)-2], "Checking.", 0, true},
			{"Checking. " + tag + "<user>get_weather<arg_key>", "Checking.", 0, true},
			{"<user>" + call + "</user>" + tag, "", 2, false},
			{"<user>" + call + "</user><tool_call>get_weather", "", 0, true},
			{`{"ok":true}` + tag, `{"ok":true}`, 1, false},
			{`{"name":"example"}` + tag, `{"name":"example"}`, 1, false},
			{"Checking ~4 days.\n" + call, "Checking ~4 days.", 1, false},
			{"Use `get_weather`.\n" + call, "Use `get_weather`.", 1, false},
		} {
			p := ParserForName(model)
			for split := 0; split <= len(tc.input); split++ {
				p.Init(lagunaTestTools(), nil, nil)
				head, _, calls, err := p.Add(tc.input[:split], false)
				if err != nil {
					t.Fatal(err)
				}
				tail, _, more, cut, err := AddWithLimit(p, tc.input[split:], true, true)
				// A cut discards calls from earlier deltas as well.
				if cut {
					calls = nil
				}
				calls = append(calls, more...)
				if err != nil || cut != tc.cut || head+tail != tc.text || len(calls) != tc.count {
					t.Fatalf("%s split=%d input=%q text=%q calls=%v cut=%t err=%v", model, split, tc.input, head+tail, calls, cut, err)
				}
				for i, call := range calls {
					if call.Function.Index != i || call.Function.Name != "get_weather" {
						t.Fatalf("unexpected call %d: %v", i, call)
					}
				}
			}
		}
	}
}
