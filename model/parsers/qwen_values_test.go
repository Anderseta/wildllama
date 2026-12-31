package parsers

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"reflect"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestQwenTypedToolNestedPrecision(t *testing.T) {
	const list = `[9007199254740993,{"seed":18446744073709551615},1e-400]`
	const obj = `{"values":[0.123456789012345678901,5.23202149578596524e+18,42]}`
	const input = "<tool_call><function=write><parameter=items>" + list +
		"</parameter><parameter=options>" + obj + "</parameter></function></tool_call>"
	tools := []api.Tool{tool("write", map[string]api.ToolProperty{
		"items":   {Type: api.PropertyType{"array"}},
		"options": {Type: api.PropertyType{"object", "string"}},
	})}
	for _, name := range []string{"qwen3.5", "qwen3-coder"} {
		t.Run(name, func(t *testing.T) {
			for _, size := range []int{1, len(input)} {
				p := ParserForName(name)
				p.Init(tools, nil, nil)
				var calls []api.ToolCall
				for i := 0; i < len(input); i += size {
					end := min(len(input), i+size)
					c, th, got, err := p.Add(input[i:end], end == len(input))
					if err != nil || c+th != "" {
						t.Fatalf("byte %d: %q %q %v", i, c, th, err)
					}
					calls = append(calls, got...)
				}
				if len(calls) != 1 {
					t.Fatalf("got %d calls", len(calls))
				}
				want := `{"items":` + list + `,"options":` + obj + `}`
				if got := calls[0].Function.Arguments.String(); got != want {
					t.Fatalf("size %d: got %s, want %s", size, got, want)
				}
			}
		})
	}
}

func TestTypedToolJSONRequiresSingleValue(t *testing.T) {
	for _, raw := range []string{`[1] [2]`, `{"x":1} trailing`, "[1]\u00a0"} {
		if got := parseTypedToolValue(raw, api.PropertyType{"object", "array"}); got != raw {
			t.Errorf("accepted malformed argument %q as %v", raw, got)
		}
	}
}

func TestTypedToolUnionPrefixes(t *testing.T) {
	types := api.PropertyType{"string", "boolean", "number", "array", "object"}
	for _, tc := range []struct {
		raw  string
		want any
	}{
		{"", ""},
		{"TrUe", true},
		{"falſe", "falſe"},
		{"NULL", nil},
		{" \tnull\r", []any(nil)},
		{"\u00a0[1]", "\u00a0[1]"},
		{"\n [1]\t", []any{float64(1)}},
		{" \r{\"key\":2}", map[string]any{"key": float64(2)}},
		{" \t[1] trailing", " \t[1] trailing"},
		{"nullify", "nullify"},
		{" 42", " 42"},
		{"+12", 12},
		{"-.5", -0.5},
		{".125", 0.125},
		{"0x1p4", 16},
		{"1_000.5", 1000.5},
		{"-Inf", "-Inf"},
		{"NaN", "NaN"},
		{"\xff[1]", "\xff[1]"},
	} {
		if got := parseTypedToolValue(tc.raw, types); !reflect.DeepEqual(got, tc.want) {
			t.Errorf("argument %q: got %#v, want %#v", tc.raw, got, tc.want)
		}
	}
	if v := parseTypedToolValue(" null ", api.PropertyType{"object"}); !reflect.DeepEqual(v, map[string]any(nil)) {
		t.Errorf("object null: got %#v", v)
	}
	if v := parseTypedToolValue(strings.Repeat("A", 512), api.PropertyType{"boolean"}); v != false {
		t.Errorf("invalid boolean: got %#v", v)
	}
}

func typedToolInput(model string, fields [][2]string) string {
	var params strings.Builder
	for _, kv := range fields {
		switch model {
		case "glimmer":
			fmt.Fprintf(&params, "<atem:parameter name=\"%s\">%s</atem:parameter>", kv[0], kv[1])
		case "glm-4.7", "laguna", "poolside-v1":
			fmt.Fprintf(&params, "<arg_key>%s</arg_key><arg_value>%s</arg_value>", kv[0], kv[1])
		default:
			fmt.Fprintf(&params, "<parameter=%s>%s</parameter>", kv[0], kv[1])
		}
	}
	switch model {
	case "glimmer":
		return " to=set<|message|>" + glimmerTestATEM("set", params.String())
	case "glm-4.7", "laguna", "poolside-v1":
		return "<tool_call>set" + params.String() + "</tool_call>"
	default:
		return "<tool_call><function=set>" + params.String() + "</function></tool_call>"
	}
}

func TestStreamedToolSchemaBranches(t *testing.T) {
	boolean := api.ToolProperty{Type: api.PropertyType{"boolean"}}
	tools := []api.Tool{tool("set", map[string]api.ToolProperty{
		"single": {AnyOf: []api.ToolProperty{{}, boolean}},
		"twice":  {AnyOf: []api.ToolProperty{boolean, boolean}},
		"text":   {Type: api.PropertyType{"integer"}, AnyOf: []api.ToolProperty{{}}},
		"count":  {AnyOf: []api.ToolProperty{{Type: api.PropertyType{"string", "number"}}, boolean}},
	})}
	fields := [][2]string{{"single", "maybe"}, {"twice", "maybe"}, {"text", "007"}, {"count", "18446744073709551615"}, {"extra", "\nação 🌍\n"}}
	for _, name := range []string{"qwen3.5", "qwen3-coder", "nemotron-3-nano", "glimmer", "glm-4.7", "laguna", "poolside-v1"} {
		input := typedToolInput(name, fields)
		for _, size := range []int{1, 7, len(input)} {
			p := ParserForName(name)
			p.Init(tools, nil, &api.ThinkValue{Value: false})
			var calls []api.ToolCall
			for start := 0; start < len(input); start += size {
				end := min(start+size, len(input))
				text, thought, batch, err := p.Add(input[start:end], end == len(input))
				if err != nil || text+thought != "" {
					t.Fatalf("%s, size %d: %q %q (%v)", name, size, text, thought, err)
				}
				calls = append(calls, batch...)
			}
			if len(calls) != 1 {
				t.Fatalf("%s, size %d: got %d calls", name, size, len(calls))
			}
			extra := "ação 🌍"
			if name == "glimmer" {
				extra = "\n" + extra + "\n"
			}
			for key, want := range map[string]any{"single": false, "twice": "maybe", "text": "007", "count": uint64(math.MaxUint64), "extra": extra} {
				if got, ok := calls[0].Function.Arguments.Get(key); !ok || got != want {
					t.Fatalf("%s, size %d, %s: got %#v, want %#v", name, size, key, got, want)
				}
			}
		}
	}
}

func BenchmarkStreamedToolSchema(b *testing.B) {
	props := make(map[string]api.ToolProperty)
	var fields [][2]string
	for i := range 12 {
		key := fmt.Sprintf("setting%d", i)
		props[key] = api.ToolProperty{AnyOf: []api.ToolProperty{
			{Type: api.PropertyType{"boolean"}}, {Type: api.PropertyType{"number"}},
			{Type: api.PropertyType{"string"}}, {Type: api.PropertyType{"array"}}, {Type: api.PropertyType{"object"}},
		}}
		fields = append(fields, [2]string{key, []string{"false", "42", "auto"}[i%3]})
	}
	tools := []api.Tool{tool("set", props)}
	for i := range 127 {
		tools = append(tools, tool(fmt.Sprintf("service.action%d", i), props))
	}
	for _, tc := range []struct {
		model string
		count int
	}{
		{"qwen3.5", 1}, {"glm-4.7", 1}, {"laguna", 1}, {"glimmer", 1}, {"glimmer", len(tools)},
	} {
		b.Run(fmt.Sprintf("%s/tools%d", tc.model, tc.count), func(b *testing.B) {
			input := typedToolInput(tc.model, fields)
			p := ParserForName(tc.model)
			off := &api.ThinkValue{Value: false}
			b.ReportAllocs()
			for b.Loop() {
				p.Init(tools[:tc.count], nil, off)
				for start := 0; start < len(input); start += 16 {
					end := min(start+16, len(input))
					_, _, calls, err := p.Add(input[start:end], end == len(input))
					if err != nil || end == len(input) && (len(calls) != 1 || calls[0].Function.Arguments.Len() != len(fields)) {
						b.Fatalf("got %d calls, err=%v", len(calls), err)
					}
				}
			}
		})
	}
}

func BenchmarkStreamedToolUnion(b *testing.B) {
	// A generic set operation can take a string or structured data. Exercise
	// the complete parser, including XML and delivery of 16-byte deltas.
	tools := []api.Tool{tool("set", map[string]api.ToolProperty{
		"value": {AnyOf: []api.ToolProperty{
			{Type: api.PropertyType{"string"}}, {Type: api.PropertyType{"boolean"}},
			{Type: api.PropertyType{"number"}}, {Type: api.PropertyType{"array"}}, {Type: api.PropertyType{"object"}},
		}},
	})}
	text := strings.Repeat("const Name = 'ação';\n", 512) + "// end"
	object := "{\"content\":\"" + strings.Repeat("ação ", 1536) + "\"}"
	for _, tc := range []struct{ name, parser, input string }{
		{"text", "qwen3.5", "<tool_call><function=set><parameter=value>" + text + "</parameter></function></tool_call>"},
		{"object", "qwen3.5", "<tool_call><function=set><parameter=value>" + object + "</parameter></function></tool_call>"},
		{"text", "glm-4.7", "<tool_call>set<arg_key>value</arg_key><arg_value>" + text + "</arg_value></tool_call>"},
		{"text", "glimmer", " to=set<|message|>" + glimmerTestATEM("set", "<atem:parameter name=\"value\">"+text+"</atem:parameter>")},
	} {
		b.Run(tc.parser+"/"+tc.name, func(b *testing.B) {
			b.SetBytes(int64(len(tc.input)))
			b.ReportAllocs()
			for b.Loop() {
				p := ParserForName(tc.parser)
				p.Init(tools, nil, &api.ThinkValue{Value: false})
				count := 0
				for start := 0; start < len(tc.input); start += 16 {
					end := min(len(tc.input), start+16)
					_, _, calls, err := p.Add(tc.input[start:end], end == len(tc.input))
					if err != nil {
						b.Fatal(err)
					}
					for _, call := range calls {
						count++
						v, _ := call.Function.Arguments.Get("value")
						if tc.name == "object" {
							if _, ok := v.(map[string]any); !ok {
								b.Fatalf("object decoded as %T", v)
							}
						} else if v != text {
							b.Fatal("changed string argument")
						}
					}
				}
				if count != 1 {
					b.Fatalf("got %d calls", count)
				}
			}
		})
	}
}

func TestQwenScalarArgumentsSurviveWireEncoding(t *testing.T) {
	for _, raw := range []string{"18446744073709551615", "9223372036854775808", "-9223372036854777856", "18446744073709551616", "9.223372036854775808e18", "0.123456789012345678901", "1e-400"} {
		types := []api.PropertyType{{"number"}, {"string", "number"}}
		if !strings.ContainsAny(raw, ".eE") {
			types = append(types, api.PropertyType{"integer"})
		}
		for _, typ := range types {
			b, err := json.Marshal(parseTypedToolValue(raw, typ))
			if err != nil || string(b) != raw {
				t.Errorf("%s %v encoded as %s (%v)", raw, typ, b, err)
			}
		}
	}
}

func TestTypedToolNumbersRemainRepresentable(t *testing.T) {
	for _, tc := range []struct {
		raw  string
		want any
	}{
		{"9007199254740993", int64(9007199254740993)},
		{"9223372036854775807", int64(math.MaxInt64)},
		{"-9223372036854775808", int64(math.MinInt64)},
		{"9223372036854775808", uint64(1 << 63)},
		{"-9223372036854777856", json.Number("-9223372036854777856")},
		{"9.223372036854775808e18", json.Number("9.223372036854775808e18")},
		{"1e100", float64(1e100)},
		{"-1e100", float64(-1e100)},
		{"NaN", "NaN"},
		{"+Inf", "+Inf"},
		{"-Infinity", "-Infinity"},
		{"1e400", "1e400"},
		{"100.0", int(100)},
		{"1.23e5", int(123000)},
		{"0.125", float64(0.125)},
	} {
		for _, types := range []api.PropertyType{{"number"}, {"string", "number"}, {"integer", "number"}} {
			t.Run(tc.raw+"/"+strings.Join(types, "+"), func(t *testing.T) {
				got := parseTypedToolValue(tc.raw, types)
				if !reflect.DeepEqual(got, tc.want) {
					t.Fatalf("got %v (%T), want %v (%T)", got, got, tc.want, tc.want)
				}
				if _, err := json.Marshal(got); err != nil {
					t.Fatalf("tool value cannot be sent as JSON: %v", err)
				}
			})
		}
	}
}

// Keep a literal reference for invalid UTF-8 as well as ordinary tool text.
// The parser historically replaces each invalid byte with a replacement rune.
func referenceEscapeToolText(s string) string {
	var out strings.Builder
	for _, r := range s {
		switch r {
		case '&':
			out.WriteString("&amp;")
		case '<':
			out.WriteString("&lt;")
		case '>':
			out.WriteString("&gt;")
		default:
			out.WriteRune(r)
		}
	}
	return out.String()
}

func TestEscapeToolTextPreservesBytesAndMalformedUTF8(t *testing.T) {
	inputs := []string{"", "plain text", "ação 日本語 🙂\t\r\n", "<tag>&amp;</tag>", "\x00\xff\xfe&\xc3<\xa9>", strings.Repeat("x", 8192)}
	rng := rand.New(rand.NewPCG(1, 2))
	for range 256 {
		input := make([]byte, rng.IntN(256))
		for i := range input {
			input[i] = byte(rng.Uint32())
		}
		inputs = append(inputs, string(input))
	}
	for i, input := range inputs {
		var got strings.Builder
		got.WriteString("prefix:")
		escapeTextNode(&got, input)
		if want := "prefix:" + referenceEscapeToolText(input); got.String() != want {
			t.Fatalf("case %d: got %q, want %q", i, got.String(), want)
		}
	}
}

func BenchmarkEscapeToolText(b *testing.B) {
	for _, size := range []int{8 << 10, 256 << 10} {
		for _, tc := range []struct{ name, unit string }{{"ascii", "abcdefgh"}, {"unicode", "ação 🙂 "}, {"escaped", "a<&>bc"}} {
			b.Run(fmt.Sprintf("%s/%dKiB", tc.name, size>>10), func(b *testing.B) {
				input := strings.Repeat(tc.unit, size/len(tc.unit))
				b.SetBytes(int64(len(input)))
				b.ReportAllocs()
				for b.Loop() {
					var out strings.Builder
					escapeTextNode(&out, input)
				}
			})
		}
	}
}
