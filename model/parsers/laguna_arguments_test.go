package parsers

import (
	"strconv"
	"testing"
)

func TestLagunaRejectsMalformedArguments(t *testing.T) {
	for _, name := range []string{"laguna", "poolside-v1"} {
		p := ParserForName(name)
		p.Init(lagunaTestTools(), nil, nil)
		if _, _, calls, err := p.Add("<tool_call>   ", true); err == nil || len(calls) > 0 {
			t.Errorf("%s silently accepted an open tool wrapper", name)
		}
	}
	const key = "<arg_key>location</arg_key>"
	const pair = key + "<arg_value>Lima</arg_value>"
	for _, tc := range []struct{ name, raw string }{
		{"missing name", " \n" + pair},
		{"blank JSON name", `{"name":"  ","arguments":{}}`},
		{"empty key", "get_weather<arg_key> </arg_key><arg_value>x</arg_value>"},
		{"missing key", "get_weather<arg_value>x</arg_value>"},
		{"missing key close", "get_weather<arg_key>broken" + pair},
		{"missing value", "get_weather" + key},
		{"truncated value", "get_weather" + key + "<arg_value>x"},
		{"truncated second value", "get_weather" + pair + "<arg_key>days</arg_key><arg_value>4"},
		{"duplicate key", "get_weather" + pair + "<arg_key> location </arg_key><arg_value>Quito</arg_value>"},
		{"duplicate value", "get_weather" + pair + "<arg_value>Quito</arg_value>"},
		{"missing first close", "get_weather" + key + "<arg_value>x<arg_key>days</arg_key><arg_value>4</arg_value>"},
		{"nested value", "get_weather" + key + "<arg_value>x<arg_value>y</arg_value>"},
		{"junk before value", "get_weather" + key + "oops<arg_value>x</arg_value>"},
		{"junk between pairs", "get_weather" + pair + "oops<arg_key>days</arg_key><arg_value>4</arg_value>"},
		{"junk after pair", "get_weather" + pair + "oops"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, suffix := range []string{"</tool_call>", ""} {
				p := ParserForName("laguna")
				p.Init(lagunaTestTools(), nil, nil)
				_, _, calls, err := p.Add("<tool_call>"+tc.raw+suffix, true)
				if err == nil || len(calls) != 0 {
					t.Fatalf("suffix %q: calls=%v error=%v", suffix, calls, err)
				}
			}
		})
	}
}

func TestLagunaLiteralToolMarkers(t *testing.T) {
	const value = "code: \"quoted\" \\ </tool_call> <tool_call> & <b>Olá</b>\n</tool_call>"
	// Use literal angle brackets, as emitted by the model.
	args := `{"location":` + strconv.Quote(value) + `}`
	for _, model := range []string{"laguna", "poolside-v1"} {
		for _, tc := range []struct{ name, raw string }{
			{"JSON", `{"name":"get_weather","arguments":` + args + `}`},
			{"repeated JSON opening", `<tool_call>{"name":"get_weather","arguments":` + args + `}`},
			{"name and JSON", "get_weather\n" + args},
			{"XML", "get_weather\n<arg_key>location</arg_key>\n<arg_value>" + value + "</arg_value>"},
		} {
			t.Run(model+"/"+tc.name, func(t *testing.T) {
				input := "A<tool_call>" + tc.raw + "</tool_call>B<tool_call>get_weather</tool_call>C"
				for cut := 0; cut <= len(input); cut++ {
					p := ParserForName(model)
					p.Init(lagunaTestTools(), nil, nil)
					text, thought, calls := lagunaParseChunks(t, p, input[:cut], input[cut:], "")
					if text != "ABC" || thought != "" || len(calls) != 2 || calls[0].Function.Index != 0 || calls[1].Function.Index != 1 {
						t.Fatalf("cut %d: content=%q thinking=%q calls=%v", cut, text, thought, calls)
					}
					if got, _ := calls[0].Function.Arguments.Get("location"); got != value {
						t.Fatalf("cut %d: value=%q, want %q", cut, got, value)
					}
				}
			})
		}
	}
}

func TestLagunaLiteralThinkingTagsInTool(t *testing.T) {
	const value = "<think>Lima</think>"
	for _, raw := range []string{
		`get_weather{"location":"` + value + `"}`,
		"get_weather<arg_key>location</arg_key><arg_value>" + value + "</arg_value>",
	} {
		p := ParserForName("laguna")
		p.Init(lagunaTestTools(), nil, nil)
		text, thought, calls := lagunaParseChunks(t, p, "<tool_call>"+raw+"</tool_call>")
		if text != "" || thought != "" || len(calls) != 1 {
			t.Fatalf("text=%q thought=%q calls=%v", text, thought, calls)
		}
		if got, _ := calls[0].Function.Arguments.Get("location"); got != value {
			t.Fatalf("got %q, want %q", got, value)
		}
	}
}

func TestLagunaArgumentMarkerAtLimitAndReuse(t *testing.T) {
	for _, partial := range []string{
		`{"name":"get_weather","arguments":{"location":"literal </tool_call>`,
		`get_weather<arg_key>location</arg_key><arg_value>literal </tool_call>`,
	} {
		p := ParserForName("laguna")
		p.Init(lagunaTestTools(), nil, nil)
		text, thought, calls, cut, err := AddWithLimit(p, "<tool_call>"+partial, true, true)
		if err != nil || text != "" || thought != "" || len(calls) != 0 || !cut {
			t.Fatalf("partial %q: text=%q thinking=%q calls=%v cut=%v err=%v", partial, text, thought, calls, cut, err)
		}
		p.Init(lagunaTestTools(), nil, nil)
		_, _, calls = lagunaParseChunks(t, p, "<tool_call>get_weather</tool_call>")
		if len(calls) != 1 || calls[0].Function.Index != 0 {
			t.Fatalf("reused parser returned %v", calls)
		}
	}
}
