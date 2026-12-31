package harmony

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestHarmonyChannelDeltas(t *testing.T) {
	h := NewHarmonyMessageHandler()
	h.Init(nil, nil, nil)
	for _, step := range []struct{ input, answer, thought, tool string }{
		{"<|channel|>analysis<|message|>", "", "", ""},
		{"consider ", "", "consider ", ""},
		{"\xf0\x9f", "", "", ""},
		{"\x99\x82", "", "🙂", ""},
		{"<|en", "", "", ""},
		{"d|><|start|>assistant<|channel|>final<|message|>", "", "", ""},
		{"answer", "answer", "", ""},
		{"<|en", "", "", ""},
		{"ough", "<|enough", "", ""},
		{"<|end|><|start|>assistant<|channel|>commentary to=functions.write<|message|>", "", "", ""},
		{`{"text":"`, "", "", `{"text":"`},
		{"private", "", "", "private"},
		{`"}<|end|>`, "", "", `"}`},
	} {
		answer, thought, tool := h.AddContent(step.input, h.toolAccumulator)
		if answer != step.answer || thought != step.thought || tool != step.tool {
			t.Fatalf("chunk %q: answer %q, thought %q, tool %q", step.input, answer, thought, tool)
		}
	}
}

func TestHarmonyFinalAndReuse(t *testing.T) {
	h := NewHarmonyMessageHandler()
	tool := api.Tool{Type: "function", Function: api.ToolFunction{Name: "２.weather"}}
	for _, channel := range []string{"analysis", "final"} {
		input := "<|channel|>" + channel + "<|message|>Olá <|en"
		for split := 0; split <= len(input); split++ {
			h.Init(nil, nil, nil)
			first, x, _, err := h.Add(input[:split], false)
			if err != nil {
				t.Fatal(err)
			}
			last, y, calls, err := h.Add(input[split:], true)
			if err != nil || len(calls) != 0 || (channel == "analysis" && first+last != "") || (channel == "final" && x+y != "") || first+last+x+y != "Olá <|en" {
				t.Fatalf("%s split=%d content=%q thought=%q calls=%v err=%v", channel, split, first+last, x+y, calls, err)
			}
		}
	}
	for i := 0; i < 2; i++ {
		converted := h.Init([]api.Tool{tool}, nil, nil)
		if converted[0].Function.Name != "_２_weather" {
			t.Fatal(converted)
		}
		const prefix = "<|channel|>analysis to=functions._２_weather<|message|>"
		if _, _, _, err := h.Add(prefix+"{", false); err != nil || !h.ToolCallOpen() {
			t.Fatalf("expected open call, got %v", err)
		}
		if i == 0 {
			continue
		}
		if _, _, calls, err := h.Add("}", true); err != nil || len(calls) != 1 || calls[0].Function.Name != tool.Function.Name || h.ToolCallOpen() {
			t.Fatalf("bad call %v %v", calls, err)
		}
		if _, _, calls, err := h.Add("", true); err != nil || len(calls) != 0 {
			t.Fatalf("duplicate drain %v %v", calls, err)
		}
	}
}

func TestHarmonyNeverReassignsArguments(t *testing.T) {
	const prefix = "<|channel|>analysis to=functions.lookup<|message|>"
	for _, suffix := range []string{
		"null", "[]", "{\"x\":\"private_payload\"",
		"{\"x\":1}<|end|><|start|>assistant<|channel|>commentary to=functions.different<|message|>",
	} {
		input := prefix + suffix
		h := NewHarmonyMessageHandler()
		for i := 0; i <= len(input); i++ {
			h.Init(nil, nil, nil)
			if _, _, calls, err := h.Add(input[:i], false); err != nil || len(calls) != 0 {
				t.Fatalf("unexpected dispatch before final %v %v", calls, err)
			}
			if _, _, calls, err := h.Add(input[i:], true); err == nil || len(calls) != 0 || strings.Contains(err.Error(), "private_payload") {
				t.Fatalf("split %d: bad arguments accepted or disclosed %v %v", i, calls, err)
			}
		}
	}
}
