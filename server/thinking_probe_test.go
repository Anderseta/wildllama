package server

import (
	"reflect"
	"testing"

	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/types/model"
)

func TestProbeThinkingControls(t *testing.T) {
	attempts := thinkingProbeAttempts(`'low' 'medium' 'high' 'xhigh' 'max'`)
	render := func(prompt string) llm.TemplateProbeResult { return llm.TemplateProbeResult{Prompt: prompt} }
	rejected := llm.TemplateProbeResult{Rejected: true}
	results := []llm.TemplateProbeResult{
		render("high"), render("off"), rejected, rejected,
		render("low"), rejected, render("high"), render("xhigh"), render("xhigh"),
	}
	want := &model.Thinking{Values: []any{false, "low", "high", "xhigh"}, Default: "high"}
	if got := probeThinkingControls(attempts, results); !reflect.DeepEqual(got, want) {
		t.Fatalf("controls = %#v, want %#v", got, want)
	}
	results[2], results[3] = render("unknown A"), render("unknown B")
	want = &model.Thinking{Values: []any{false, true}, Default: true}
	if got := probeThinkingControls(attempts, results); !reflect.DeepEqual(got, want) {
		t.Fatalf("literal echo advertised extra controls: %#v", got)
	}
}
