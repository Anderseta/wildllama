package server

import (
	"context"
	"reflect"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func TestThinkingProbeCancellationDoesNotPoisonNextLookup(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const source = "{% if enable_thinking %}<think>text</think>{% endif %}"
	m := &Model{
		Config:          model.ConfigV2{Capabilities: []string{"completion", "thinking"}},
		HasChatTemplate: true,
		metadata:        ggufMetadata{KV: map[string]any{"tokenizer.chat_template": source}},
	}
	for i := 0; i < 2; i++ {
		ctx, cancel := context.WithCancel(t.Context())
		var states []string
		analyzeNativeThinking(ctx, m, m.Capabilities(), func(progress api.ThinkingProgress) {
			states = append(states, progress.State)
			cancel()
		})
		cancel()
		if !reflect.DeepEqual(states, []string{"checking"}) {
			t.Errorf("attempt %d: got %v after cancel", i, states)
		}
		if _, hit := loadThinkingProbe(thinkingProbePath(source)); hit {
			t.Fatal("canceled probe suppressed a future inspection")
		}
	}
}

func TestThinkingAnalysisDefersToKnownRunnerLevels(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const source = "{% if enable_thinking %}<think>test</think>{% endif %}{# reasoning_effort xhigh #}"
	for _, spec := range []struct{ arch, level string }{
		{llm.NemoChonkArchitecture, "max"},
		{llm.MuseGlimmerArchitecture, "xhigh"},
	} {
		m := &Model{
			Config:          model.ConfigV2{Capabilities: []string{"completion", "thinking"}},
			HasChatTemplate: true,
			metadata:        ggufMetadata{KV: map[string]any{"tokenizer.chat_template": source, "general.architecture": spec.arch}},
		}
		if !m.Thinking().Supports(spec.level) {
			t.Fatalf("fixture %s missing %s", spec.arch, spec.level)
		}
		ctx, cancel := context.WithCancel(t.Context())
		analyzeNativeThinking(ctx, m, m.Capabilities(), func(p api.ThinkingProgress) {
			t.Errorf("%s unnecessarily probed, got %s", spec.arch, p.State)
			cancel()
		})
		cancel()
	}
}

func TestCachedThinkingResultIndependentFromReport(t *testing.T) {
	path := t.TempDir() + "/controls.json"
	controls := &model.Thinking{Values: []any{false, "high"}, Default: "high"}
	saveThinkingProbe(path, controls)
	controls.Values[1] = "other"
	cached, hit := loadThinkingProbe(path)
	if !hit || !cached.Valid() || !cached.Supports("high") {
		t.Fatalf("progress modified cached result: %#v", cached)
	}
}

func TestDownloadedThinkingUsesRequestedRunner(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	writeShowManifestVariant(t, "with-thinking", manifest.RunnerGGML, manifest.FormatGGUF,
		model.ConfigV2{ModelFormat: manifest.FormatGGUF, Renderer: "qwen3.8", Parser: "qwen3.5", Capabilities: []string{"completion", "thinking"}},
		map[string]any{"general.architecture": "test"})
	writeShowManifestVariant(t, "plain", manifest.RunnerLlamaCPP, manifest.FormatGGUF,
		model.ConfigV2{ModelFormat: manifest.FormatGGUF}, map[string]any{"general.architecture": "test"})
	writeManifestListFixture(t, "variants",
		manifestListFixtureChild{"with-thinking", manifest.RunnerGGML, manifest.FormatGGUF},
		manifestListFixtureChild{"plain", manifest.RunnerLlamaCPP, manifest.FormatGGUF},
	)
	for _, runner := range []string{manifest.RunnerGGML, manifest.RunnerLlamaCPP} {
		var result *api.ThinkingProgress
		reportDownloadedThinking(t.Context(), model.ParseName("variants"), runner, func(r api.ProgressResponse) { result = r.Thinking })
		if result == nil || result.State != "complete" || result.Controls.Supports("xhigh") != (runner == manifest.RunnerGGML) {
			t.Fatalf("runner %s: unexpected controls %v", runner, result)
		}
	}
}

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
