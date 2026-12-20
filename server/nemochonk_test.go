package server

import (
	"slices"
	"testing"

	"github.com/ollama/ollama/types/model"
)

func TestNemoChonkNativeCapabilities(t *testing.T) {
	t.Setenv("OLLAMA_GO_TEMPLATE", "0")
	m := &Model{ModelPath: "test", HasChatTemplate: true, metadata: ggufMetadata{KV: map[string]any{"general.architecture": "nemochonk", "tokenizer.chat_template": "plain"}}}
	caps, _ := m.ggufCapabilities(nil, templateCapabilitySelected)
	for _, c := range []model.Capability{model.CapabilityTools, model.CapabilityThinking, model.CapabilityCompletion} {
		if !slices.Contains(caps, c) {
			t.Fatalf("missing %q from %v", c, caps)
		}
	}
	if slices.Contains(caps, model.CapabilityVision) {
		t.Fatal("model alone has no projector")
	}
	if got := m.Thinking(); got == nil || got.Default != "max" || !slices.Equal(got.Values, []any{"low", "high", "max"}) {
		t.Fatalf("unexpected thinking values: %#v", got)
	}
	m.metadata.KV["general.architecture"] = "other"
	caps, _ = m.ggufCapabilities(nil, templateCapabilitySelected)
	if slices.Contains(caps, model.CapabilityThinking) || slices.Contains(caps, model.CapabilityTools) {
		t.Fatalf("unrelated model received %v", caps)
	}
}
