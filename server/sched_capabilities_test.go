package server

import (
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

func TestSchedulerTemplateAdmission(t *testing.T) {
	for _, tc := range []struct {
		name                  string
		caps                  []string
		ctx, want             int
		priority              string
		background, exclusive bool
	}{
		{"text", []string{"completion"}, 128, 128, "", false, false},
		{"vision", []string{"completion", "vision"}, 128, 2048, "", false, false},
		{"exclusive-vision", []string{"completion", "vision"}, 128, 0, "", false, true},
		{"exclusive-exact", []string{"completion", "vision"}, 2048, 2048, "", false, true},
		{"embedding", []string{"embedding"}, 512, 512, "", true, false},
		{"background-chat", []string{"completion"}, 4096, 4096, "background", true, false},
		{"foreground-vision", []string{"vision", "embedding"}, 1536, 2048, "interactive", false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := &Scheduler{pendingReqCh: make(chan *LlmRequest, 1)}
			m := &Model{Config: model.ConfigV2{Capabilities: tc.caps}}
			ctx := t.Context()
			if tc.priority != "" {
				ctx = api.WithRequestPriority(ctx, tc.priority == "interactive")
			}
			opts := api.DefaultOptions()
			opts.NumCtx = tc.ctx
			opts.GPUExclusive = &tc.exclusive
			_, failed := s.getRunner(ctx, m, opts, nil, false, false, nil)
			select {
			case err := <-failed:
				if tc.want != 0 || !strings.Contains(err.Error(), "vision models require num_ctx") {
					t.Fatal(err)
				}
			case req := <-s.pendingReqCh:
				if tc.want == 0 || req.opts.NumCtx != tc.want || req.background != tc.background {
					t.Fatalf("context %d, background %t", req.opts.NumCtx, req.background)
				}
			default:
				t.Fatal("missing admission decision")
			}
		})
	}
}

func BenchmarkSchedulerModelAdmission(b *testing.B) {
	b.Setenv("OLLAMA_GO_TEMPLATE", "0")
	source, err := os.ReadFile("../model/renderers/testdata/qwen38_chat_template.jinja")
	if err != nil {
		b.Fatal(err)
	}
	m := &Model{Name: "local-test", ModelPath: "local.gguf", HasChatTemplate: true, metadata: ggufMetadata{KV: map[string]any{
		"general.architecture": "qwen35", "tokenizer.chat_template": string(source),
	}}}
	s := &Server{sched: &Scheduler{}, defaultNumCtx: 4096}
	required := []model.Capability{model.CapabilityCompletion}
	for _, mode := range []string{"admit", "think-and-admit"} {
		b.Run(mode, func(b *testing.B) {
			ctx := b.Context()
			b.ReportAllocs()
			for b.Loop() {
				available := m.Capabilities()
				if mode == "think-and-admit" && !m.genericThinking(available).Supports("xhigh") {
					b.Fatal("missing xhigh")
				}
				// No consumer: stop deterministically at enqueue, before inference.
				if _, _, _, err := s.scheduleWithCapabilities(ctx, m, available, required, nil, nil, nil); !errors.Is(err, ErrMaxQueue) {
					b.Fatal(err)
				}
			}
		})
	}
}
