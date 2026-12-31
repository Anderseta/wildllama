package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
)

type previewRunner struct {
	windowSizingRunner
	renders, counts int
}

func (r *previewRunner) ChatTemplateTokenCount(ctx context.Context, req llm.ChatRequest) (int, error) {
	r.counts++
	_, n, err := r.ApplyChatTemplateWithTokenCount(ctx, req)
	return n, err
}

func (r *previewRunner) ApplyChatTemplate(_ context.Context, req llm.ChatRequest) (string, error) {
	r.renders++
	return renderPrompt(r.model, req.Messages, req.Tools, req.Think)
}

func nativePreview(r *previewRunner, msgs []api.Message, budget int) *httptest.ResponseRecorder {
	w := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(w)
	c.Request = httptest.NewRequest(http.MethodPost, "/api/chat", nil)
	req := api.ChatRequest{Model: "preview", Messages: msgs, DebugRenderOnly: true}
	opts := &api.Options{Runner: api.Runner{NumCtx: budget}}
	new(Server).handleNativeChat(c, req, r.model, r, opts, msgs, time.Time{}, time.Time{}, nil)
	return w
}

func TestNativeChatPreviewUsesSelectedRender(t *testing.T) {
	gin.SetMode(gin.TestMode)
	m, msgs := windowHistory(t, 48, true, false)
	for _, budget := range []int{1 << 20, 31517, 4109} {
		r := &previewRunner{windowSizingRunner: windowSizingRunner{model: m}}
		var expected string
		for i, legal := range promptTruncationStarts(msgs) {
			if !legal {
				continue
			}
			h := promptHistory{messages: msgs}
			p, err := renderPrompt(m, h.selectInto(nil, i), nil, nil)
			if err != nil {
				t.Fatal(err)
			}
			if len(p) <= budget {
				expected = p
				break
			}
		}
		w := nativePreview(r, msgs, budget)
		var response api.ChatResponse
		if err := json.Unmarshal(w.Body.Bytes(), &response); err != nil || w.Code != 200 || response.DebugInfo == nil || expected == "" || response.DebugInfo.RenderedTemplate != expected || r.renders != 0 || r.counts != 0 || r.calls == 0 {
			t.Fatalf("budget=%d preview status=%d extra renders=%d counts=%d probes=%d err=%v", budget, w.Code, r.renders, r.counts, r.calls, err)
		}
	}
}

type boundedPreviewRunner struct{ *previewRunner }

func (r boundedPreviewRunner) RenderFittingChatTemplate(ctx context.Context, req llm.ChatRequest, budget int) (string, int, error) {
	p, n, err := r.ApplyChatTemplateWithTokenCount(ctx, req)
	if n > budget {
		p = ""
	}
	return p, n, err
}

func TestNativeChatPreviewBudgetAndIsolation(t *testing.T) {
	m, msgs := windowHistory(t, 48, true, false)
	r := boundedPreviewRunner{&previewRunner{windowSizingRunner: windowSizingRunner{model: m}}}
	var render nativePromptRender
	prepare := func(msgs []api.Message, budget int) llm.ChatRequest {
		req, _, err := prepareNativeChatRequest(t.Context(), m, r, &api.Options{Runner: api.Runner{NumCtx: budget}}, llm.ChatRequest{Messages: msgs}, true, &render)
		if err != nil {
			t.Fatal(err)
		}
		return req
	}
	req := prepare(msgs, 4109)
	want, err := renderPrompt(m, req.Messages, nil, nil)
	if err != nil || !render.ready || render.text != want || want == "" || r.calls <= 1 || r.counts != 0 {
		t.Fatalf("wrong selected prompt, probes=%d counts=%d err=%v", r.calls, r.counts, err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := render.resolve(ctx, r, req); err != context.Canceled {
		t.Fatal("cancelled preview reused")
	}
	large := []api.Message{{Role: "user", Content: "start"}, {Role: "assistant", Content: strings.Repeat("a", 1<<20)}}
	req = prepare(large, 2<<20)
	if render.ready || render.text != "" {
		t.Fatal("retained oversized or stale render")
	}
	if got, err := render.resolve(t.Context(), r, req); err != nil || len(got) < 1<<20 || r.renders != 1 {
		t.Fatalf("large prompt fallback, bytes=%d renders=%d err=%v", len(got), r.renders, err)
	}
}

func TestGenerateHandlerNativeRenderOnce(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_GO_TEMPLATE", "")
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	calls := 0
	r := &mockRunner{TemplateFn: func(_ context.Context, req llm.ChatRequest) (string, error) {
		calls++
		if len(req.Messages) != 2 || req.Messages[0].Role != "system" || req.Messages[1].Content != "question" {
			t.Fatalf("unexpected messages %v", req.Messages)
		}
		return "measured prompt", nil
	}, DetokenizeFn: func(context.Context, []int) (string, error) { return "earlier ", nil },
		CompletionResponse: llm.CompletionResponse{Done: true, Content: "ok", DoneReason: llm.DoneReasonStop}}
	s := newServerWithMockRunner(t, r)
	createMinimalGGUFModel(t, s, "preview-once", gguftest.KV{"tokenizer.chat_template": "{{ messages[0]['content'] }}"}, "", nil)
	stream := false
	w := createRequest(t, s.GenerateHandler, api.GenerateRequest{Model: "preview-once", System: "rules", Prompt: "question", Context: []int{1}, Stream: &stream})
	if w.Code != 200 || calls != 1 || r.CompletionRequest.Prompt != "earlier measured prompt" {
		t.Fatalf("status=%d calls=%d prompt=%q response=%s", w.Code, calls, r.CompletionRequest.Prompt, w.Body)
	}
}

func BenchmarkNativeChatPreview(b *testing.B) {
	gin.SetMode(gin.TestMode)
	for _, tc := range []struct {
		name          string
		turns, budget int
	}{{"few", 3, 65536}, {"history", 128, 1 << 20}, {"truncated", 128, 65536}} {
		b.Run(tc.name, func(b *testing.B) {
			m, msgs := windowHistory(b, tc.turns, true, false)
			r := &previewRunner{windowSizingRunner: windowSizingRunner{model: m}}
			b.ReportAllocs()
			for b.Loop() {
				w := nativePreview(r, msgs, tc.budget)
				if w.Code != 200 || !strings.Contains(w.Body.String(), "Continue") {
					b.Fatal(w.Code)
				}
			}
			b.ReportMetric(float64(r.calls+r.renders)/float64(b.N), "runner-calls/op")
		})
	}
}
