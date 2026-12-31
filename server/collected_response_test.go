package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/middleware"
)

func TestCollectedTerminal(t *testing.T) {
	for _, route := range cancellationRoutes {
		t.Run(route.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
			t.Setenv("OLLAMA_GO_TEMPLATE", "1")
			kv := gguftest.KV{}
			tmpl := "{{ range .Messages }}{{ .Content }}{{ end }}"
			if route.native {
				t.Setenv("OLLAMA_GO_TEMPLATE", "")
				tmpl = ""
				kv["tokenizer.chat_template"] = "{{ messages[0]['content'] }}"
			}
			runner := &mockRunner{
				CompletionFn: func(_ context.Context, _ llm.CompletionRequest, emit func(llm.CompletionResponse)) error {
					emit(llm.CompletionResponse{Content: "olá"})
					emit(llm.CompletionResponse{Content: " mun"})
					emit(llm.CompletionResponse{Content: "do", Done: true, DoneReason: llm.DoneReasonStop, EvalCount: 3})
					return nil
				},
				ChatFn: func(_ context.Context, _ llm.ChatRequest, emit func(llm.ChatResponse)) error {
					emit(llm.ChatResponse{Message: api.Message{Thinking: "pen"}})
					emit(llm.ChatResponse{Message: api.Message{Thinking: "sei", Content: "olá"}})
					emit(llm.ChatResponse{Message: api.Message{Content: " mun"}})
					emit(llm.ChatResponse{Message: api.Message{Content: "do"}, Done: true, DoneReason: llm.DoneReasonStop, EvalCount: 3})
					return nil
				},
			}
			s := newServerWithMockRunner(t, runner)
			createMinimalGGUFModel(t, s, "cancellation-model", kv, tmpl, nil)
			w := createRequest(t, routeHandler(s, route), route.request(false))
			var out struct {
				Message  api.Message
				Response string
				Done     bool
				Eval     int `json:"eval_count"`
			}
			if w.Code != 200 || json.Unmarshal(w.Body.Bytes(), &out) != nil || !out.Done || out.Eval != 3 || out.Message.Content+out.Response != "olá mundo" || route.native && out.Message.Thinking != "pensei" {
				t.Fatalf("%d %s", w.Code, w.Body.String())
			}
		})
	}
}

func TestCollectedChatLogprobsAndCalls(t *testing.T) {
	stream := false
	d := chatDelivery{parts: collectResponse(&stream)}
	ch := make(chan any, 5)
	for _, token := range []string{"alpha", "beta", "end"} {
		r := api.ChatResponse{Message: api.Message{ToolCalls: []api.ToolCall{{ID: token}}}, Done: token == "end", DoneReason: "stop", Logprobs: []api.Logprob{{TokenLogprob: api.TokenLogprob{Token: token}}}}
		d.emit(t.Context(), ch, &r)
	}
	if len(ch) != 0 {
		t.Fatal("premature response")
	}
	d.finish(t.Context(), ch, true)
	if len(ch) != 1 {
		t.Fatalf("got %d responses", len(ch))
	}
	got := (<-ch).(api.ChatResponse)
	if !got.Done || len(got.Logprobs) != 3 || len(got.Message.ToolCalls) != 3 {
		t.Fatal(got)
	}
	for i, token := range []string{"alpha", "beta", "end"} {
		if got.Message.ToolCalls[i].ID != token || got.Logprobs[i].Token != token {
			t.Fatal(got)
		}
	}
}

func TestConvertedEmbeddingLimits(t *testing.T) {
	s := &Server{}
	s.requestAdmission().limits.EmbedItems = 1
	s.requestAdmission().limits.DecodedBytes = 1
	router := gin.New()
	router.POST("/", middleware.ShareInferencePayload, middleware.EmbeddingsMiddleware(), s.EmbedHandler)
	for _, input := range []string{`["one","two"]`, `[{"audio":"YWJj"}]`, `{"image":"YWJj"}`} {
		w := httptest.NewRecorder()
		router.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/", strings.NewReader(`{"model":"test","input":`+input+`}`)))
		if w.Code != 413 || !strings.Contains(w.Body.String(), "embedding input") && !strings.Contains(w.Body.String(), "embedding media") {
			t.Fatalf("input %s: %d %s", input, w.Code, w.Body)
		}
	}
}

func BenchmarkCollectedResponse(b *testing.B) {
	for _, mode := range []string{"per-token", "joined"} {
		b.Run(mode, func(b *testing.B) {
			ctx := b.Context()
			b.ReportAllocs()
			for b.Loop() {
				ch := make(chan any)
				go func() {
					defer close(ch)
					d := chatDelivery{}
					if mode == "joined" {
						d.parts = &responseParts{}
					}
					for range 4096 {
						d.emit(ctx, ch, &api.ChatResponse{Message: api.Message{Content: "abcd"}})
					}
					d.emit(ctx, ch, &api.ChatResponse{Done: true, DoneReason: "stop", Message: api.Message{Content: "!"}})
					d.finish(ctx, ch, true)
				}()
				var receiver responseParts
				var final api.ChatResponse
				for val := range ch {
					var r api.ChatResponse
					if ptr, ok := val.(*api.ChatResponse); ok {
						r = *ptr
					} else {
						r = val.(api.ChatResponse)
					}
					if r.Done {
						final = r
					} else {
						receiver.append(r.Message.Content, r.Message.Thinking, r.Logprobs)
					}
				}
				receiver.finish(&final.Message.Content, &final.Message.Thinking, &final.Logprobs)
				if !final.Done || len(final.Message.Content) != 4096*4+1 {
					b.Fatal("lost output")
				}
			}
		})
	}
}
