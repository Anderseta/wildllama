package middleware

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/anthropic"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/openai"
)

func TestCompatibilityStreamCompletesOnce(t *testing.T) {
	for _, kind := range []string{"chat", "complete", "messages", "messages-search", "responses"} {
		for _, last := range []string{`{"error":""}`, `{"done":true,"done_reason":"stop"}`} {
			t.Run(kind+"/"+last, func(t *testing.T) {
				rec := httptest.NewRecorder()
				ctx, _ := gin.CreateTestContext(rec)
				base := BaseWriter{ResponseWriter: ctx.Writer}
				var writer io.Writer
				switch kind {
				case "chat":
					writer = &ChatWriter{BaseWriter: base, stream: true}
				case "complete":
					writer = &CompleteWriter{BaseWriter: base, stream: true}
				case "responses":
					writer = &ResponsesWriter{BaseWriter: base, stream: true, converter: openai.NewResponsesStreamConverter("r", "m", "test", openai.ResponsesRequest{})}
				default:
					inner := &AnthropicWriter{BaseWriter: base, stream: true, converter: anthropic.NewStreamConverter("m", "test", 0)}
					writer = inner
					if kind == "messages-search" {
						writer = &WebSearchAnthropicWriter{BaseWriter: base, stream: true, inner: inner}
					}
				}
				write := func(s string) {
					t.Helper()
					if n, err := writer.Write([]byte(s)); err != nil || n != len(s) {
						t.Fatalf("write = %d, %v", n, err)
					}
				}
				write(last)
				initial := rec.Body.String()
				if got := rec.Result().Header.Get("Content-Type"); got != "text/event-stream" {
					t.Errorf("stream has content type %q", got)
				}
				if strings.Contains(last, "error") && !strings.Contains(initial, "error") {
					t.Errorf("missing failure: %s", initial)
				}
				write(`{"prompt_progress":{"total":6}}`)
				write(`{"error":"late failure"}`)
				write(`{"done":true,"message":{"content":"late text"},"response":"late text"}`)
				if rec.Body.String() != initial {
					t.Errorf("stream reopened after terminal packet: %s", rec.Body.String()[len(initial):])
				}
			})
		}
	}
}

func TestCompatibilityHTTPFailureEndsStream(t *testing.T) {
	for _, code := range []int{http.StatusBadRequest, http.StatusUnauthorized} {
		for _, kind := range []string{"chat", "complete", "responses"} {
			t.Run(http.StatusText(code)+"/"+kind, func(t *testing.T) {
				rec := httptest.NewRecorder()
				ctx, _ := gin.CreateTestContext(rec)
				ctx.Writer.WriteHeader(code)
				base := BaseWriter{ResponseWriter: ctx.Writer}
				var writer io.Writer
				switch kind {
				case "chat":
					writer = &ChatWriter{BaseWriter: base, stream: true}
				case "complete":
					writer = &CompleteWriter{BaseWriter: base, stream: true}
				default:
					writer = &ResponsesWriter{BaseWriter: base, stream: true}
				}
				for _, payload := range []string{`{"error":"invalid request"}`, `{"prompt_progress":{"total":8}}`, `{"done":true}`} {
					if n, err := writer.Write([]byte(payload)); n != len(payload) || err != nil {
						t.Fatalf("write = %d, %v", n, err)
					}
				}
				if rec.Code != code || !json.Valid(rec.Body.Bytes()) {
					t.Fatalf("expected a single JSON failure, got %d %s", rec.Code, rec.Body.String())
				}
			})
		}
	}
}

func TestCompatibilityFollowUpKeepsUsageAcrossChunks(t *testing.T) {
	ctx, _ := gin.CreateTestContext(httptest.NewRecorder())
	w := WebSearchResponsesWriter{
		inner: &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, stream: true, converter: openai.NewResponsesStreamConverter("r", "m", "test", openai.ResponsesRequest{})},
		followUpStream: func(_ context.Context, _ []api.Message, _ api.Tools, yield func(api.ChatResponse) error) error {
			if err := yield(api.ChatResponse{Message: api.Message{Content: "answer"}, Metrics: api.Metrics{PromptEvalCount: 16, PromptEvalCachedCount: testIntPtr(7)}}); err != nil {
				return err
			}
			return yield(api.ChatResponse{Done: true, Metrics: api.Metrics{EvalCount: 5}})
		},
	}
	got, _, err := w.callFollowUpStream(context.Background(), nil, nil)
	if err != nil || got.PromptEvalCount != 16 || optionalIntValue(got.PromptEvalCachedCount) != 7 || got.EvalCount != 5 {
		t.Fatalf("incomplete usage %v: %+v", err, got.Metrics)
	}
}

func TestCompatibilityStreamUsageCombinesFrames(t *testing.T) {
	for _, kind := range []string{"chat", "complete", "messages", "responses"} {
		t.Run(kind, func(t *testing.T) {
			rec := httptest.NewRecorder()
			ctx, _ := gin.CreateTestContext(rec)
			base := BaseWriter{ResponseWriter: ctx.Writer}
			opts := &openai.StreamOptions{IncludeUsage: true}
			var writer io.Writer
			want := []string{`"prompt_tokens":12`, `"completion_tokens":6`, `"cached_tokens":5`}
			switch kind {
			case "chat":
				writer = &ChatWriter{BaseWriter: base, stream: true, streamOptions: opts}
			case "complete":
				writer = &CompleteWriter{BaseWriter: base, stream: true, streamOptions: opts}
			case "messages":
				writer = &AnthropicWriter{BaseWriter: base, stream: true, converter: anthropic.NewStreamConverter("m", "test", 42)}
				want = []string{`"input_tokens":7`, `"output_tokens":6`, `"cache_read_input_tokens":5`}
			case "responses":
				writer = &ResponsesWriter{BaseWriter: base, stream: true, converter: openai.NewResponsesStreamConverter("r", "m", "test", openai.ResponsesRequest{})}
				want = []string{`"input_tokens":12`, `"output_tokens":6`, `"cached_tokens":5`}
			}
			// An empty heartbeat carries counters without starting a message.
			// The next count is cumulative rather than additive.
			enc := json.NewEncoder(writer)
			for _, m := range []api.ChatResponse{
				{PromptProgress: &api.PromptProgress{Processed: 12, Total: 12}, Metrics: api.Metrics{PromptEvalCount: 12, PromptEvalCachedCount: testIntPtr(5)}},
				{Metrics: api.Metrics{EvalCount: 4}},
				{Done: true, DoneReason: "stop", Metrics: api.Metrics{EvalCount: 6}},
			} {
				if err := enc.Encode(m); err != nil {
					t.Fatal(err)
				}
			}
			for _, part := range want {
				if !strings.Contains(rec.Body.String(), part) {
					t.Errorf("missing %s: %s", part, rec.Body.String())
				}
			}
		})
	}
}

func TestCompatibilityLateCacheMetrics(t *testing.T) {
	w := WebSearchAnthropicWriter{loopBaseInputTok: 12, loopBaseOutputTok: 4}
	w.usage.observe(api.Metrics{PromptEvalCount: 12, PromptEvalCachedCount: testIntPtr(5), EvalCount: 6})
	// Counts include the initial pass and a follow-up with 20 fresh input tokens.
	usage := anthropic.Usage{InputTokens: 32, OutputTokens: 10}
	w.applyObservedUsageDeltaToUsage(&usage)
	if usage.InputTokens != 27 || optionalIntValue(usage.CacheReadInputTokens) != 5 || usage.OutputTokens != 12 {
		t.Fatalf("cache counted twice: %+v", usage)
	}
}

type shortTerminal struct{ gin.ResponseWriter }

func (w shortTerminal) Write(p []byte) (int, error) {
	if string(p) == "data: [DONE]\n\n" {
		return 2, nil
	}
	return w.ResponseWriter.Write(p)
}

func TestCompatibilityAbortedSearchCancelsWorker(t *testing.T) {
	rec := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(rec)
	base := BaseWriter{ResponseWriter: ctx.Writer}
	worker, cancel := context.WithCancel(context.Background())
	defer cancel()
	w := WebSearchAnthropicWriter{
		BaseWriter: base, inner: &AnthropicWriter{BaseWriter: base, stream: true},
		stream: true, loopInFlight: true, cancelLoop: cancel,
	}
	if _, err := w.Write([]byte(`{"error":"generation interrupted"}`)); err != nil {
		t.Fatal(err)
	}
	if worker.Err() != context.Canceled || !strings.HasPrefix(rec.Body.String(), "event: error\n") {
		t.Fatalf("worker = %v, stream = %q", worker.Err(), rec.Body.String())
	}
}

func TestCompatibilityShortTerminal(t *testing.T) {
	ctx, _ := gin.CreateTestContext(httptest.NewRecorder())
	base := BaseWriter{ResponseWriter: shortTerminal{ctx.Writer}}
	for _, w := range []io.Writer{&ChatWriter{BaseWriter: base, stream: true}, &CompleteWriter{BaseWriter: base, stream: true}} {
		if err := json.NewEncoder(w).Encode(api.ChatResponse{Done: true}); err != io.ErrShortWrite {
			t.Errorf("%T terminal error = %v", w, err)
		}
	}
}
