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

func TestSearchStreamStartsWithToolCall(t *testing.T) {
	for _, protocol := range []string{"messages", "responses", "responses-client-tool"} {
		t.Run(protocol, func(t *testing.T) {
			rec := httptest.NewRecorder()
			ctx, _ := gin.CreateTestContext(rec)
			base := BaseWriter{ResponseWriter: ctx.Writer}
			call := api.ToolCall{ID: "call", Function: api.ToolCallFunction{Name: "web_search"}}
			var writer io.Writer
			switch protocol {
			case "messages":
				inner := &AnthropicWriter{BaseWriter: base, stream: true, converter: anthropic.NewStreamConverter("m", "test", 0)}
				writer = &WebSearchAnthropicWriter{BaseWriter: base, stream: true, inner: inner, chatReq: &api.ChatRequest{}}
			default:
				if protocol == "responses-client-tool" {
					call.Function.Name = "get_weather"
				}
				inner := &ResponsesWriter{BaseWriter: base, stream: true, converter: openai.NewResponsesStreamConverter("r", "m", "test", openai.ResponsesRequest{})}
				writer = &WebSearchResponsesWriter{BaseWriter: base, inner: inner, chat: &api.ChatRequest{}}
			}
			// The native server sets NDJSON and flushes after every frame, even
			// when the adapter buffers the first call. An empty query stays local.
			ctx.Writer.Header().Set("Content-Type", "application/x-ndjson")
			enc := json.NewEncoder(writer)
			if err := enc.Encode(api.ChatResponse{Message: api.Message{ToolCalls: []api.ToolCall{call}}}); err != nil {
				t.Fatal(err)
			}
			ctx.Writer.Flush()
			if err := enc.Encode(api.ChatResponse{Done: true, DoneReason: "stop"}); err != nil {
				t.Fatal(err)
			}
			if got := rec.Result().Header.Get("Content-Type"); got != "text/event-stream" || !strings.HasPrefix(rec.Body.String(), "event: ") {
				t.Fatalf("stream content type = %q, body = %s", got, rec.Body.String())
			}
		})
	}
}

func TestSearchStreamFollowUpToolAndThinkingDeltas(t *testing.T) {
	rec := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(rec)
	base := BaseWriter{ResponseWriter: ctx.Writer}
	w := WebSearchAnthropicWriter{BaseWriter: base, stream: true, inner: &AnthropicWriter{BaseWriter: base}}
	msg := api.Message{Thinking: "check", ToolCalls: []api.ToolCall{{
		ID: "call", Function: api.ToolCallFunction{Name: "weather", Arguments: testArgs(map[string]any{"city": "Seattle"})},
	}}}
	response := w.combineServerAndFinalContent([]anthropic.ContentBlock{{Type: "web_search_tool_result", ToolUseID: "search"}}, api.ChatResponse{Message: msg}, anthropic.Usage{})
	if err := w.streamResponse(response); err != nil {
		t.Fatal(err)
	}
	deltas := map[int]anthropic.Delta{}
	for _, e := range parseSSEEvents(t, rec.Body.String()) {
		switch e.event {
		case "content_block_start":
			var start anthropic.ContentBlockStartEvent
			if err := json.Unmarshal([]byte(e.data), &start); err != nil {
				t.Fatal(err)
			}
			if start.Index == 2 && (start.ContentBlock.ID != "call" || start.ContentBlock.Name != "weather" || start.ContentBlock.Input.Len() != 0) {
				t.Errorf("unexpected tool start = %s", e.data)
			}
		case "content_block_delta":
			var delta anthropic.ContentBlockDeltaEvent
			if err := json.Unmarshal([]byte(e.data), &delta); err != nil {
				t.Fatal(err)
			}
			deltas[delta.Index] = delta.Delta
		}
	}
	if len(deltas) != 2 || deltas[1].Type != "thinking_delta" || deltas[1].Thinking != "check" ||
		deltas[2].Type != "input_json_delta" || deltas[2].PartialJSON != `{"city":"Seattle"}` {
		t.Fatalf("follow-up deltas = %+v", deltas)
	}
}

func TestAnthropicSearchFailureKeepsPreviousBlocks(t *testing.T) {
	enableCloudForTest(t)
	mock := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/chat" {
			// The first result triggered an invalid second search.
			_ = json.NewEncoder(w).Encode(api.ChatResponse{
				Done: true, Message: api.Message{Content: "Second.", ToolCalls: []api.ToolCall{{
					ID: "two", Function: api.ToolCallFunction{Name: "web_search"},
				}}},
			})
			return
		}
		_ = json.NewEncoder(w).Encode(anthropic.OllamaWebSearchResponse{Results: []anthropic.OllamaWebSearchResult{{Title: "Result A"}}})
	}))
	defer mock.Close()
	t.Setenv("OLLAMA_HOST", mock.URL)
	original := anthropic.WebSearchEndpoint
	anthropic.WebSearchEndpoint = mock.URL
	defer func() { anthropic.WebSearchEndpoint = original }()

	for _, stream := range []bool{false, true} {
		rec := httptest.NewRecorder()
		ctx, _ := gin.CreateTestContext(rec)
		base := BaseWriter{ResponseWriter: ctx.Writer}
		inner := &AnthropicWriter{BaseWriter: base, id: "msg_test", stream: stream, converter: anthropic.NewStreamConverter("msg_test", "test", 0)}
		writer := WebSearchAnthropicWriter{BaseWriter: base, inner: inner, stream: stream, chatReq: &api.ChatRequest{Model: "test"}}
		if err := writer.WriteModelResponse(api.ChatResponse{
			Done: true, Message: api.Message{Content: "First.", ToolCalls: []api.ToolCall{{
				ID: "one", Function: api.ToolCallFunction{Name: "web_search", Arguments: queryArgs("weather")},
			}}},
		}); err != nil {
			t.Fatal(err)
		}
		body := rec.Body.String()
		for _, part := range []string{"First.", `"id":"srvtoolu_test"`, "Result A", "Second.", `"id":"srvtoolu_test_2"`, `"tool_use_id":"srvtoolu_test_2"`, "invalid_request"} {
			if strings.Count(body, part) != 1 {
				t.Fatalf("stream=%t expected one %q in %s", stream, part, body)
			}
		}
	}
}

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

// Fail exactly one write. Any retry would append data after a truncated event.
type brokenEventStream struct {
	gin.ResponseWriter
	prefix string
	failed bool
}

func (w *brokenEventStream) Write(p []byte) (int, error) {
	if !w.failed && strings.HasPrefix(string(p), w.prefix) {
		w.failed = true
		return 0, io.ErrClosedPipe
	}
	return w.ResponseWriter.Write(p)
}

func (w *brokenEventStream) WriteString(s string) (int, error) {
	return w.Write([]byte(s))
}

func TestSearchStreamWriteFailure(t *testing.T) {
	for _, event := range []string{"event: response.web_search_call.searching", "event: response.output_text.delta", ": generation_progress"} {
		t.Run(event, func(t *testing.T) {
			rec := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(rec)
			dst := &brokenEventStream{ResponseWriter: c.Writer, prefix: event}
			base := BaseWriter{ResponseWriter: dst}
			inner := &ResponsesWriter{BaseWriter: base, stream: true, converter: openai.NewResponsesStreamConverter("r", "m", "test", openai.ResponsesRequest{})}
			w := WebSearchResponsesWriter{
				BaseWriter: base, inner: inner, chat: &api.ChatRequest{},
				search: func(context.Context, string) (*api.WebSearchResponse, error) {
					return &api.WebSearchResponse{}, nil
				},
				followUpStream: func(_ context.Context, _ []api.Message, _ api.Tools, yield func(api.ChatResponse) error) error {
					if err := yield(generationProgressFrame("tool_call")); err != nil {
						return err
					}
					return yield(api.ChatResponse{Done: true, Message: api.Message{Content: "answer"}})
				},
			}
			call := api.ToolCall{Function: api.ToolCallFunction{Name: "web_search", Arguments: queryArgs("query")}}
			err := w.WriteModelResponse(api.ChatResponse{Done: true, Message: api.Message{ToolCalls: []api.ToolCall{call}}})
			if err != io.ErrClosedPipe || strings.Contains(rec.Body.String(), "response.failed") {
				t.Errorf("write error = %v, appended failure = %v", err, strings.Contains(rec.Body.String(), "response.failed"))
			}
			size := rec.Body.Len()
			if _, err := w.Write([]byte(`{"prompt_progress":{"total":8}}`)); err != nil || rec.Body.Len() != size {
				t.Errorf("stream reopened after transport failure: %v", err)
			}
		})
	}
}

func TestSearchStreamFailureCancelsWorker(t *testing.T) {
	for _, cause := range []string{"broken ping", "malformed frame"} {
		t.Run(cause, func(t *testing.T) {
			rec := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(rec)
			base := BaseWriter{ResponseWriter: &brokenEventStream{ResponseWriter: c.Writer, prefix: "event: ping"}}
			worker, cancel := context.WithCancel(t.Context())
			defer cancel()
			w := WebSearchAnthropicWriter{
				BaseWriter: base, stream: true, loopInFlight: true, cancelLoop: cancel,
				inner: &AnthropicWriter{BaseWriter: base, stream: true},
			}
			if cause == "malformed frame" {
				if _, err := w.Write([]byte(`{"message":`)); err == nil {
					t.Fatal("accepted malformed frame")
				}
			} else if err := w.WriteModelResponse(generationProgressFrame("tool_call")); err != io.ErrClosedPipe {
				t.Fatalf("ping error = %v", err)
			}
			if worker.Err() != context.Canceled {
				t.Errorf("worker still active after %s", cause)
			}
			if _, err := w.Write([]byte(`{"error":"late"}`)); err != nil || rec.Body.Len() != 0 {
				t.Fatalf("write error = %v, body = %q", err, rec.Body.String())
			}
		})
	}
}

func TestCompatibilityFailedWrite(t *testing.T) {
	protocols := append(generationProgressProtocols(), generationProgressProtocol{
		name: "Completions",
		writer: func(w gin.ResponseWriter, stream bool) io.Writer {
			return &CompleteWriter{BaseWriter: BaseWriter{ResponseWriter: w}, stream: stream}
		},
	})
	for _, p := range protocols {
		t.Run(p.name, func(t *testing.T) {
			rec := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(rec)
			w := p.writer(&brokenEventStream{ResponseWriter: c.Writer}, true)
			if err := json.NewEncoder(w).Encode(api.ChatResponse{Message: api.Message{Content: "text"}}); err != io.ErrClosedPipe {
				t.Fatal(err)
			}
			if _, err := w.Write([]byte(`{"error":"late"}`)); err != nil || rec.Body.Len() != 0 {
				t.Fatalf("stream reopened after transport failure: %v, body = %q", err, rec.Body.String())
			}
		})
	}
}

func TestCompatibilityProgressUsage(t *testing.T) {
	for _, mode := range []string{"messages", "messages-search"} {
		t.Run(mode, func(t *testing.T) {
			rec := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(rec)
			base := BaseWriter{ResponseWriter: c.Writer}
			inner := &AnthropicWriter{BaseWriter: base, stream: true, converter: anthropic.NewStreamConverter("m", "test", 42)}
			var w io.Writer = inner
			if mode == "messages-search" {
				w = &WebSearchAnthropicWriter{BaseWriter: base, inner: inner, stream: true}
			}
			writeGenerationProgressFrame(t, w, api.ChatResponse{
				PromptProgress: &api.PromptProgress{Processed: 12, Total: 12},
				Metrics:        api.Metrics{PromptEvalCount: 12, PromptEvalCachedCount: testIntPtr(5)},
			})
			writeGenerationProgressFrame(t, w, api.ChatResponse{Message: api.Message{Content: "answer"}})
			events := parseSSEEvents(t, rec.Body.String())
			var start anthropic.MessageStartEvent
			if len(events) < 2 || events[1].event != "message_start" || json.Unmarshal([]byte(events[1].data), &start) != nil {
				t.Fatalf("missing message_start: %s", rec.Body.String())
			}
			if u := start.Message.Usage; u.InputTokens != 7 || optionalIntValue(u.CacheReadInputTokens) != 5 {
				t.Fatalf("lost measured prompt usage at message_start: %+v", u)
			}
		})
	}
}
