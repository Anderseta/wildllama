package server

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
	"golang.org/x/sync/semaphore"
)

type cancellationRoute struct {
	name    string
	path    string
	request func(bool) any
	native  bool
}

var cancellationRoutes = []cancellationRoute{
	{"native-chat", "/api/chat", func(stream bool) any {
		return api.ChatRequest{Model: "cancellation-model", Messages: []api.Message{{Role: "user", Content: "hello"}}, Stream: &stream}
	}, true},
	{"rendered-chat", "/api/chat", func(stream bool) any {
		return api.ChatRequest{Model: "cancellation-model", Messages: []api.Message{{Role: "user", Content: "hello"}}, Stream: &stream}
	}, false},
	{"generate", "/api/generate", func(stream bool) any {
		return api.GenerateRequest{Model: "cancellation-model", Prompt: "hello", Raw: true, Stream: &stream}
	}, false},
}

func TestNonStreamingInferenceDisconnectDoesNotWaitForLateProducer(t *testing.T) {
	for _, route := range cancellationRoutes {
		t.Run(route.name, func(t *testing.T) {
			s, started, releaseLate, finished := cancellationServer(t, route)
			defer releaseLate()
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			body, err := json.Marshal(route.request(false))
			if err != nil {
				t.Fatal(err)
			}
			request := httptest.NewRequest(http.MethodPost, route.path, bytes.NewReader(body)).WithContext(ctx)
			response := httptest.NewRecorder()
			returned := make(chan struct{})
			router := gin.New()
			router.POST(route.path, routeHandler(s, route))
			go func() { defer close(returned); router.ServeHTTP(response, request) }()
			waitStreamEvent(t, started, "non-streaming inference")
			cancel()
			waitStreamEvent(t, returned, "cancelled non-streaming handler before late producer exits")
			if response.Body.Len() != 0 {
				t.Fatalf("cancelled request wrote a response: %s", response.Body.String())
			}
			releaseLate()
			waitStreamEvent(t, finished, "late producer cleanup")
		})
	}
}

func TestNonStreamingProgressDisconnectDoesNotWaitForProducer(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	response := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(response)
	c.Request = httptest.NewRequest(http.MethodGet, "/progress", nil).WithContext(ctx)
	ch := make(chan any)
	returned := make(chan struct{})
	go func() { defer close(returned); waitForStream(c, ch) }()
	cancel()
	waitStreamEvent(t, returned, "cancelled non-streaming progress handler")
	if response.Body.Len() != 0 {
		t.Fatalf("cancelled progress wrote a response: %s", response.Body.String())
	}
}

// A cancelled inference can still deliver a queued token before returning its
// error. That callback must finish before its deferred runner lease can release.
func cancellationServer(t *testing.T, route cancellationRoute) (*Server, <-chan struct{}, func(), <-chan struct{}) {
	t.Helper()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	t.Setenv("OLLAMA_GO_TEMPLATE", "1")
	gin.SetMode(gin.TestMode)

	slot := semaphore.NewWeighted(1)
	started := make(chan struct{})
	late := make(chan struct{})
	finished := make(chan struct{})
	var unblock sync.Once
	releaseLate := func() { unblock.Do(func() { close(late) }) }
	t.Cleanup(releaseLate)
	var calls atomic.Int32
	run := func(ctx context.Context, emit func(string, bool)) error {
		if err := slot.Acquire(ctx, 1); err != nil {
			return err
		}
		first := calls.Add(1) == 1
		defer func() {
			slot.Release(1)
			if first {
				close(finished)
			}
		}()
		if !first {
			emit("second request", true)
			return nil
		}
		close(started)
		emit("first token", false)
		<-ctx.Done()
		<-late
		emit("queued after cancellation", false)
		return ctx.Err()
	}
	fixture := &mockRunner{}
	fixture.ChatFn = func(ctx context.Context, _ llm.ChatRequest, callback func(llm.ChatResponse)) error {
		return run(ctx, func(content string, done bool) {
			callback(llm.ChatResponse{Message: api.Message{Role: "assistant", Content: content}, Done: done, DoneReason: llm.DoneReasonStop})
		})
	}
	fixture.CompletionFn = func(ctx context.Context, _ llm.CompletionRequest, callback func(llm.CompletionResponse)) error {
		return run(ctx, func(content string, done bool) {
			callback(llm.CompletionResponse{Content: content, Done: done, DoneReason: llm.DoneReasonStop})
		})
	}
	s := newServerWithMockRunner(t, fixture)
	tmpl := "{{ range .Messages }}{{ .Content }}{{ end }}"
	kv := gguftest.KV{}
	if route.native {
		tmpl = ""
		kv["tokenizer.chat_template"] = "{{ messages[0]['content'] }}"
	}
	createMinimalGGUFModel(t, s, "cancellation-model", kv, tmpl, nil)
	return s, started, releaseLate, finished
}

func waitStreamEvent(t *testing.T, event <-chan struct{}, what string) {
	t.Helper()
	select {
	case <-event:
	case <-time.After(3 * time.Second):
		t.Fatalf("timed out waiting for %s", what)
	}
}

func routeHandler(s *Server, route cancellationRoute) gin.HandlerFunc {
	if route.path == "/api/generate" {
		return s.GenerateHandler
	}
	return s.ChatHandler
}

func TestInferenceTerminalRequiresSuccessfulReturn(t *testing.T) {
	for _, route := range cancellationRoutes {
		for _, lateError := range []bool{false, true} {
			name := route.name + "-disconnect"
			reason := llm.DoneReasonConnectionClosed
			var failure error
			if lateError {
				name, reason, failure = route.name+"-late-error", llm.DoneReasonStop, io.ErrUnexpectedEOF
			}
			t.Run(name, func(t *testing.T) {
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
						emit(llm.CompletionResponse{Content: "partial"})
						emit(llm.CompletionResponse{Done: true, DoneReason: reason})
						return failure
					},
					ChatFn: func(_ context.Context, _ llm.ChatRequest, emit func(llm.ChatResponse)) error {
						emit(llm.ChatResponse{Message: api.Message{Content: "partial"}})
						emit(llm.ChatResponse{Done: true, DoneReason: reason, Message: api.Message{ToolCalls: []api.ToolCall{{ID: "not-confirmed"}}}})
						return failure
					},
				}
				s := newServerWithMockRunner(t, runner)
				createMinimalGGUFModel(t, s, "cancellation-model", kv, tmpl, nil)
				for _, stream := range []bool{true, false} {
					w := createRequest(t, routeHandler(s, route), route.request(stream))
					body := w.Body.String()
					if !strings.Contains(body, `"error":`) || strings.Contains(body, `"done":true`) ||
						strings.Contains(body, "not-confirmed") || (stream && !strings.Contains(body, "partial")) || (!stream && w.Code < 400) {
						t.Errorf("stream=%t status=%d body=%s", stream, w.Code, body)
					}
				}
			})
		}
	}
}

func TestGenerateContextAfterSuccessfulCompletion(t *testing.T) {
	for _, tc := range []struct {
		name        string
		completion  error
		tokenize    error
		wantCalls   int32
		wantFailure string
	}{
		{"success", nil, nil, 1, ""},
		{"failed stream", io.ErrUnexpectedEOF, io.ErrClosedPipe, 0, io.ErrUnexpectedEOF.Error()},
		{"failed context", nil, io.ErrClosedPipe, 1, io.ErrClosedPipe.Error()},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
			t.Setenv("OLLAMA_GO_TEMPLATE", "1")
			var active atomic.Bool
			var tokenizations atomic.Int32
			runner := &mockRunner{
				CompletionFn: func(_ context.Context, _ llm.CompletionRequest, emit func(llm.CompletionResponse)) error {
					active.Store(true)
					defer active.Store(false)
					emit(llm.CompletionResponse{Content: "first-piece:"})
					emit(llm.CompletionResponse{Content: "last-piece", Done: true, DoneReason: llm.DoneReasonStop})
					return tc.completion
				},
				TokenizeFn: func(_ context.Context, text string) ([]int, error) {
					if strings.HasSuffix(text, "last-piece") {
						if !strings.HasSuffix(text, "first-piece:last-piece") {
							t.Errorf("incomplete continuation context: %q", text)
						}
						tokenizations.Add(1)
						if active.Load() {
							t.Error("requested continuation tokens before releasing the inference slot")
						}
						return []int{4, 7}, tc.tokenize
					}
					return []int{4}, nil
				},
			}
			s := newServerWithMockRunner(t, runner)
			createMinimalGGUFModel(t, s, "context-test", gguftest.KV{}, "{{ range .Messages }}{{ .Content }}{{ end }}", nil)
			for _, stream := range []bool{true, false} {
				tokenizations.Store(0)
				w := createRequest(t, s.GenerateHandler, api.GenerateRequest{Model: "context-test", Prompt: "hello", Stream: &stream})
				body := w.Body.String()
				if tokenizations.Load() != tc.wantCalls {
					t.Errorf("stream=%v: got %d continuation calls, want %d", stream, tokenizations.Load(), tc.wantCalls)
				}
				if tc.wantFailure != "" {
					if !strings.Contains(body, tc.wantFailure) || strings.Contains(body, `"done":true`) ||
						(stream && strings.Count(body, "last-piece") != 1) || (!stream && w.Code < 400) {
						t.Errorf("stream=%v status=%d body=%s", stream, w.Code, body)
					}
				} else if !strings.Contains(body, `"context":[4,7]`) || !strings.Contains(body, `"done":true`) || strings.Count(body, "last-piece") != 1 {
					t.Errorf("missing successful response: %s", body)
				}
			}
		})
	}
}

func TestInferenceHTTPDisconnectReleasesRunner(t *testing.T) {
	for _, route := range cancellationRoutes {
		t.Run(route.name, func(t *testing.T) {
			s, started, releaseLate, finished := cancellationServer(t, route)
			returned := make(chan struct{}, 2)
			router := gin.New()
			router.POST(route.path, func(c *gin.Context) {
				defer func() { returned <- struct{}{} }()
				routeHandler(s, route)(c)
			})
			httpServer := httptest.NewServer(router)
			t.Cleanup(func() {
				releaseLate()
				httpServer.Close()
			})
			client := &http.Client{Timeout: 3 * time.Second}
			request := func(stream bool) *http.Response {
				t.Helper()
				body, err := json.Marshal(route.request(stream))
				if err != nil {
					t.Fatal(err)
				}
				response, err := client.Post(httpServer.URL+route.path, "application/json", bytes.NewReader(body))
				if err != nil {
					t.Fatal(err)
				}
				return response
			}
			response := request(true)
			t.Cleanup(func() { response.Body.Close() })
			line, err := bufio.NewReader(response.Body).ReadString('\n')
			if err != nil || !strings.Contains(line, "first token") {
				t.Fatalf("first response %q, %v", line, err)
			}
			waitStreamEvent(t, started, "first inference")
			response.Body.Close()
			waitStreamEvent(t, returned, "HTTP handler after client disconnect before next token")
			releaseLate()
			waitStreamEvent(t, finished, "queued callback, error and runner lease release")

			second := request(false)
			defer second.Body.Close()
			body, err := io.ReadAll(second.Body)
			if err != nil || second.StatusCode != http.StatusOK || !bytes.Contains(body, []byte("second request")) {
				t.Fatalf("next inference could not use released runner: status=%d body=%s err=%v", second.StatusCode, body, err)
			}
		})
	}
}

type brokenStreamWriter struct {
	header http.Header
}

func (w *brokenStreamWriter) Header() http.Header     { return w.header }
func (*brokenStreamWriter) WriteHeader(int)           {}
func (*brokenStreamWriter) Write([]byte) (int, error) { return 0, io.ErrClosedPipe }
func (*brokenStreamWriter) Flush()                    {}
func (*brokenStreamWriter) CloseNotify() <-chan bool  { return make(chan bool) }

func TestInferenceWriterFailureCancelsRunner(t *testing.T) {
	for _, route := range cancellationRoutes {
		t.Run(route.name, func(t *testing.T) {
			s, started, releaseLate, finished := cancellationServer(t, route)
			body, err := json.Marshal(route.request(true))
			if err != nil {
				t.Fatal(err)
			}
			// Keep the parent request live: the handler itself must stop inference
			// on a write failure, rather than relying on net/http cancellation.
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			request := httptest.NewRequest(http.MethodPost, route.path, bytes.NewReader(body)).WithContext(ctx)
			request.Header.Set("Content-Type", "application/json")
			c, _ := gin.CreateTestContext(&brokenStreamWriter{header: make(http.Header)})
			c.Request = request
			returned := make(chan struct{})
			go func() {
				defer close(returned)
				routeHandler(s, route)(c)
			}()
			waitStreamEvent(t, started, "writer-failure inference")
			waitStreamEvent(t, returned, "handler write failure")
			releaseLate()
			waitStreamEvent(t, finished, "writer-failure runner release")
			if ctx.Err() != nil {
				t.Fatal("test parent context should still be live")
			}
			w := createRequest(t, routeHandler(s, route), route.request(false))
			if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), "second request") {
				t.Fatalf("next request blocked or failed: %d %s", w.Code, w.Body.String())
			}
		})
	}
}

func TestStreamResponseCancellationWhileWaiting(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	c, _ := gin.CreateTestContext(NewRecorder())
	c.Request = httptest.NewRequest(http.MethodGet, "/", nil).WithContext(ctx)
	finished := make(chan struct{})
	ch := make(chan any)
	defer close(ch)
	go func() {
		defer close(finished)
		streamResponse(c, ch)
	}()
	cancel()
	waitStreamEvent(t, finished, "stream cancellation while no producer token exists")
}

func TestInferenceParserErrorSurvivesChildCancellation(t *testing.T) {
	for _, generate := range []bool{false, true} {
		for _, stream := range []bool{false, true} {
			name := "chat"
			if generate {
				name = "generate"
			}
			if stream {
				name += "-stream"
			}
			t.Run(name, func(t *testing.T) {
				t.Setenv("OLLAMA_MODELS", t.TempDir())
				t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
				t.Setenv("OLLAMA_GO_TEMPLATE", "1")
				cancelled := make(chan error, 1)
				fixture := &mockRunner{CompletionFn: func(ctx context.Context, _ llm.CompletionRequest, callback func(llm.CompletionResponse)) error {
					callback(llm.CompletionResponse{Content: "<tool_call>gr", Done: true, DoneReason: llm.DoneReasonStop})
					cancelled <- ctx.Err()
					return ctx.Err()
				}}
				s := newServerWithMockRunner(t, fixture)
				createMinimalGGUFModel(t, s, "parser-base", nil, "{{ range .Messages }}{{ .Content }}{{ end }}", nil)
				w := createRequest(t, s.CreateHandler, api.CreateRequest{Model: "parser-error", From: "parser-base", Parser: "glm-4.7", Stream: new(bool)})
				if w.Code != http.StatusOK {
					t.Fatalf("create parser model: %d %s", w.Code, w.Body.String())
				}
				think := &api.ThinkValue{Value: false}
				if generate {
					w = createRequest(t, s.GenerateHandler, api.GenerateRequest{Model: "parser-error", Prompt: "hello", Think: think, Stream: &stream})
				} else {
					w = createRequest(t, s.ChatHandler, api.ChatRequest{Model: "parser-error", Messages: []api.Message{{Role: "user", Content: "hello"}}, Think: think, Stream: &stream})
				}
				if w.Code != http.StatusInternalServerError || !strings.Contains(w.Body.String(), "incomplete GLM tool call") {
					t.Fatalf("parser error was lost after stopping inference: %d %s", w.Code, w.Body.String())
				}
				select {
				case err := <-cancelled:
					if err != context.Canceled {
						t.Fatalf("parser did not cancel inference: %v", err)
					}
				case <-time.After(3 * time.Second):
					t.Fatal("runner did not return after parser failure")
				}
			})
		}
	}
}

func TestStreamKeepsInferenceErrorDetails(t *testing.T) {
	for _, started := range []bool{false, true} {
		router := gin.New()
		router.POST("/", func(c *gin.Context) {
			frames := make(chan any, 2)
			if started {
				frames <- api.ChatResponse{Message: api.Message{Role: "assistant", Content: "partial"}}
			}
			frames <- gin.H{"error": "out of memory", "status": 507, "code": "out_of_memory", "retryable": false, "request_id": "test-id"}
			close(frames)
			streamResponse(c, frames)
		})
		backend := httptest.NewServer(router)
		resp, err := http.Post(backend.URL, "application/json", nil)
		if err != nil {
			backend.Close()
			t.Fatal(err)
		}
		dec := json.NewDecoder(resp.Body)
		if started {
			var first api.ChatResponse
			err = dec.Decode(&first)
			if err != nil || first.Message.Content != "partial" {
				t.Errorf("first frame: %+v %v", first, err)
			}
		}
		var last map[string]any
		err = dec.Decode(&last)
		resp.Body.Close()
		backend.Close()
		want := 507
		if started {
			want = 200
		}
		if err != nil || resp.StatusCode != want || last["code"] != "out_of_memory" || last["request_id"] != "test-id" || last["retryable"] != false {
			t.Fatalf("started=%t status=%d final=%#v err=%v", started, resp.StatusCode, last, err)
		}
	}
}

func TestIncompleteNativeResponses(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, partial := range []bool{false, true} {
			r := gin.New()
			r.POST("/", func(c *gin.Context) {
				frames := make(chan any, 1)
				if partial {
					frames <- api.ChatResponse{Message: api.Message{Role: "assistant", Content: "partial"}}
				}
				close(frames)
				writeChatResponse(c, api.ChatRequest{Stream: &stream}, frames)
			})
			w := NewRecorder()
			r.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/", nil))
			want := http.StatusBadGateway
			if stream && partial {
				want = http.StatusOK
			}
			if w.Code != want || !strings.Contains(w.Body.String(), incompleteResponseMessage) {
				t.Fatalf("stream=%t partial=%t status=%d body=%s", stream, partial, w.Code, w.Body.String())
			}
		}
	}
}
