package llm

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"testing/iotest"
	"time"

	"github.com/ollama/ollama/api"
	"golang.org/x/sync/semaphore"
)

type streamFixtureBody struct {
	io.Reader
	closes atomic.Int32
}

func (b *streamFixtureBody) Close() error {
	b.closes.Add(1)
	return nil
}

type streamFixtureTransport struct {
	body   io.ReadCloser
	status int
}

func (tr streamFixtureTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Body != nil {
		req.Body.Close()
	}
	if req.URL.Path == "/health" {
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(`{"status":"ok"}`))}, nil
	}
	return &http.Response{StatusCode: tr.status, Body: tr.body}, nil
}

func runStreamFixture(t *testing.T, ctx context.Context, chat bool, status int, input io.Reader, observe func(string)) (bool, error) {
	t.Helper()
	body := &streamFixtureBody{Reader: input}
	s := &llamaServerRunner{options: api.DefaultOptions(), sem: semaphore.NewWeighted(1),
		client: &http.Client{Transport: streamFixtureTransport{body: body, status: status}}}
	done := false
	var err error
	if chat {
		err = s.Chat(ctx, ChatRequest{}, func(r ChatResponse) {
			done = done || r.Done || len(r.Message.ToolCalls) > 0
			if observe != nil {
				observe(r.Message.Content)
			}
		})
	} else {
		err = s.Completion(ctx, CompletionRequest{Prompt: "test"}, func(r CompletionResponse) {
			done = done || r.Done
			if observe != nil {
				observe(r.Content)
			}
		})
	}
	if n := body.closes.Load(); n != 1 {
		t.Fatalf("stream closed %d times", n)
	}
	if !s.sem.TryAcquire(1) {
		t.Fatal("stream retained runner slot")
	}
	s.sem.Release(1)
	return done, err
}

func TestNativeStreamInterruptedFinalLine(t *testing.T) {
	const prefix = "data: " + `{"content":"kept","choices":[{"delta":{"content":"kept"}}]}` + "\n\n"
	const terminal = "data: " + `{"stop":true,"choices":[{"finish_reason":"tool_calls","delta":{"tool_calls":[{"index":0,"function":{"name":"write","arguments":"{}"}}]}}]}`
	const partial = "data: " + `{"content":"discard","choices":[{"delta":{"content":"discard"}}]}`
	for _, tc := range []struct {
		name, tail string
		end        error
		wantDone   bool
	}{
		{"interrupted terminal", terminal, io.ErrUnexpectedEOF, false},
		{"interrupted text", partial, io.ErrUnexpectedEOF, false},
		{"broken json", "data: {", io.ErrUnexpectedEOF, false},
		{"clean EOF", terminal, io.EOF, true},
		{"terminated before interruption", terminal + "\n", io.ErrUnexpectedEOF, true},
	} {
		for _, chat := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s/chat=%t", tc.name, chat), func(t *testing.T) {
				reader := io.MultiReader(strings.NewReader(prefix+tc.tail), iotest.ErrReader(tc.end))
				var seen strings.Builder
				done, err := runStreamFixture(t, t.Context(), chat, 200, reader, func(s string) { seen.WriteString(s) })
				if seen.String() != "kept" || done != tc.wantDone || (err == nil) != tc.wantDone ||
					(!tc.wantDone && !strings.Contains(err.Error(), tc.end.Error())) {
					t.Fatalf("content=%q done=%t error=%v", seen.String(), done, err)
				}
			})
		}
	}
}

func TestNativeStreamChatChoiceIdentity(t *testing.T) {
	const start = `data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"name":"write","arguments":"{"}}]}}]}` + "\n\n"
	const finish = `"finish_reason":"tool_calls","delta":{"tool_calls":[{"index":0,"function":{"arguments":"}"}}]}`
	for _, tc := range []struct {
		name, prefix, choices string
		wantDone              bool
		wantStatus            int
	}{
		{"same choice", start, `[{"index":0,` + finish + `}]`, true, 0},
		{"changed index", start, `[{"index":1,` + finish + `}]`, false, 0},
		{"negative index", start, `[{"index":-1,` + finish + `}]`, false, 0},
		{"sibling choice", start, `[{"index":0,` + finish + `},{"index":1,"finish_reason":"error"}]`, false, 0},
		{"failed choice", start, `[{"index":0,"error":{"code":503,"message":"aborted"},` + finish + `}]`, false, 503},
		{"ignored message", "", `[{"index":0,"message":{"content":"lost"},"finish_reason":"stop"}]`, false, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			stream := tc.prefix + `data: {"choices":` + tc.choices + `}` + "\n\n"
			done, err := runStreamFixture(t, t.Context(), true, 200, strings.NewReader(stream), nil)
			if done != tc.wantDone || (err == nil) != tc.wantDone {
				t.Fatalf("chat choice: done=%v err=%v", done, err)
			}
			var status api.StatusError
			if tc.wantStatus != 0 && (!errors.As(err, &status) || status.StatusCode != tc.wantStatus) {
				t.Errorf("lost choice error: %v", err)
			}
		})
	}
}

func TestNativeStreamMalformedToolBatch(t *testing.T) {
	const first = `{"index":0,"id":"abc","type":"function","function":{"name":"write","arguments":"{}"}}`
	for _, tc := range []struct {
		name, tools, wantError string
	}{
		{"missing batch", `[]`, "without tool calls"},
		{"null sibling", `[` + first + `,null]`, "missing tool call index"},
		{"missing index", `[` + first + `,{"function":{"name":"_other"}}]`, "missing tool call index"},
		{"null index", `[` + first + `,{"index":null,"function":{"name":"_other"}}]`, "missing tool call index"},
		{"ambiguous ID", `[` + first + `,{"index":1,"id":"abc","function":{"name":"read","arguments":"{}"}}]`, "duplicate tool call ID"},
		{"unsupported type", `[` + first + `,{"index":1,"type":"custom","function":{"name":"read","arguments":"{}"}}]`, "unsupported tool call type"},
		{"null arguments", `[` + first + `,{"index":1,"function":{"name":"read","arguments":null}}]`, "invalid tool call arguments"},
		{"null continuation", `[` + first + `,{"index":0,"function":{"arguments":null}}]`, "invalid tool call arguments"},
		{"legacy omitted arguments", `[{"index":0,"function":{"name":"read"}}]`, ""},
		{"legacy without IDs", `[{"index":0,"function":{"name":"write","arguments":"{}"}},{"index":1,"function":{"name":"read","arguments":"{}"}}]`, ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			input := fmt.Sprintf(`data: {"choices":[{"finish_reason":"tool_calls","delta":{"tool_calls":%s}}]}`, tc.tools) + "\n\n"
			done, err := runStreamFixture(t, t.Context(), true, 200, strings.NewReader(input), nil)
			if tc.wantError == "" {
				if !done || err != nil {
					t.Fatalf("legacy batch rejected: %v", err)
				}
			} else if done || err == nil || !strings.Contains(err.Error(), tc.wantError) {
				t.Fatalf("invalid tool batch: done=%v err=%v", done, err)
			}
		})
	}
}

func TestNativeStreamNullToolFragmentAtLimit(t *testing.T) {
	const stream = `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"write","arguments":"{}"}}]}}]}

data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":null}}]},"finish_reason":"length"}]}

`
	runner, _, _ := terminalTestRunner(t, stream, nil)
	var done bool
	err := runner.Chat(t.Context(), ChatRequest{}, func(r ChatResponse) {
		if len(r.Message.ToolCalls) != 0 {
			t.Error("exposed a tool from an invalid batch")
		}
		if r.Done {
			done = r.DoneReason == DoneReasonLength && r.ToolCallsTruncated
		}
	})
	if err != nil || !done {
		t.Fatalf("lost length termination: done=%v err=%v", done, err)
	}
}

func TestNativeStreamMultilineData(t *testing.T) {
	const partial = "data: {\"choices\":[{\"delta\":{\"content\":\"A\"}}\r\n" +
		": heartbeat\r\nid: 2\r\ndata: ],\"content\":\"A\"}\r\n\r\n"
	const terminal = "data: {\n" +
		"data: \"stop\":true,\"choices\":[{\"finish_reason\":\"stop\",\n" +
		"data: \"delta\":{\"content\":\"B\"}}],\"content\":\"B\"}\n\n"
	for _, chat := range []bool{false, true} {
		t.Run(fmt.Sprintf("chat=%t", chat), func(t *testing.T) {
			var content strings.Builder
			done, err := runStreamFixture(t, t.Context(), chat, 200, iotest.OneByteReader(strings.NewReader(partial+terminal)), func(s string) { content.WriteString(s) })
			if !done || err != nil || content.String() != "AB" {
				t.Fatalf("content=%q done=%t err=%v", content.String(), done, err)
			}
			failure := "event: error\ndata: {\"code\":429,\ndata: \"message\":\"busy\"}\n\n"
			done, err = runStreamFixture(t, t.Context(), chat, 200, strings.NewReader(failure+terminal), nil)
			var status api.StatusError
			if done || !errors.As(err, &status) || status.StatusCode != 429 || status.ErrorMessage != "busy" {
				t.Fatalf("done=%t err=%v", done, err)
			}
			broken := "data: {\n\ndata: \"stop\":true,\"choices\":[{\"finish_reason\":\"stop\"}]}\n\n"
			done, err = runStreamFixture(t, t.Context(), chat, 200, strings.NewReader(broken), nil)
			if done || err == nil {
				t.Fatalf("joined unrelated events: done=%t err=%v", done, err)
			}
			truncated := io.MultiReader(strings.NewReader(strings.TrimSpace(terminal)), iotest.ErrReader(io.ErrUnexpectedEOF))
			done, err = runStreamFixture(t, t.Context(), chat, 200, truncated, nil)
			if done || err == nil || !strings.Contains(err.Error(), "unexpected EOF") {
				t.Fatalf("accepted truncated event: done=%t err=%v", done, err)
			}
		})
	}
}

func TestNativeStreamMultilineLimit(t *testing.T) {
	// Each individual line fits, but the assembled event would exceed the cap.
	line := "data: \"extra\":\"" + strings.Repeat("x", llamaServerStreamMaxBufferSize/2) + "\",\n"
	input := io.MultiReader(strings.NewReader("data: {\n"), strings.NewReader(line), strings.NewReader(line), strings.NewReader("data: \"stop\":true}\n\n"))
	done, err := runStreamFixture(t, t.Context(), false, 200, input, nil)
	if done || err == nil || !strings.Contains(err.Error(), "stream event exceeded 8 MB limit") {
		t.Fatalf("oversized event: done=%t err=%v", done, err)
	}
}

func TestNativeStreamToolFragmentErrorOverridesBatch(t *testing.T) {
	const prefix = `data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"first","arguments":"{}"}}]}}]}` + "\n\n"
	const failure = `"error":{"code":503,"message":"generation failed"},`
	for where, delta := range map[string]string{
		"delta":    `{` + failure + `"tool_calls":[]}`,
		"tool":     `{"tool_calls":[{` + failure + `"index":1,"function":{"name":"second","arguments":"{}"}}]}`,
		"function": `{"tool_calls":[{"index":1,"function":{` + failure + `"name":"second","arguments":"{}"}}]}`,
	} {
		t.Run(where, func(t *testing.T) {
			stream := prefix + `data: {"choices":[{"delta":` + delta + `,"finish_reason":"tool_calls"}]}` + "\n\n"
			done, err := runStreamFixture(t, t.Context(), true, 200, strings.NewReader(stream), nil)
			var status api.StatusError
			if done || !errors.As(err, &status) || status.StatusCode != 503 || status.ErrorMessage != "generation failed" {
				t.Fatalf("failed tool batch: done=%v err=%v", done, err)
			}
		})
	}
}

func TestNativeStreamFailedTerminalDoesNotPublishTools(t *testing.T) {
	for _, reason := range []string{"error", "cancelled", "aborted", "timeout", "content_filter", "interrupted", "incomplete", "unknown_reason"} {
		for _, chat := range []bool{true, false} {
			t.Run(fmt.Sprintf("%s/chat=%t", reason, chat), func(t *testing.T) {
				stream := fmt.Sprintf(`data: {"stop":true,"stop_type":%q,"choices":[{"finish_reason":%q,"delta":{"tool_calls":[{"index":0,"function":{"name":"write","arguments":"{}"}}]}}]}`, reason, reason) + "\n\n"
				done, err := runStreamFixture(t, t.Context(), chat, 200, strings.NewReader(stream), nil)
				if done || err == nil || !strings.Contains(err.Error(), reason) {
					t.Fatalf("failed terminal exposed a result: done=%t err=%v", done, err)
				}
			})
		}
	}
}

func TestNativeStreamMetadataAndErrorEvents(t *testing.T) {
	for _, chat := range []bool{true, false} {
		t.Run(fmt.Sprintf("chat=%t", chat), func(t *testing.T) {
			stream := "id: 45\r\nretry: 500\r\nevent: message\r\ndata: " + `{"stop":true,"choices":[{"finish_reason":"stop"}]}` + "\r\n\r\n"
			done, err := runStreamFixture(t, t.Context(), chat, 200, strings.NewReader(stream), nil)
			if !done || err != nil {
				t.Errorf("legal SSE metadata rejected: %v", err)
			}
			stream = "event: error\n:heartbeat\nid: 46\ndata: " + `{"message":"CUDA error: out of memory"}` + "\n\n"
			done, err = runStreamFixture(t, t.Context(), chat, 200, strings.NewReader(stream), nil)
			if done || err == nil || !IsOutOfMemory(err) {
				t.Errorf("lost native error: done=%t err=%v", done, err)
			}
			stream = "event: error\ndata:  \n\n" + `data: {"stop":true,"choices":[{"finish_reason":"stop"}]}` + "\n\n"
			done, err = runStreamFixture(t, t.Context(), chat, 200, strings.NewReader(stream), nil)
			if done || err == nil || !strings.Contains(err.Error(), "error event") {
				t.Errorf("empty SSE error allowed success: done=%t err=%v", done, err)
			}
			done, err = runStreamFixture(t, t.Context(), chat, 200, strings.NewReader("data: [DONE]\n\n"), nil)
			if done || err == nil || !strings.Contains(err.Error(), "without a completion marker") {
				t.Errorf("bare DONE marker: done=%t err=%v", done, err)
			}
		})
	}
}

func TestNativeStreamCleanupBoundsBytes(t *testing.T) {
	for _, status := range []int{200, 503} {
		for _, chat := range []bool{true, false} {
			t.Run(fmt.Sprintf("%d/chat=%t", status, chat), func(t *testing.T) {
				data := strings.Repeat("x", 256<<10)
				if status == 200 {
					data = `data: {"stop":true,"choices":[{"finish_reason":"stop"}]}` + "\n\n" + data
				}
				input := strings.NewReader(data)
				done, err := runStreamFixture(t, t.Context(), chat, status, input, nil)
				if done != (status == 200) || (err == nil) != done {
					t.Fatalf("status=%d done=%t error=%t", status, done, err != nil)
				}
				if n := len(data) - input.Len(); n > 64<<10+llamaServerStreamInitialBufferSize {
					t.Fatalf("read %d bytes despite a terminal result", n)
				}
			})
		}
	}
}

func TestNativeStreamRetainsErrorStatusAndMessage(t *testing.T) {
	for _, chat := range []bool{true, false} {
		for _, tc := range []struct {
			name, stream string
			want         int
		}{
			{"request", `data: {"error":{"message":"request rejected","code":400}}`, 400},
			{"string error", `data: {"error":"request rejected","code":429}`, 429},
			{"outer code", `data: {"error":{"message":"request rejected"},"code":503}`, 503},
			{"outer message", `data: {"error":{"code":422},"message":"request rejected"}`, 422},
			{"symbolic code", `data: {"code":429,"error":{"code":"rate_limit","message":"request rejected"}}`, 429},
			{"quoted inner code", `data: {"code":503,"error":{"code":"429","message":"request rejected"}}`, 429},
			{"quoted envelope code", `data: {"code":"403","error":"request rejected"}`, 403},
			{"invalid quoted code", `data: {"code":503,"error":{"code":"+400","message":"request rejected"}}`, 503},
			{"blank inner message", `data: {"code":503,"message":"request rejected","error":{"code":null,"message":" "}}`, 503},
			{"inner details", `data: {"error":{"code":409,"message":"request rejected"},"code":500,"message":"fallback"}`, 409},
			{"capacity", "event: error\n" + `data: {"message":"request rejected","code":429}`, 429},
			{"not a status", `data: {"error":{"message":"request rejected","code":200}}`, 500},
		} {
			t.Run(fmt.Sprintf("%s/chat=%t", tc.name, chat), func(t *testing.T) {
				done, err := runStreamFixture(t, t.Context(), chat, 200, strings.NewReader(tc.stream+"\n\n"), nil)
				var status api.StatusError
				if done || !errors.As(err, &status) || status.StatusCode != tc.want || status.ErrorMessage != "request rejected" {
					t.Fatalf("done=%t status=%d error=%v", done, status.StatusCode, err)
				}
			})
		}
	}
}

func TestNativeStreamNestedFailureClassification(t *testing.T) {
	for _, tc := range []struct {
		name, choice, message string
		want                  int
	}{
		{"choice", `"error":{"code":500,"message":"Compute error."}`, "model compute failed", 422},
		{"delta", `"delta":{"error":"CUDA error: out of memory"}`, "out of memory", 507},
		{"tool", `"delta":{"tool_calls":[{"error":{"message":"busy","code":"429"}}]}`, "busy", 429},
	} {
		t.Run(tc.name, func(t *testing.T) {
			input := `data: {"choices":[{"finish_reason":"stop",` + tc.choice + `}]}` + "\n\n"
			done, err := runStreamFixture(t, t.Context(), true, 200, strings.NewReader(input), nil)
			var status api.StatusError
			if done || !errors.As(err, &status) || status.StatusCode != tc.want || !strings.Contains(status.ErrorMessage, tc.message) {
				t.Fatalf("nested error: done=%t status=%d err=%v", done, status.StatusCode, err)
			}
		})
	}
}

type failedStreamClose struct{ *streamFixtureBody }

func (b failedStreamClose) Close() error {
	_ = b.streamFixtureBody.Close()
	return io.ErrUnexpectedEOF
}

func TestNativeTerminalReplySurvivesTailCloseFailure(t *testing.T) {
	for _, chat := range []bool{true, false} {
		t.Run(fmt.Sprintf("chat=%t", chat), func(t *testing.T) {
			const input = `data: {"stop":true,"content":"answer","choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}]}` + "\n\n"
			body := failedStreamClose{&streamFixtureBody{Reader: strings.NewReader(input)}}
			s := &llamaServerRunner{options: api.DefaultOptions(), sem: semaphore.NewWeighted(1),
				client: &http.Client{Transport: streamFixtureTransport{body: body, status: 200}}}
			var finished int
			var err error
			if chat {
				err = s.Chat(t.Context(), ChatRequest{}, func(r ChatResponse) {
					if r.Done && r.Message.Content == "answer" {
						finished++
					}
				})
			} else {
				err = s.Completion(t.Context(), CompletionRequest{Prompt: "test"}, func(r CompletionResponse) {
					if r.Done && r.Content == "answer" {
						finished++
					}
				})
			}
			if err != nil || finished != 1 || body.closes.Load() != 1 {
				t.Fatalf("finished=%d closes=%d err=%v", finished, body.closes.Load(), err)
			}
		})
	}
}

func TestNativeStreamErrorCodeWithoutMessage(t *testing.T) {
	const event = `{"error":{"code":503}}`
	for _, chat := range []bool{true, false} {
		done, err := runStreamFixture(t, t.Context(), chat, 200, strings.NewReader("data: "+event+"\n\n"), nil)
		var status api.StatusError
		if done || !errors.As(err, &status) || status.StatusCode != 503 || status.ErrorMessage != event {
			t.Fatalf("chat=%t done=%t error=%v", chat, done, err)
		}
	}
}

func TestNativeStreamRequiresNonemptyChatFinishReason(t *testing.T) {
	input := `data: {"choices":[{"finish_reason":"", "delta":{"content":"a"}}]}` + "\n\n" +
		`data: {"choices":[{"finish_reason":"stop","delta":{"content":"b"}}]}` + "\n\n"
	var content strings.Builder
	done, err := runStreamFixture(t, t.Context(), true, 200, strings.NewReader(input), func(s string) { content.WriteString(s) })
	if !done || err != nil || content.String() != "ab" {
		t.Fatalf("early chat termination: %q, done=%t err=%v", content.String(), done, err)
	}
}

type stalledStreamBody struct {
	cancel context.CancelFunc
	closed chan struct{}
	once   sync.Once
}

func (b *stalledStreamBody) Read([]byte) (int, error) {
	b.cancel()
	<-b.closed
	return 0, io.ErrUnexpectedEOF
}

func (b *stalledStreamBody) Close() error {
	b.once.Do(func() { close(b.closed) })
	return nil
}

func TestNativeStreamCancellationClosesStalledBody(t *testing.T) {
	for _, tc := range []struct {
		status int
		prefix string
	}{{200, ""}, {503, ""}, {200, "data: {\n"}} {
		for _, chat := range []bool{true, false} {
			t.Run(fmt.Sprintf("%d/chat=%t/multiline=%t", tc.status, chat, tc.prefix != ""), func(t *testing.T) {
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				body := &stalledStreamBody{cancel: cancel, closed: make(chan struct{})}
				var stream io.ReadCloser = body
				if tc.prefix != "" {
					// Stall during a multiline event, after its first data field.
					stream = struct {
						io.Reader
						io.Closer
					}{io.MultiReader(strings.NewReader(tc.prefix), body), body}
				}
				runner := &llamaServerRunner{options: api.DefaultOptions(), sem: semaphore.NewWeighted(1),
					client: &http.Client{Transport: streamFixtureTransport{body: stream, status: tc.status}}}
				result := make(chan error, 1)
				go func() {
					if chat {
						result <- runner.Chat(ctx, ChatRequest{}, func(ChatResponse) { t.Error("cancelled chat emitted a response") })
					} else {
						result <- runner.Completion(ctx, CompletionRequest{Prompt: "test"}, func(CompletionResponse) { t.Error("cancelled completion emitted a response") })
					}
				}()
				select {
				case err := <-result:
					if !errors.Is(err, context.Canceled) || !runner.sem.TryAcquire(1) {
						t.Fatalf("stalled stream retained cancelled slot: %v", err)
					}
					runner.sem.Release(1)
				case <-time.After(time.Second):
					body.Close()
					<-result
					t.Fatal("cancelled request blocked while reading the body")
				}
			})
		}
	}
}

func TestNativeStreamCancellationStopsBeforeNextRead(t *testing.T) {
	for _, chat := range []bool{true, false} {
		t.Run(fmt.Sprintf("chat=%t", chat), func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			next := strings.NewReader("data: [DONE]\n")
			stream := io.MultiReader(strings.NewReader(`data: {"content":"partial","choices":[{"delta":{"content":"partial"}}]}`+"\n"), next)
			done, err := runStreamFixture(t, ctx, chat, 200, stream, func(string) { cancel() })
			if done || !errors.Is(err, context.Canceled) || int(next.Size()) != next.Len() {
				t.Fatalf("read after cancel: done=%t err=%v remaining=%d", done, err, next.Len())
			}
		})
	}
}
