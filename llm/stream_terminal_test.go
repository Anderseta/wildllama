package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/streamio"
	"golang.org/x/sync/semaphore"
)

// The fake runner is a local HTTP server, not a model or a helper process.
// splitDirs is a sentinel: Close would remove it, which must never happen for
// a clean but incomplete HTTP response.
func terminalTestRunner(t testing.TB, stream string, callback func()) (*llamaServerRunner, *atomic.Int32, string) {
	t.Helper()
	body := []byte(stream)
	return terminalTestRunnerHTTP(t, func(w http.ResponseWriter, _ int32) {
		w.Write(body)
		if callback != nil {
			callback()
		}
	})
}

func terminalTestRunnerHTTP(t testing.TB, writeStream func(http.ResponseWriter, int32)) (*llamaServerRunner, *atomic.Int32, string) {
	t.Helper()
	var requests atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			fmt.Fprint(w, `{"status":"ok"}`)
			return
		}
		if r.URL.Path != "/completion" && r.URL.Path != "/v1/chat/completions" {
			t.Errorf("unexpected runner endpoint: %s", r.URL.Path)
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		writeStream(w, requests.Add(1))
	}))
	t.Cleanup(server.Close)
	u, err := url.Parse(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	port, err := strconv.Atoi(u.Port())
	if err != nil {
		t.Fatal(err)
	}
	sentinel := filepath.Join(t.TempDir(), ".ollama-split-keep")
	if err := os.Mkdir(sentinel, 0o700); err != nil {
		t.Fatal(err)
	}
	runner := &llamaServerRunner{
		port: port, cmd: &exec.Cmd{}, sem: semaphore.NewWeighted(1),
		options:   api.Options{Runner: api.Runner{NumCtx: 2048}},
		splitDirs: []string{sentinel},
	}
	return runner, &requests, sentinel
}

func TestTruncatedStreamKeepsRunnerUsable(t *testing.T) {
	for _, tc := range []struct{ kind, partial, terminal string }{
		{"completion", `{"content":"partial"}`, `{"stop":true}`},
		{"chat", `{"choices":[{"delta":{"content":"partial"}}]}`, `{"choices":[{"finish_reason":"stop"}]}`},
	} {
		t.Run(tc.kind, func(t *testing.T) {
			runner, requests, sentinel := terminalTestRunnerHTTP(t, func(w http.ResponseWriter, n int32) {
				if n == 1 {
					w.Header().Set("Content-Length", "1024")
					fmt.Fprintf(w, "data: %s\n\n", tc.partial)
					return
				}
				fmt.Fprintf(w, "data: %s\n\n", tc.terminal)
			})
			generate := func() (string, bool, error) {
				var content strings.Builder
				var done bool
				var err error
				if tc.kind == "completion" {
					err = runner.Completion(t.Context(), CompletionRequest{Prompt: "hi"}, func(r CompletionResponse) {
						content.WriteString(r.Content)
						done = r.Done
					})
				} else {
					err = runner.Chat(t.Context(), ChatRequest{}, func(r ChatResponse) {
						content.WriteString(r.Message.Content)
						done = r.Done
					})
				}
				return content.String(), done, err
			}
			if content, done, err := generate(); content != "partial" || done || err == nil || !strings.Contains(err.Error(), "unexpected EOF") {
				t.Fatalf("truncated response = (%q, %t, %v)", content, done, err)
			}
			if _, err := os.Stat(sentinel); err != nil {
				t.Fatalf("truncated response tore down shared runner resources: %v", err)
			}
			if _, done, err := generate(); !done || err != nil || requests.Load() != 2 {
				t.Fatalf("subsequent request: done=%t err=%v requests=%d", done, err, requests.Load())
			}
		})
	}
}

func TestNativeStreamSSESpacing(t *testing.T) {
	for _, tc := range []struct{ kind, partial, terminal string }{
		{"completion", `{"content":"  test"}`, `{"stop":true}`},
		{"chat", `{"choices":[{"delta":{"content":"  test"}}]}`, `{"choices":[{"finish_reason":"stop"}]}`},
	} {
		t.Run(tc.kind, func(t *testing.T) {
			stream := ":keepalive\r\n\r\ndata:\r\n\r\ndata:" + tc.partial + "\r\n\r\ndata: " + tc.terminal + "\r\n\r\n"
			runner, _, _ := terminalTestRunner(t, stream, nil)
			var content string
			var done bool
			var err error
			if tc.kind == "completion" {
				err = runner.Completion(t.Context(), CompletionRequest{Prompt: "hi"}, func(r CompletionResponse) {
					content += r.Content
					done = r.Done
				})
			} else {
				err = runner.Chat(t.Context(), ChatRequest{}, func(r ChatResponse) {
					content += r.Message.Content
					done = r.Done
				})
			}
			if err != nil || !done || content != "  test" {
				t.Fatalf("content %q, done %t, err %v", content, done, err)
			}
		})
	}
}

func TestNativeStreamEventsAreIndependent(t *testing.T) {
	t.Run("chat", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"choices":[{"delta":{"reasoning_content":"thinking"}},{"delta":{"content":"unused"}}],"timings":{"predicted_n":9}}`,
			`data: {"choices":[{"delta":{"content":"hello"}}]}`,
			`data: {"choices":null}`,
			`data: {}`,
			`data: {"choices":[{"finish_reason":"stop"}]}`,
		}, "\n")
		runner, _, _ := terminalTestRunner(t, stream, nil)
		var responses []ChatResponse
		if err := runner.Chat(t.Context(), ChatRequest{}, func(r ChatResponse) { responses = append(responses, r) }); err != nil {
			t.Fatal(err)
		}
		if len(responses) != 3 || responses[0].Message.Thinking != "thinking" ||
			responses[1].Message.Content != "hello" || responses[1].Message.Thinking != "" ||
			!responses[2].Done || responses[2].Message.Content != "" || responses[2].EvalCount != 0 {
			t.Fatalf("unexpected chat frames: %+v", responses)
		}
	})
	t.Run("completion", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"content":"hello","completion_probabilities":[{"token":"hello","logprob":-0.2}],"timings":{"predicted_n":9}}`,
			`data: {}`,
			`data: {"stop":true}`,
		}, "\n")
		runner, _, _ := terminalTestRunner(t, stream, nil)
		var responses []CompletionResponse
		if err := runner.Completion(t.Context(), CompletionRequest{Prompt: "hi"}, func(r CompletionResponse) { responses = append(responses, r) }); err != nil {
			t.Fatal(err)
		}
		if len(responses) != 2 || responses[0].Content != "hello" || len(responses[0].Logprobs) != 1 ||
			!responses[1].Done || responses[1].Content != "" || len(responses[1].Logprobs) != 0 || responses[1].EvalCount != 0 {
			t.Fatalf("unexpected completion frames: %+v", responses)
		}
	})
}

func TestStreamEventDecoderParity(t *testing.T) {
	var decoder streamio.EventDecoder
	var got, want []llamaServerCompletionResponse
	for i, frame := range []string{
		` {"content":"café \ud83d\ude80\n\t\"","stop":false}`,
		`{"content":"first","CONTENT":"second","timings":{"gpu_first":{"x":4}}}`,
		`{"content":"` + strings.Repeat("z", llamaServerStreamInitialBufferSize) + `"}`,
		"null", "{} \t", "{}",
		// A valid first value must not hide a second value or malformed tail.
		`{"stop":true} {"content":"trailing"}`, `{"stop":true}oops}`,
		`{"timings":{"predicted_n":"wrong type"}}`, `{"content":}`,
		`{"content":"last","stop":true}`,
	} {
		event := []byte(frame)
		var actual, expected llamaServerCompletionResponse
		wantErr := json.Unmarshal(event, &expected)
		gotErr := decoder.Decode(event, &actual)
		if fmt.Sprint(gotErr) != fmt.Sprint(wantErr) {
			t.Fatalf("event %d: error %v, want %v", i, gotErr, wantErr)
		}
		if gotErr == nil {
			got = append(got, actual)
			want = append(want, expected)
		}
	}
	// Callbacks may retain all previous strings and raw JSON through later reads.
	if !reflect.DeepEqual(got, want) {
		t.Fatal("decoded frames changed after reusing the decoder")
	}
}

func BenchmarkNativeTokenStream(b *testing.B) {
	for _, chat := range []bool{false, true} {
		name := "completion"
		frame := `{"index":0,"content":"%s","tokens":[56],"stop":false,"id_slot":0,"tokens_predicted":128,"tokens_evaluated":12}`
		final := `{"stop":true}`
		if chat {
			name = "chat"
			frame = `{"choices":[{"finish_reason":null,"index":0,"delta":{"content":"%s"}}],"created":1795000000,"id":"chatcmpl-fixture","model":"fixture","system_fingerprint":"b1234","object":"chat.completion.chunk"}`
			final = `{"choices":[{"finish_reason":"stop"}]}`
		}
		b.Run(name, func(b *testing.B) {
			first, second := fmt.Sprintf(frame, "example"), fmt.Sprintf(frame, " token")
			stream := strings.Repeat("data: "+first+"\n\ndata: "+second+"\n\n", 512) + "data: " + final + "\n\n"
			runner, _, _ := terminalTestRunner(b, stream, nil)
			b.ReportAllocs()
			for b.Loop() {
				var err error
				if chat {
					err = runner.Chat(b.Context(), ChatRequest{}, func(ChatResponse) {})
				} else {
					err = runner.Completion(b.Context(), CompletionRequest{Prompt: "hi"}, func(CompletionResponse) {})
				}
				if err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestLlamaServerChatRequiresTerminalMarker(t *testing.T) {
	for _, tc := range []struct{ name, stream, content string }{
		{"empty", "", ""},
		{"partial", "data: {\"choices\":[{\"delta\":{\"content\":\"partial text\"},\"finish_reason\":null}]}\n\n", "partial text"},
		{"done_without_finish_reason", "data: {\"choices\":[{\"delta\":{\"content\":\"partial text\"},\"finish_reason\":null}]}\n\ndata: [DONE]\n\n", "partial text"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			runner, requests, sentinel := terminalTestRunner(t, tc.stream, nil)
			var content strings.Builder
			opts := api.DefaultOptions()
			err := runner.Chat(t.Context(), ChatRequest{Options: &opts}, func(response ChatResponse) {
				if response.Done {
					t.Error("incomplete response declared done")
				}
				content.WriteString(response.Message.Content)
			})
			if err == nil || !strings.Contains(err.Error(), "chat stream ended without a completion marker") {
				t.Fatalf("Chat error = %v", err)
			}
			if content.String() != tc.content {
				t.Fatalf("partial output = %q, want %q", content.String(), tc.content)
			}
			if requests.Load() != 1 {
				t.Fatalf("request count = %d, want one without retry", requests.Load())
			}
			if _, err := os.Stat(sentinel); err != nil {
				t.Fatalf("runner resources removed: %v", err)
			}
			if !runner.sem.TryAcquire(1) {
				t.Fatal("request semaphore was not released")
			}
			runner.sem.Release(1)
		})
	}
}

func TestLlamaServerCompletionRequiresTerminalMarker(t *testing.T) {
	for _, tc := range []struct{ name, stream, content string }{
		{"empty", "", ""},
		{"partial", "data: {\"content\":\"partial text\",\"stop\":false}\n\n", "partial text"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			runner, requests, sentinel := terminalTestRunner(t, tc.stream, nil)
			var content strings.Builder
			opts := api.DefaultOptions()
			err := runner.Completion(t.Context(), CompletionRequest{Prompt: "input", Options: &opts}, func(response CompletionResponse) {
				if response.Done {
					t.Error("incomplete response declared done")
				}
				content.WriteString(response.Content)
			})
			if err == nil || !strings.Contains(err.Error(), "completion stream ended without a completion marker") {
				t.Fatalf("Completion error = %v", err)
			}
			if content.String() != tc.content {
				t.Fatalf("partial output = %q, want %q", content.String(), tc.content)
			}
			if requests.Load() != 1 {
				t.Fatalf("request count = %d, want one without retry", requests.Load())
			}
			if _, err := os.Stat(sentinel); err != nil {
				t.Fatalf("runner resources removed: %v", err)
			}
			if !runner.sem.TryAcquire(1) {
				t.Fatal("request semaphore was not released")
			}
			runner.sem.Release(1)
		})
	}
}

func TestLlamaServerCompletionProbabilityFrames(t *testing.T) {
	stream := `data: {"content":"","completion_probabilities":[{"token":"","bytes":[240,159],"prob":0.25,"top_probs":[{"token":"","bytes":[240],"prob":0}]}]}

data: {"stop":true,"content":"end","completion_probabilities":[{"token":"end","logprob":0,"prob":0.125}]}

`
	runner, _, _ := terminalTestRunner(t, stream, nil)
	opts := api.DefaultOptions()
	var frames []CompletionResponse
	err := runner.Completion(t.Context(), CompletionRequest{Prompt: "test", Options: &opts, Logprobs: true, TopLogprobs: 1}, func(r CompletionResponse) { frames = append(frames, r) })
	if err != nil {
		t.Fatal(err)
	}
	if len(frames) != 2 || !frames[1].Done || frames[1].Content != "end" || len(frames[0].Logprobs) != 1 || len(frames[1].Logprobs) != 1 {
		t.Fatalf("unexpected frames: %+v", frames)
	}
	p := frames[0].Logprobs[0]
	if p.Logprob != math.Log(0.25) || len(p.TopLogprobs) != 1 || p.TopLogprobs[0].Logprob != -math.MaxFloat32 || frames[1].Logprobs[0].Logprob != 0 {
		t.Fatalf("unexpected scores: %+v, %+v", p, frames[1].Logprobs)
	}
	if !slices.Equal(p.Bytes, []int{240, 159}) || !slices.Equal(p.TopLogprobs[0].Bytes, []int{240}) {
		t.Fatalf("lost token bytes: %+v", p)
	}
}

func TestLlamaServerMissingTerminalPreservesCancellation(t *testing.T) {
	for _, chat := range []bool{false, true} {
		t.Run(strconv.FormatBool(chat), func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			runner, _, sentinel := terminalTestRunner(t, "", cancel)
			opts := api.DefaultOptions()
			var err error
			if chat {
				err = runner.Chat(ctx, ChatRequest{Options: &opts}, func(ChatResponse) {})
			} else {
				err = runner.Completion(ctx, CompletionRequest{Prompt: "input", Options: &opts}, func(CompletionResponse) {})
			}
			if !errors.Is(err, context.Canceled) {
				t.Fatalf("error = %v, want context.Canceled", err)
			}
			if _, err := os.Stat(sentinel); err != nil {
				t.Fatalf("runner resources removed: %v", err)
			}
		})
	}
}

func TestLlamaServerChatToolCallLimit(t *testing.T) {
	for _, tc := range []struct {
		name, reason, secondArguments string
		wantCalls                     int
		truncated, wantError          bool
	}{
		{"valid_stop", "stop", `{"path":"complete"}`, 2, false, false},
		{"valid_length", "length", `{"path":"complete"}`, 2, false, false},
		{"valid_max_tokens", "max_tokens", `{"path":"complete"}`, 2, false, false},
		{"valid_empty_object_length", "length", `{}`, 2, false, false},
		{"missing_arguments_length_discards_entire_batch", "length", ``, 0, true, false},
		{"missing_arguments_native_limit", "limit", ``, 0, true, false},
		{"missing_arguments_padded_length", " LENGTH ", ``, 0, true, false},
		{"missing_arguments_upper_max_tokens", "MAX_TOKENS", ``, 0, true, false},
		{"blank_arguments_max_tokens_discards_entire_batch", "max_tokens", " \n\t", 0, true, false},
		{"null_arguments_length_discards_entire_batch", "length", `null`, 0, true, false},
		{"incomplete_length_discards_entire_batch", "length", `{"path":"do-not-expose`, 0, true, false},
		{"incomplete_limit_discards_entire_batch", "limit", `{"path":"do-not-expose`, 0, true, false},
		{"incomplete_max_tokens_discards_entire_batch", "max_tokens", `{"path":"do-not-expose`, 0, true, false},
		{"invalid_stop_is_error", "stop", `{"path":"do-not-expose`, 0, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// A complete call arrives before an incomplete sibling. None of the
			// batch may reach the caller until all arguments are validated.
			var stream strings.Builder
			for i, arguments := range []string{`{"path":"first"}`, tc.secondArguments} {
				delta, err := json.Marshal(map[string]any{"choices": []any{map[string]any{
					"delta": map[string]any{"tool_calls": []any{map[string]any{
						"index": i, "id": fmt.Sprintf("call_%d", i), "type": "function",
						"function": map[string]any{"name": "write_file", "arguments": arguments},
					}}},
					"finish_reason": nil,
				}}})
				if err != nil {
					t.Fatal(err)
				}
				fmt.Fprintf(&stream, "data: %s\n\n", delta)
			}
			fmt.Fprintf(&stream, "data: {\"choices\":[{\"delta\":{\"content\":\"answer\",\"reasoning_content\":\"thought\"},\"finish_reason\":%q}],\"timings\":{\"cache_n\":3,\"prompt_n\":5,\"prompt_ms\":12,\"predicted_n\":7,\"predicted_ms\":23}}\n\ndata: [DONE]\n\n", tc.reason)
			runner, requests, sentinel := terminalTestRunner(t, stream.String(), nil)
			opts := api.DefaultOptions()
			var responses []ChatResponse
			err := runner.Chat(t.Context(), ChatRequest{Options: &opts}, func(response ChatResponse) {
				if !response.Done && len(response.Message.ToolCalls) != 0 {
					t.Error("tool call leaked before final batch validation")
				}
				if response.GenerationProgress != nil {
					if response.GenerationProgress.Phase != "tool_call" || response.Done || response.Message.Content != "" || response.Message.Thinking != "" {
						t.Errorf("invalid buffered-tool progress: %+v", response)
					}
					return
				}
				responses = append(responses, response)
			})
			if tc.wantError {
				if err == nil || !strings.Contains(err.Error(), "invalid tool call arguments") {
					t.Fatalf("Chat error = %v, want invalid arguments", err)
				}
				if len(responses) != 0 {
					t.Fatalf("invalid stop batch emitted responses: %+v", responses)
				}
			} else {
				if err != nil {
					t.Fatal(err)
				}
				if len(responses) != 1 || !responses[0].Done {
					t.Fatalf("terminal responses = %+v, want one", responses)
				}
				response := responses[0]
				wantReason := DoneReasonLength
				if tc.reason == "stop" {
					wantReason = DoneReasonStop
				}
				if response.DoneReason != wantReason || response.ToolCallsTruncated != tc.truncated || len(response.Message.ToolCalls) != tc.wantCalls {
					t.Fatalf("terminal batch = %+v; want reason=%v truncated=%v calls=%d", response, wantReason, tc.truncated, tc.wantCalls)
				}
				if response.Message.Content != "answer" || response.Message.Thinking != "thought" || response.PromptEvalCount != 8 || response.PromptEvalCachedCount == nil || *response.PromptEvalCachedCount != 3 || response.EvalCount != 7 || response.PromptEvalDuration != 12*time.Millisecond || response.EvalDuration != 23*time.Millisecond {
					t.Fatalf("content or metrics lost: %+v", response)
				}
				wire, err := json.Marshal(response)
				if err != nil {
					t.Fatal(err)
				}
				if tc.truncated && strings.Contains(string(wire), "do-not-expose") {
					t.Fatalf("partial arguments exposed: %s", wire)
				}
				if !tc.truncated && strings.Contains(string(wire), "tool_calls_truncated") {
					t.Fatalf("false truncation flag was not omitted: %s", wire)
				}
			}
			if requests.Load() != 1 {
				t.Fatalf("request count = %d, want one", requests.Load())
			}
			if _, err := os.Stat(sentinel); err != nil {
				t.Fatalf("runner resources removed: %v", err)
			}
		})
	}
}

func TestLlamaServerCompletionTerminalMarker(t *testing.T) {
	for _, stopType := range []string{"eos", "word", "none", "", "limit"} {
		t.Run(stopType, func(t *testing.T) {
			stream := fmt.Sprintf("data: {\"content\":\"answer\",\"stop\":true,\"stop_type\":%q}\n\n", stopType)
			runner, _, _ := terminalTestRunner(t, stream, nil)
			opts := api.DefaultOptions()
			var responses []CompletionResponse
			err := runner.Completion(t.Context(), CompletionRequest{Prompt: "input", Options: &opts}, func(response CompletionResponse) {
				responses = append(responses, response)
			})
			if err != nil {
				t.Fatal(err)
			}
			wantReason := DoneReasonStop
			if stopType == "limit" {
				wantReason = DoneReasonLength
			}
			if len(responses) != 1 || !responses[0].Done || responses[0].DoneReason != wantReason || responses[0].Content != "answer" {
				t.Fatalf("terminal responses = %+v, want done/%v", responses, wantReason)
			}
		})
	}
}

func TestLlamaServerCompletionRepeatGuard(t *testing.T) {
	for _, tc := range []struct {
		name            string
		pieces          []string
		count           int
		terminalContent string
		wantError       bool
	}{
		{"empty_events", []string{""}, 150, "answer", false},
		{"distinct_whitespace", []string{" ", "\n", "\t"}, 150, "answer", false},
		{"terminal_does_not_count", []string{"token"}, 101, "token", false},
		{"actual_repetition_is_limited", []string{"token"}, 102, "", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var stream strings.Builder
			for i := 0; i < tc.count; i++ {
				fmt.Fprintf(&stream, "data: {\"content\":%q,\"stop\":false}\n\n", tc.pieces[i%len(tc.pieces)])
			}
			fmt.Fprintf(&stream, "data: {\"content\":%q,\"stop\":true,\"stop_type\":\"eos\"}\n\n", tc.terminalContent)
			runner, requests, sentinel := terminalTestRunner(t, stream.String(), nil)
			opts := api.DefaultOptions()
			var done bool
			err := runner.Completion(t.Context(), CompletionRequest{Prompt: "input", Options: &opts}, func(response CompletionResponse) {
				if response.Done {
					done = true
					if response.DoneReason != DoneReasonStop || response.Content != tc.terminalContent {
						t.Fatalf("terminal response = %+v", response)
					}
				}
			})
			if tc.wantError {
				if err == nil || !strings.Contains(err.Error(), "token repeat limit reached") || done {
					t.Fatalf("repeat error=%v done=%v", err, done)
				}
			} else if err != nil || !done {
				t.Fatalf("valid completion error=%v done=%v", err, done)
			}
			if requests.Load() != 1 {
				t.Fatalf("request count = %d, want one", requests.Load())
			}
			if _, err := os.Stat(sentinel); err != nil {
				t.Fatalf("runner resources removed: %v", err)
			}
		})
	}
}
