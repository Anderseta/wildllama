package llm

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"golang.org/x/sync/semaphore"
)

// Cancel on closing the terminal response, after a valid frame has been
// parsed but before the runner publishes Done. No timing assumptions.
type cancelTerminalBody struct {
	io.Reader
	cancel context.CancelFunc
}

func (b cancelTerminalBody) Close() error {
	b.cancel()
	return nil
}

type cancelTerminalTransport struct {
	cancel   context.CancelFunc
	onHealth bool
}

func (tr cancelTerminalTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Body != nil {
		req.Body.Close()
	}
	var body io.ReadCloser = io.NopCloser(strings.NewReader(`{"status":"ok"}`))
	if tr.onHealth {
		body = cancelTerminalBody{body, tr.cancel}
	} else if req.URL.Path != "/health" {
		body = cancelTerminalBody{strings.NewReader("data: " + `{"stop":true,"choices":[{"finish_reason":"stop"}]}` + "\n\n"), tr.cancel}
	}
	return &http.Response{StatusCode: http.StatusOK, Body: body}, nil
}

func TestLlamaServerWaitUntilRunningChecksCancellationOnReady(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	runner := &llamaServerRunner{
		client: &http.Client{Transport: cancelTerminalTransport{cancel: cancel, onHealth: true}},
	}
	if err := runner.WaitUntilRunning(ctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled health request published readiness: %v", err)
	}
}

func TestLlamaServerStreamPreservesCancellation(t *testing.T) {
	for _, chat := range []bool{false, true} {
		for _, stage := range []string{"progress", "terminal"} {
			t.Run(fmt.Sprintf("chat=%t/%s", chat, stage), func(t *testing.T) {
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				runner := &llamaServerRunner{options: api.DefaultOptions(), sem: semaphore.NewWeighted(1)}
				if stage == "terminal" {
					runner.client = &http.Client{Transport: cancelTerminalTransport{cancel: cancel}}
				} else {
					// One frame can contain both progress and generated text.
					runner, _, _ = terminalTestRunner(t, "data: "+`{"prompt_progress":{"total":2,"processed":2},"content":"x","choices":[{"delta":{"content":"x"}}]}`+"\n\n", nil)
				}
				observe := func(progress *api.PromptProgress) {
					if progress == nil || stage != "progress" {
						t.Error("received output after cancellation")
					}
					cancel()
				}
				var err error
				if chat {
					err = runner.Chat(ctx, ChatRequest{}, func(r ChatResponse) { observe(r.PromptProgress) })
				} else {
					err = runner.Completion(ctx, CompletionRequest{Prompt: "hi"}, func(r CompletionResponse) { observe(r.PromptProgress) })
				}
				if !errors.Is(err, context.Canceled) {
					t.Fatalf("lost cancellation: %v", err)
				}
				if !runner.sem.TryAcquire(1) {
					t.Fatal("stream retained a cancelled slot")
				}
				runner.sem.Release(1)
			})
		}
	}
}

func TestTerminalFrameDoesNotWaitForServerEOF(t *testing.T) {
	for _, chat := range []bool{false, true} {
		t.Run(strconv.FormatBool(chat), func(t *testing.T) {
			releaseServer := make(chan struct{})
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/health" {
					fmt.Fprint(w, `{"status":"ok"}`)
					return
				}
				w.Header().Set("Content-Type", "text/event-stream")
				if chat {
					fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"finished\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
				} else {
					fmt.Fprint(w, "data: {\"content\":\"finished\",\"stop\":true,\"stop_type\":\"eos\"}\n\n")
				}
				w.(http.Flusher).Flush()
				select {
				case <-r.Context().Done():
				case <-releaseServer:
				}
			}))
			defer server.Close()
			defer close(releaseServer)
			u, _ := url.Parse(server.URL)
			port, _ := strconv.Atoi(u.Port())
			runner := &llamaServerRunner{port: port, sem: semaphore.NewWeighted(1), options: api.Options{Runner: api.Runner{NumCtx: 2048}}}
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			finished := make(chan error, 1)
			done := false
			go func() {
				opts := api.DefaultOptions()
				if chat {
					finished <- runner.Chat(ctx, ChatRequest{Options: &opts}, func(response ChatResponse) { done = response.Done })
				} else {
					finished <- runner.Completion(ctx, CompletionRequest{Prompt: "input", Options: &opts}, func(response CompletionResponse) { done = response.Done })
				}
			}()
			select {
			case err := <-finished:
				if err != nil || !done {
					t.Fatalf("terminal result: done=%t error=%v", done, err)
				}
			case <-time.After(time.Second):
				cancel()
				<-finished
				t.Fatal("completed response waited for EOF")
			}
			if !runner.sem.TryAcquire(1) {
				t.Fatal("terminal response did not release runner slot")
			}
			runner.sem.Release(1)
		})
	}
}
