package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

func TestBuiltinToolBatchAtTokenLimit(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	t.Setenv("OLLAMA_GO_TEMPLATE", "1")
	gin.SetMode(gin.TestMode)
	const tmpl = "{{range .Messages}}{{.Content}}{{end}}{{if .Tools}}tools{{end}}"
	const xml = "<tool_call><function=lookup><parameter=q>one</parameter></function></tool_call>"
	const partial = "<tool_call><function=lookup><parameter=q>tw"
	const arg = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"one\"}}</tool_call>"
	for _, tc := range []struct {
		parser, full, partial string
	}{
		{"qwen3-coder", xml, partial},
		{"qwen3.5", xml, partial},
		{"qwen3-vl-instruct", arg, "<tool_call>{\"name\":\"look"},
		{"nemotron-3-nano", xml, partial},
		{"lfm2", "<|tool_call_start|>[lookup(q=1)]<|tool_call_end|>", "<|tool_call_start|>[lookup(q=1)"},
		{"olmo3", "<function_calls>lookup(q=1)</function_calls>", "<function_calls>lookup(q="},
		{"functiongemma", "<start_function_call>call:lookup{q:1}<end_function_call>", "<start_function_call>call:lookup{q:"},
		{"qwen3", arg, "<tool_call>{\"name\":\"look"},
		{"gemma4-no-thinking", "<|tool_call>call:lookup{q:1}<tool_call|>", "<|tool_call>call:lookup{q:"},
	} {
		t.Run(tc.parser, func(t *testing.T) {
			var first, last string
			s := newServerWithMockRunner(t, &mockRunner{CompletionFn: func(_ context.Context, _ llm.CompletionRequest, emit func(llm.CompletionResponse)) error {
				emit(llm.CompletionResponse{Content: first})
				emit(llm.CompletionResponse{Content: last, Done: true, DoneReason: llm.DoneReasonLength, EvalCount: 12})
				return nil
			}})
			const name = "limited-parser"
			createMinimalGGUFModel(t, s, "limited-base", nil, tmpl, nil)
			w := createRequest(t, s.CreateHandler, api.CreateRequest{Model: name, From: "limited-base", Parser: tc.parser, Stream: new(bool)})
			if w.Code != http.StatusOK {
				t.Fatal(w.Body.String())
			}
			tools := []api.Tool{{Type: "function", Function: api.ToolFunction{Name: "lookup", Parameters: api.ToolFunctionParameters{Type: "object"}}}}
			for _, mode := range []struct{ chat, stream bool }{{true, true}, {true, false}, {false, true}, {false, false}} {
				for _, batch := range []struct{ cut, combined bool }{{true, true}, {true, false}, {false, true}, {false, false}} {
					label := fmt.Sprintf("stream=%t/chat=%t/cut=%t/combined=%t", mode.stream, mode.chat, batch.cut, batch.combined)
					t.Run(label, func(t *testing.T) {
						first, last = "intro"+tc.full, tc.full
						if batch.cut {
							last = tc.partial
						}
						if batch.combined {
							first, last = "intro", tc.full+last
						}
						think := &api.ThinkValue{Value: false}
						var response *httptest.ResponseRecorder
						if mode.chat {
							response = createRequest(t, s.ChatHandler, api.ChatRequest{
								Model: name, Messages: []api.Message{{Role: "user", Content: "test"}},
								Tools: tools, Stream: &mode.stream, Think: think,
							})
						} else {
							response = createRequest(t, s.GenerateHandler, api.GenerateRequest{
								Model: name, Prompt: "test", Stream: &mode.stream, Think: think,
							})
						}
						verifyBuiltinBatch(t, response, batch.cut)
					})
				}
			}
		})
	}
}

func verifyBuiltinBatch(t *testing.T, w *httptest.ResponseRecorder, cut bool) {
	t.Helper()
	want := 2
	if cut {
		want = 0
	}
	if w.Code != http.StatusOK {
		t.Fatalf("%d: %s", w.Code, w.Body)
	}
	dec := json.NewDecoder(w.Body)
	var text string
	var calls, ends int
	for dec.More() {
		var r struct {
			api.GenerateResponse
			Message api.Message
		}
		if err := dec.Decode(&r); err != nil {
			t.Fatal(err)
		}
		text += r.Response + r.Message.Content
		calls += len(r.ToolCalls) + len(r.Message.ToolCalls)
		if r.Done {
			ends++
			if r.ToolCallsTruncated != cut || r.DoneReason != "length" || r.EvalCount != 12 {
				t.Errorf("bad terminal: cut=%v reason=%v eval=%d", r.ToolCallsTruncated, r.DoneReason, r.EvalCount)
			}
		} else if calls != 0 {
			t.Fatal("early calls")
		}
	}
	if text != "intro" || calls != want || ends != 1 {
		t.Errorf("got text %q calls %d terminals %d, wanted %d calls", text, calls, ends, want)
	}
}
