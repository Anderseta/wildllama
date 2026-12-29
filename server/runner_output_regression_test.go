package server

import (
	"context"
	"encoding/json"
	"net/http"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

func TestGGUFPlacementSwitch(t *testing.T) {
	for _, tc := range []struct {
		old, next int
		reload    bool
	}{
		{0, -1, true}, {-1, 0, true}, {4, -1, true}, {-1, 4, true}, {-1, -2, false}, {0, 0, false}, {4, 4, false},
	} {
		m := &Model{ModelPath: "test.gguf"}
		opts := api.DefaultOptions()
		opts.NumGPU = tc.old
		runner := withModel(&runnerRef{llama: &mockLlm{}, Options: &opts, contextShift: true}, m)
		request := &LlmRequest{model: m, opts: opts}
		request.opts.NumGPU = tc.next
		if got := runner.needsReload(t.Context(), request); got != tc.reload {
			t.Errorf("num_gpu %d -> %d: reload=%t, want %t", tc.old, tc.next, got, tc.reload)
		}
	}
}

func TestGenerateKeepsEarlyToolCalls(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_GO_TEMPLATE", "1")
	mock := &mockRunner{CompletionFn: func(_ context.Context, _ llm.CompletionRequest, emit func(llm.CompletionResponse)) error {
		emit(llm.CompletionResponse{Content: `<tool_call>{"name":"first","arguments":{"n":1}}</tool_call>`})
		emit(llm.CompletionResponse{Content: `<tool_call>{"name":"second","arguments":{"n":2}}</tool_call>`})
		emit(llm.CompletionResponse{Done: true, DoneReason: llm.DoneReasonStop})
		return nil
	}}
	s := newServerWithMockRunner(t, mock)
	createMinimalGGUFModel(t, s, "tools-base", nil, "{{ .Prompt }}", nil)
	w := createRequest(t, s.CreateHandler, api.CreateRequest{Model: "tools-gen", From: "tools-base", Parser: "qwen3", Stream: new(bool)})
	if w.Code != http.StatusOK {
		t.Fatal(w.Body.String())
	}
	for _, stream := range []bool{false, true} {
		w := createRequest(t, s.GenerateHandler, api.GenerateRequest{Model: "tools-gen", Prompt: "hello", Stream: &stream})
		var calls []api.ToolCall
		decoder := json.NewDecoder(w.Body)
		var done bool
		for decoder.More() {
			var resp api.GenerateResponse
			if err := decoder.Decode(&resp); err != nil {
				t.Fatal(err)
			}
			calls = append(calls, resp.ToolCalls...)
			done = resp.Done
		}
		if w.Code != http.StatusOK || !done || len(calls) != 2 || calls[0].Function.Name != "first" || calls[1].Function.Name != "second" {
			t.Errorf("stream=%v status=%d done=%v calls=%+v", stream, w.Code, done, calls)
		} else if calls[0].ID == "" || calls[1].ID == "" || calls[0].ID == calls[1].ID {
			t.Errorf("stream=%v missing distinct tool call IDs: %+v", stream, calls)
		}
	}
}

func TestThinkingStreamKeepsPartialMarkersAtEOF(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_GO_TEMPLATE", "1")
	mock := &mockRunner{CompletionFn: func(_ context.Context, _ llm.CompletionRequest, emit func(llm.CompletionResponse)) error {
		emit(llm.CompletionResponse{Content: "<th"})
		emit(llm.CompletionResponse{Content: "i", Done: true, DoneReason: llm.DoneReasonLength})
		return nil
	}}
	s := newServerWithMockRunner(t, mock)
	createMinimalGGUFModel(t, s, "thinking-test", nil, `{{ range .Messages }}{{ if .Thinking }}<think>{{ .Thinking }}</think>{{ end }}{{ .Content }}{{ end }}`, nil)
	think := &api.ThinkValue{Value: true}
	a := createRequest(t, s.GenerateHandler, api.GenerateRequest{Model: "thinking-test", Prompt: "hey", Think: think, Stream: new(bool)})
	var gen api.GenerateResponse
	if err := json.Unmarshal(a.Body.Bytes(), &gen); err != nil || !gen.Done || gen.Response != "<thi" || gen.Thinking != "" {
		t.Errorf("generate: %s", a.Body.String())
	}
	b := createRequest(t, s.ChatHandler, api.ChatRequest{Model: "thinking-test", Messages: []api.Message{{Role: "user", Content: "hey"}}, Think: think, Stream: new(bool)})
	var chat api.ChatResponse
	if err := json.Unmarshal(b.Body.Bytes(), &chat); err != nil || !chat.Done || chat.Message.Content != "<thi" || chat.Message.Thinking != "" {
		t.Errorf("chat: %s", b.Body.String())
	}
	m := &Model{}
	m.Config.ModelFamily = "qwen3"
	historical := filterThinkTags([]api.Message{{Role: "assistant", Content: "<thi"}, {Role: "user", Content: "continue"}}, m)
	if historical[0].Content != "<thi" {
		t.Errorf("history lost text: %q", historical[0].Content)
	}
}
