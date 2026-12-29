package server

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/llm"
)

func TestNativeChatPublishesOnlyTheConfirmedToolBatch(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, cut := range []bool{false, true} {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
			t.Setenv("OLLAMA_GO_TEMPLATE", "")
			gin.SetMode(gin.TestMode)
			call := func(id string) api.ToolCall {
				return api.ToolCall{ID: id, Function: api.ToolCallFunction{Name: "read", Arguments: api.NewToolCallFunctionArguments()}}
			}
			fixture := &mockRunner{ChatFn: func(_ context.Context, _ llm.ChatRequest, emit func(llm.ChatResponse)) error {
				emit(llm.ChatResponse{Message: api.Message{Thinking: "plan", ToolCalls: []api.ToolCall{call("a")}}})
				emit(llm.ChatResponse{Message: api.Message{ToolCalls: []api.ToolCall{call("b")}}})
				final := llm.ChatResponse{Message: api.Message{Content: "answer", ToolCalls: []api.ToolCall{call("c")}},
					Done: true, DoneReason: llm.DoneReasonLength, ToolCallsTruncated: cut, EvalCount: 7}
				emit(final)
				emit(final)
				return nil
			}}
			s := newServerWithMockRunner(t, fixture)
			createMinimalGGUFModel(t, s, "native-batch", gguftest.KV{"tokenizer.chat_template": "{{ tools }}{{ messages[0]['content'] }}"}, "", nil)
			w := createRequest(t, s.ChatHandler, api.ChatRequest{Model: "native-batch", Stream: &stream,
				Messages: []api.Message{{Role: "user", Content: "test"}},
				Tools:    []api.Tool{{Type: "function", Function: api.ToolFunction{Name: "read", Parameters: api.ToolFunctionParameters{Type: "object"}}}},
			})
			if w.Code != http.StatusOK {
				t.Fatalf("status=%d %s", w.Code, w.Body.String())
			}
			decoder := json.NewDecoder(w.Body)
			var text, thinking, ids string
			var ends int
			for {
				var frame api.ChatResponse
				if err := decoder.Decode(&frame); err == io.EOF {
					break
				} else if err != nil {
					t.Fatal(err)
				}
				text += frame.Message.Content
				thinking += frame.Message.Thinking
				if frame.Done {
					ends++
					if frame.ToolCallsTruncated != cut || frame.EvalCount != 7 {
						t.Fatalf("lost metadata: %+v", frame)
					}
				} else if len(frame.Message.ToolCalls) > 0 {
					t.Errorf("published %d calls before the batch was confirmed", len(frame.Message.ToolCalls))
				}
				for _, tc := range frame.Message.ToolCalls {
					ids += tc.ID
				}
			}
			want := "abc"
			if cut {
				want = ""
			}
			if ids != want || ends != 1 || text != "answer" || thinking != "plan" {
				t.Errorf("stream=%t cut=%t tools=%q ends=%d text=%q thinking=%q", stream, cut, ids, ends, text, thinking)
			}
		}
	}
}

func TestChatDeliveryPreservesSuppliedIDsAndCompletesAnonymousCalls(t *testing.T) {
	for _, pending := range []bool{false, true} {
		var delivery chatDelivery
		ch := make(chan any, 3)
		calls := []api.ToolCall{{ID: "  "}, {ID: "native-call"}, {}}
		if pending {
			delivery.emit(t.Context(), ch, &api.ChatResponse{Message: api.Message{ToolCalls: calls[:1]}})
		}
		last := calls
		if pending {
			last = calls[1:]
		}
		delivery.emit(t.Context(), ch, &api.ChatResponse{Message: api.Message{ToolCalls: last}, Done: true, DoneReason: "stop"})
		delivery.finish(t.Context(), ch, true)
		close(ch)
		var got []api.ToolCall
		for raw := range ch {
			frame := raw.(api.ChatResponse)
			if frame.Done {
				got = frame.Message.ToolCalls
			}
		}
		if len(got) != 3 || !strings.HasPrefix(got[0].ID, "call_") || got[1].ID != "native-call" ||
			!strings.HasPrefix(got[2].ID, "call_") || got[0].ID == got[2].ID {
			t.Errorf("pending=%t invalid call IDs: %+v", pending, got)
		}
		if calls[0].ID != "  " || calls[2].ID != "" {
			t.Error("changed the runner's own tool calls")
		}
	}
}

func TestNativeChatDoesNotReuseToolCallIDs(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	t.Setenv("OLLAMA_GO_TEMPLATE", "")
	gin.SetMode(gin.TestMode)
	call := func(id string) api.ToolCall {
		return api.ToolCall{ID: id, Function: api.ToolCallFunction{Name: "read", Arguments: api.NewToolCallFunctionArguments()}}
	}
	calls := []api.ToolCall{call("existing"), call("fresh"), call("fresh"), call("from-result"), call("other")}
	fixture := &mockRunner{ChatFn: func(_ context.Context, _ llm.ChatRequest, emit func(llm.ChatResponse)) error {
		emit(llm.ChatResponse{Message: api.Message{ToolCalls: calls[:2]}})
		emit(llm.ChatResponse{Message: api.Message{ToolCalls: calls[2:]}, Done: true, DoneReason: llm.DoneReasonStop})
		return nil
	}}
	s := newServerWithMockRunner(t, fixture)
	createMinimalGGUFModel(t, s, "native-tool-ids", gguftest.KV{"tokenizer.chat_template": "{{ tools }}{{ messages[0]['content'] }}"}, "", nil)
	stream := false
	w := createRequest(t, s.ChatHandler, api.ChatRequest{Model: "native-tool-ids", Stream: &stream,
		Messages: []api.Message{{Role: "user", Content: "first"}, {Role: "assistant", ToolCalls: []api.ToolCall{call("existing")}}, {Role: "tool", ToolCallID: "existing", Content: "done"}, {Role: "tool", ToolCallID: "from-result", Content: "earlier result"}, {Role: "user", Content: "next"}},
		Tools:    []api.Tool{{Type: "function", Function: api.ToolFunction{Name: "read", Parameters: api.ToolFunctionParameters{Type: "object"}}}},
	})
	var got api.ChatResponse
	if w.Code != http.StatusOK || json.Unmarshal(w.Body.Bytes(), &got) != nil || !got.Done || len(got.Message.ToolCalls) != len(calls) {
		t.Fatalf("status=%d response=%s", w.Code, w.Body.String())
	}
	used := map[string]bool{"existing": true, "from-result": true}
	for i, c := range got.Message.ToolCalls {
		if c.ID == "" || used[c.ID] {
			t.Errorf("ambiguous ID %q on call %d", c.ID, i)
		}
		used[c.ID] = true
	}
	if got.Message.ToolCalls[1].ID != "fresh" || got.Message.ToolCalls[4].ID != "other" || calls[0].ID != "existing" || calls[2].ID != "fresh" || calls[3].ID != "from-result" {
		t.Fatal("overwrote a valid ID or changed runner storage")
	}
}

func TestNativeChatToolCallTruncationFlag(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, truncated := range []bool{false, true} {
			name := "nonstream"
			if stream {
				name = "stream"
			}
			if truncated {
				name += "-truncated"
			}
			t.Run(name, func(t *testing.T) {
				t.Setenv("OLLAMA_MODELS", t.TempDir())
				t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
				t.Setenv("OLLAMA_GO_TEMPLATE", "")
				gin.SetMode(gin.TestMode)
				fixture := &mockRunner{ChatFn: func(_ context.Context, _ llm.ChatRequest, callback func(llm.ChatResponse)) error {
					callback(llm.ChatResponse{Message: api.Message{Content: "answer", Thinking: "thought"}})
					callback(llm.ChatResponse{Message: api.Message{Role: "assistant"}, Done: true, DoneReason: llm.DoneReasonLength, ToolCallsTruncated: truncated, EvalCount: 7})
					return nil
				}}
				s := newServerWithMockRunner(t, fixture)
				createMinimalGGUFModel(t, s, "terminal-model", gguftest.KV{"tokenizer.chat_template": "{{ messages[0]['content'] }}"}, "", nil)
				w := createRequest(t, s.ChatHandler, api.ChatRequest{Model: "terminal-model", Messages: []api.Message{{Role: "user", Content: "hello"}}, Stream: &stream})
				if w.Code != http.StatusOK {
					t.Fatalf("status=%d body=%s", w.Code, w.Body.String())
				}
				decoder := json.NewDecoder(w.Body)
				var final api.ChatResponse
				var content, thinking string
				for {
					var response api.ChatResponse
					if err := decoder.Decode(&response); err == io.EOF {
						break
					} else if err != nil {
						t.Fatal(err)
					}
					content += response.Message.Content
					thinking += response.Message.Thinking
					if len(response.Message.ToolCalls) != 0 {
						t.Fatalf("unexpected tool calls: %+v", response.Message.ToolCalls)
					}
					final = response
				}
				if !final.Done || final.DoneReason != "length" || final.ToolCallsTruncated != truncated || final.EvalCount != 7 || content != "answer" || thinking != "thought" {
					t.Fatalf("terminal state=%+v content=%q thinking=%q", final, content, thinking)
				}
			})
		}
	}
}
