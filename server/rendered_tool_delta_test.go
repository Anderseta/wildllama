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

func TestRenderedChatDoesNotPublishHalfOfAnInterruptedBatch(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
	t.Setenv("OLLAMA_GO_TEMPLATE", "1")
	gin.SetMode(gin.TestMode)
	const tmpl = `{{range .Messages}}{{.Content}}{{if .ToolCalls}}<tool_call>{{range .ToolCalls}}{"name":"{{.Function.Name}}","arguments":{{.Function.Arguments}}}{{end}}</tool_call>{{end}}{{end}}{{if .Tools}}tools{{end}}`
	const one = `<tool_call>{"name":"lookup","arguments":{"q":"one"}}</tool_call>`
	const partial = `<tool_call>{"name":"lookup","arguments":{"q":"two`
	for _, tc := range []struct {
		name, head, tail string
		calls            int
		cut              bool
	}{
		{"complete", one, "", 1, false},
		{"two-complete", one, one, 2, false},
		{"cut-first", "", partial, 0, true},
		{"cut-second", one, partial, 0, true},
		{"combined", one + partial, "", 0, true},
		{"waiting-for-arguments", one, "<tool_call>", 0, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := newServerWithMockRunner(t, &mockRunner{CompletionFn: func(_ context.Context, _ llm.CompletionRequest, emit func(llm.CompletionResponse)) error {
				emit(llm.CompletionResponse{Content: "intro " + tc.head})
				emit(llm.CompletionResponse{Content: tc.tail, Done: true, DoneReason: llm.DoneReasonLength})
				return nil
			}})
			createMinimalGGUFModel(t, s, "batch-limit", gguftest.KV{}, tmpl, nil)
			for _, stream := range []bool{true, false} {
				w := createRequest(t, s.ChatHandler, api.ChatRequest{
					Model: "batch-limit", Stream: &stream, Messages: []api.Message{{Role: "user", Content: "test"}},
					Tools: []api.Tool{{Type: "function", Function: api.ToolFunction{Name: "lookup", Parameters: api.ToolFunctionParameters{Type: "object"}}}},
				})
				if w.Code != http.StatusOK {
					t.Fatalf("status %d: %s", w.Code, w.Body)
				}
				var text string
				var calls, ends int
				dec := json.NewDecoder(w.Body)
				for {
					var r api.ChatResponse
					if err := dec.Decode(&r); err == io.EOF {
						break
					} else if err != nil {
						t.Fatal(err)
					}
					calls += len(r.Message.ToolCalls)
					text += r.Message.Content
					if r.Done {
						ends++
						if r.ToolCallsTruncated != tc.cut || r.DoneReason != "length" {
							t.Errorf("stream %t: cut %t, reason %q", stream, r.ToolCallsTruncated, r.DoneReason)
						}
					}
				}
				if text != "intro " || calls != tc.calls || ends != 1 {
					t.Errorf("stream %t: text %q, %d calls, %d ends", stream, text, calls, ends)
				}
			}
		})
	}
}

func TestRenderedChatPreservesTextAndToolsInSameDelta(t *testing.T) {
	for _, stream := range []bool{false, true} {
		for _, terminal := range []bool{false, true} {
			name := "nonstream"
			if stream {
				name = "stream"
			}
			if terminal {
				name += "-terminal"
			}
			t.Run(name, func(t *testing.T) {
				t.Setenv("OLLAMA_MODELS", t.TempDir())
				t.Setenv("OLLAMA_CONTEXT_LENGTH", "4096")
				t.Setenv("OLLAMA_GO_TEMPLATE", "1")
				gin.SetMode(gin.TestMode)
				fixture := &mockRunner{CompletionFn: func(_ context.Context, _ llm.CompletionRequest, callback func(llm.CompletionResponse)) error {
					callback(llm.CompletionResponse{Content: `Vou consultar. <tool_call>{"name":"lookup","arguments":{"query":"fonte completa"}}</tool_call>`, Done: terminal, DoneReason: llm.DoneReasonStop})
					if !terminal {
						callback(llm.CompletionResponse{Done: true, DoneReason: llm.DoneReasonStop})
					}
					return nil
				}}
				s := newServerWithMockRunner(t, fixture)
				tmpl := `{{range .Messages}}{{.Content}}{{if .ToolCalls}}<tool_call>{{range .ToolCalls}}{"name":"{{.Function.Name}}","arguments":{{.Function.Arguments}}}{{end}}</tool_call>{{end}}{{end}}{{if .Tools}}tools{{end}}`
				createMinimalGGUFModel(t, s, "mixed-tool-delta", gguftest.KV{}, tmpl, nil)
				w := createRequest(t, s.ChatHandler, api.ChatRequest{
					Model: "mixed-tool-delta", Messages: []api.Message{{Role: "user", Content: "pesquise"}}, Stream: &stream,
					Tools: []api.Tool{{Type: "function", Function: api.ToolFunction{Name: "lookup", Parameters: api.ToolFunctionParameters{Type: "object"}}}},
				})
				if w.Code != http.StatusOK {
					t.Fatalf("status=%d body=%s", w.Code, w.Body.String())
				}
				decoder := json.NewDecoder(w.Body)
				var content strings.Builder
				var calls []api.ToolCall
				var final api.ChatResponse
				for {
					var response api.ChatResponse
					if err := decoder.Decode(&response); err == io.EOF {
						break
					} else if err != nil {
						t.Fatal(err)
					}
					content.WriteString(response.Message.Content)
					if !response.Done && len(response.Message.ToolCalls) != 0 {
						t.Errorf("tool published before the batch was complete: %+v", response.Message.ToolCalls)
					}
					calls = append(calls, response.Message.ToolCalls...)
					final = response
				}
				if !final.Done || !strings.Contains(content.String(), "Vou consultar.") || strings.Contains(content.String(), "<tool_call>") || len(calls) != 1 {
					t.Fatalf("content=%q calls=%+v terminal=%v", content.String(), calls, final.Done)
				}
				query, ok := calls[0].Function.Arguments.Get("query")
				if calls[0].Function.Name != "lookup" || calls[0].ID == "" || !ok || query != "fonte completa" {
					t.Fatalf("tool identity or arguments lost: %+v", calls[0])
				}
			})
		}
	}
}
