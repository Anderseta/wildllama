package openai

import (
	"encoding/json"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
)

func BenchmarkResponsesToolHistoryJSON(b *testing.B) {
	const count = 32
	part := ResponsesTextContent{Type: "input_text", Text: strings.Repeat("function test() { return \"á\"; }\n", 256)}
	item, err := json.Marshal(map[string]any{"type": "function_call_output", "call_id": "call", "output": []ResponsesContent{part, part}})
	if err != nil {
		b.Fatal(err)
	}
	wire := []byte("[" + strings.TrimSuffix(strings.Repeat(string(item)+",", count), ",") + "]")
	b.SetBytes(int64(len(wire)))
	b.ReportAllocs()
	for b.Loop() {
		var r ResponsesInput
		if err := json.Unmarshal(wire, &r); err != nil || len(r.Items) != count {
			b.Fatal(err)
		}
	}
}

func BenchmarkChatMultipartToolHistory(b *testing.B) {
	result := strings.Repeat("if n < 10 && enabled { run() }\n", 384)
	req := ChatCompletionRequest{}
	for range 32 {
		req.Messages = append(req.Messages,
			Message{Role: "user", Content: "show the changes"},
			Message{Role: "tool", ToolCallID: "call", Content: []any{
				map[string]any{"type": "text", "text": result},
			}},
		)
	}
	b.ReportAllocs()
	for b.Loop() {
		chat, err := FromChatRequest(req)
		if err != nil || len(chat.Messages) != len(req.Messages) || chat.Messages[len(req.Messages)-1].Content != result {
			b.Fatal("incorrect tool history", err)
		}
	}
}

func BenchmarkDispatchCodingHistory(b *testing.B) {
	message, err := json.Marshal(map[string]string{
		"type": "function_call_output", "call_id": "call",
		"output": strings.Repeat("if n < 10 && enabled { run() }\n", 384),
	})
	if err != nil {
		b.Fatal(err)
	}
	body := []byte(`{"model":"test","input":[` + strings.Repeat(string(message)+",", 31) + string(message) + "]}")
	b.SetBytes(int64(len(body)))
	b.ReportAllocs()
	for b.Loop() {
		if plan, rewritten, err := DispatchResponsesCompaction(body); err != nil || plan != nil || rewritten != nil {
			b.Fatal("ordinary tool history triggered compaction", err)
		}
	}
}

func TestResponsesArrayOwnershipAndErrors(t *testing.T) {
	wire := []byte(`[{"ROLE":"user","content":[{"type":"input_text","text":"} ] \" [] [ ]"}]},{"type":"tool_search_output","tools":[{"name":"f","parameters":{"x":[[1]]}}]}]`)
	var r ResponsesInput
	if err := json.Unmarshal(wire, &r); err != nil {
		t.Fatal(err)
	}
	clear(wire)
	if got := r.Items[0].(ResponsesInputMessage).Content[0].(ResponsesTextContent).Text; got != `} ] " [] [ ]` {
		t.Fatal(got)
	}
	if got := string(r.Items[1].(ResponsesToolSearchOutput).Tools[0]); got != `{"name":"f","parameters":{"x":[[1]]}}` {
		t.Fatal(got)
	}
	for _, invalid := range []string{
		`[] trailing`, `[{}]`, `[null]`, `[{"role":"user","content":[42]}]`,
		`[{"role":"user"},{"type":"function_call_output","call_id":"c","output":[{"type":"bad"}]}]`,
	} {
		if err := r.UnmarshalJSON([]byte(invalid)); err == nil || len(r.Items) != 2 {
			t.Fatalf("invalid history %s: error=%v items=%d", invalid, err, len(r.Items))
		}
	}
}

type countedArgument int

func (n *countedArgument) MarshalJSON() ([]byte, error) {
	*n++
	return []byte(`"edit"`), nil
}

func TestMixedToolChunkSerializesArgumentsOnce(t *testing.T) {
	var n countedArgument
	args := api.NewToolCallFunctionArguments()
	args.Set("patch", &n)
	r := api.ChatResponse{Message: api.Message{
		Thinking: "plan", ToolCalls: []api.ToolCall{{Function: api.ToolCallFunction{Name: "apply", Arguments: args}}},
	}}
	chunks := ToStreamChunks("id", r, true)
	if n != 1 || len(chunks) != 2 {
		t.Fatalf("serializations=%d chunks=%d", n, len(chunks))
	}
	first, second := chunks[0].Choices[0].Delta, chunks[1].Choices[0].Delta
	if first.Reasoning != "plan" || first.Role != "assistant" || first.Content != nil || len(first.ToolCalls) != 0 ||
		second.Reasoning != "" || second.Role != "" || second.ToolCalls[0].Function.Arguments != `{"patch":"edit"}` {
		t.Fatalf("unexpected deltas: %+v, %+v", first, second)
	}
}

func BenchmarkStreamMixedToolChunk(b *testing.B) {
	args := api.NewToolCallFunctionArguments()
	args.Set("patch", strings.Repeat("edit <line>\n", 1024))
	r := api.ChatResponse{Model: "test", CreatedAt: time.Unix(1, 0), Message: api.Message{
		Thinking: "apply change", ToolCalls: []api.ToolCall{{ID: "call", Function: api.ToolCallFunction{Name: "apply_patch", Arguments: args}}},
	}}
	b.ReportAllocs()
	for b.Loop() {
		chunks := ToStreamChunks("id", r, true)
		if len(chunks) != 2 || len(chunks[1].Choices[0].Delta.ToolCalls) != 1 {
			b.Fatal("missing tool call")
		}
	}
}
