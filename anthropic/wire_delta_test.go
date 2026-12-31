package anthropic

import (
	"bytes"
	"encoding/json"
	"errors"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestMessagesWireOwnership(t *testing.T) {
	got := NewStreamConverter("id", "model", 12)
	want := NewStreamConverter("id", "model", 12)
	text := api.Message{Content: "á\n<line>"}
	thought := api.Message{Thinking: "思考"}
	tool := api.ToolCall{ID: "call_1", Function: api.ToolCallFunction{Name: "search", Arguments: makeArgs("text", "a\"b")}}
	for i, chunk := range []api.ChatResponse{
		{Message: thought}, {Message: thought}, {Message: text}, {Message: text},
		{Message: api.Message{Thinking: "a", Content: "b"}}, {},
		{Message: api.Message{Content: "tool", ToolCalls: []api.ToolCall{tool}}},
		{Message: text}, {Message: text},
		{Message: text, Done: true, DoneReason: "stop", Metrics: api.Metrics{PromptEvalCount: 127, EvalCount: 11}},
		{Message: text},
	} {
		events := want.Process(chunk)
		index := 0
		n, err := got.WriteForWire(chunk, func(name string, data any) error {
			if index >= len(events) || name != events[index].Event {
				t.Fatalf("chunk %d event %d: %s", i, index, name)
			}
			a, err := json.Marshal(data)
			if err != nil {
				t.Fatal(err)
			}
			b, err := json.Marshal(events[index].Data)
			if err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(a, b) {
				t.Fatalf("chunk %d event %d: %s, want %s", i, index, a, b)
			}
			index++
			return nil
		})
		if err != nil || n != len(events) || index != n || got.wireDelta != (ContentBlockDeltaEvent{}) || got.wireEvents != ([3]StreamEvent{}) {
			t.Fatalf("chunk %d: count %d, sent %d, err %v", i, n, index, err)
		}
	}
}

func TestMessagesWireWriteError(t *testing.T) {
	stop := errors.New("disconnected")
	for _, active := range []bool{true, false} {
		c := NewStreamConverter("id", "model", 0)
		chunk := api.ChatResponse{Message: api.Message{Content: "partial"}}
		if active {
			c.Process(chunk)
		}
		calls := 0
		_, err := c.WriteForWire(chunk, func(_ string, _ any) error {
			calls++
			return stop
		})
		if !errors.Is(err, stop) || calls != 1 || c.wireDelta != (ContentBlockDeltaEvent{}) || c.wireEvents != ([3]StreamEvent{}) {
			t.Fatalf("active=%t: calls=%d err=%v", active, calls, err)
		}
	}
}
