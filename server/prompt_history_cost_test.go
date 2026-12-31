package server

import (
	"fmt"
	"reflect"
	"slices"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/types/model"
)

func TestPromptAdjacentToolsMatchIndexedHistory(t *testing.T) {
	// Exhaust short arrangements, including missing, duplicate, delayed
	// and reordered results. Compare every boundary, not just one budget.
	steps := []api.Message{
		{Role: "user"}, {Role: "assistant"},
		{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "a"}, {ID: "b"}}},
		{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "b"}}},
		{Role: "tool", ToolCallID: "a"}, {Role: "tool", ToolCallID: "b"}, {Role: "tool"},
	}
	history := make([]api.Message, 5)
	for n := 0; n < 16807; n++ {
		value := n
		for i := range history {
			history[i] = steps[value%len(steps)]
			value /= len(steps)
		}
		got := promptTruncationStarts(history)
		want := indexedPromptStarts(history, make([]bool, len(history)))
		if !slices.Equal(got, want) {
			t.Fatalf("turns %+v: got %v want %v", history, got, want)
		}
	}
}

func TestChatMessagesNativePrefixOwnership(t *testing.T) {
	msgs := make([]api.Message, 2, 5)
	msgs[0] = api.Message{Role: "assistant", Content: "<think>hidden</think>answer"}
	msgs[1] = api.Message{Role: "user", Content: "continue"}
	want := slices.Clone(msgs)
	for _, tc := range []struct {
		m     Model
		copy  bool
		first string
	}{
		{Model{Name: "local"}, false, msgs[0].Content},
		{Model{Name: "deepseek-r1"}, true, "answer"},
		{Model{Name: "local", Config: model.ConfigV2{ModelFamily: "qwen3"}}, true, "answer"},
		{Model{Name: "local", Config: model.ConfigV2{Renderer: "qwen3.5"}}, true, msgs[0].Content},
		{Model{Name: "local", System: "rules"}, true, "rules"},
		{Model{Name: "local", Messages: []api.Message{{Role: "user", Content: "saved"}}}, true, "saved"},
	} {
		got := chatMessagesForRequest(&tc.m, msgs)
		if got[0].Content != tc.first || (&got[0] != &msgs[0]) != tc.copy || !reflect.DeepEqual(msgs, want) {
			t.Fatalf("unexpected history %+v", got)
		}
		got = append(got, api.Message{Role: "user", Content: "later"})
		if msgs[:cap(msgs)][2].Content != "" {
			t.Fatal("append reached source capacity")
		}
	}
}

func TestNativeHistoryPinnedPrefix(t *testing.T) {
	msgs := []api.Message{{Role: "user"}, {Role: "assistant"}, {Role: "developer"}, {Role: "user"}, {Role: "system"}, {Role: "user"}}
	h := promptHistory{messages: msgs}
	for _, i := range []int{1, 3, 2, 5, 0, 4} {
		if h.hasPinnedPrefix(i) != (i > 2) {
			t.Fatalf("cut %d", i)
		}
		if got := h.selectInto(nil, i); !reflect.DeepEqual(got, promptMessagesFrom(msgs, i)) {
			t.Fatalf("bad cut %d: %+v", i, got)
		}
	}
}

func BenchmarkChatHistoryPreparation(b *testing.B) {
	m := &Model{Name: "test", ModelPath: "sample.gguf", ProjectorPaths: []string{"projector"}, metadata: ggufMetadata{KV: map[string]any{"general.architecture": "qwen4exp"}}}
	msgs := longTruncationHistory()
	opts := &api.Options{Runner: api.Runner{NumCtx: 32768}}
	counter := &countingHistoryRunner{}
	b.Run("fits", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			req := llm.ChatRequest{Messages: chatMessagesForRequest(m, msgs)}
			history, err := nativeInstructionMessages(m, req.Messages)
			if err != nil {
				b.Fatal(err)
			}
			req.Messages = history
			got, _, err := truncateNativeChatMessages(b.Context(), m, counter, opts, &req, true, "", nil)
			if err != nil || len(got) != len(msgs) {
				b.Fatal("bad history", err)
			}
		}
	})
	history := make([]api.Message, 0, 2048)
	for i := range 1024 {
		id := fmt.Sprintf("call_%08d", i)
		history = append(history, api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{ID: id}}}, api.Message{Role: "tool", ToolCallID: id})
	}
	b.Run("tool-boundaries", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			valid := promptTruncationStarts(history)
			if !valid[0] || valid[len(valid)-1] {
				b.Fatal("bad boundaries")
			}
		}
	})
}
