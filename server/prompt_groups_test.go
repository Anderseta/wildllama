package server

import (
	"fmt"
	"slices"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestPromptTruncationKeepsParallelToolResultsWithCall(t *testing.T) {
	messages := []api.Message{
		{Role: "user", Content: "question"},
		{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "a"}, {ID: "b"}}},
		{Role: "tool", ToolCallID: "b", Content: "second result"},
		{Role: "tool", ToolCallID: "a", Content: "first result"},
		{Role: "assistant", Content: "answer"},
		{Role: "user", Content: "next"},
	}
	starts := promptTruncationStarts(messages)
	for i, want := range []bool{true, true, false, false, true, true} {
		if starts[i] != want {
			t.Fatalf("cut %d: got %v, want %v", i, starts[i], want)
		}
	}
}

func parallelToolHistory(rounds, width int, reorder bool) []api.Message {
	var messages []api.Message
	for round := range rounds {
		calls := make([]api.ToolCall, width)
		for j := range calls {
			calls[j].ID = fmt.Sprintf("call_%04d_%04d", round, j)
		}
		messages = append(messages, api.Message{Role: "user"}, api.Message{Role: "assistant", ToolCalls: calls})
		for j := range calls {
			if reorder {
				j = (j + width/2) % width
			}
			messages = append(messages, api.Message{Role: "tool", ToolCallID: calls[j].ID})
		}
	}
	return append(messages, api.Message{Role: "user"})
}

func TestPromptParallelToolBoundaries(t *testing.T) {
	for _, width := range []int{8, 9, 16, 128, 129} {
		for _, reorder := range []bool{false, true} {
			messages := parallelToolHistory(3, width, reorder)
			check := func() {
				t.Helper()
				want := indexedPromptStarts(messages, make([]bool, len(messages)))
				if got := promptTruncationStarts(messages); !slices.Equal(got, want) {
					t.Fatalf("width=%d reorder=%v: got %v want %v", width, reorder, got, want)
				}
			}
			check()
			// Missing IDs, repeated IDs and more results than calls.
			messages[2].ToolCallID = ""
			messages[3].ToolCallID = messages[4].ToolCallID
			messages = slices.Insert(messages, 2+width, messages[3])
			check()
			// A delayed result belongs to the first group even after the
			// second group's local index has been populated.
			messages[len(messages)-2].ToolCallID = messages[3].ToolCallID
			check()
		}
	}
}

func BenchmarkPromptParallelToolBoundaries(b *testing.B) {
	for _, tc := range []struct {
		name    string
		width   int
		reorder bool
	}{
		{"single", 1, false},
		{"ordered", 16, false},
		{"reordered", 16, true},
	} {
		b.Run(tc.name, func(b *testing.B) {
			messages := parallelToolHistory(32, tc.width, tc.reorder)
			want := indexedPromptStarts(messages, make([]bool, len(messages)))
			var got []bool
			b.ReportAllocs()
			for b.Loop() {
				got = promptTruncationStarts(messages)
			}
			if !slices.Equal(got, want) {
				b.Fatal("tool boundaries changed")
			}
		})
	}
}
