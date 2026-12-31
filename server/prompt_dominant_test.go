package server

import (
	"context"
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func largeToolHistory(pos int) []api.Message {
	msgs := longTruncationHistory()[:130:130]
	msgs = append(msgs, api.Message{Role: "user", Content: "Next step"})
	msgs[pos] = api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "read"}}}
	msgs[pos+1] = api.Message{Role: "tool", ToolCallID: "read", Content: strings.Repeat("file contents\n", 1<<14)}
	return msgs
}

func TestFittingLargeToolResult(t *testing.T) {
	for _, pos := range []int{2, 24, 64, 128} {
		msgs := largeToolHistory(pos)
		limit := func([]bool) int { return len(msgs) - 1 }
		// The tokenizer may charge far more, or far less, than raw bytes
		// would suggest. All resulting cuts must match exhaustive search.
		for _, cost := range []int{0, 11, 20000} {
			for _, budget := range []int{1, 2, 23, 65, 90, 129, 10000, 20050} {
				probes := 0
				count := func(i int) (int, error) {
					probes++
					if i == pos+1 {
						t.Fatal("split a tool result from its call")
					}
					n := len(msgs) - max(1, i)
					if i <= pos {
						n += cost
					}
					return n, nil
				}
				want, err := fittingPromptStart(t.Context(), msgs, budget, func([]bool) int { return -1 }, count)
				if err != nil {
					t.Fatal(err)
				}
				probes = 0
				got, err := fittingPromptStart(t.Context(), msgs, budget, limit, count)
				if err != nil || got != want || cost == 20000 && budget == 10000 && probes > 4 {
					t.Fatalf("pos=%d cost=%d budget=%d got=%d want=%d probes=%d err=%v", pos, cost, budget, got, want, probes, err)
				}
			}
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	msgs := largeToolHistory(84)
	probes := 0
	_, err := fittingPromptStart(ctx, msgs, 10, func([]bool) int { return len(msgs) - 1 }, func(i int) (int, error) {
		probes++
		if probes == 3 {
			cancel()
		}
		return len(msgs) - i, nil
	})
	if err != context.Canceled || probes != 3 {
		t.Fatalf("late cancellation: %d probes, err=%v", probes, err)
	}
}

func BenchmarkFittingLargeToolResult(b *testing.B) {
	for _, pos := range []int{24, 64, 104} {
		b.Run(fmt.Sprint(pos), func(b *testing.B) {
			msgs := largeToolHistory(pos)
			limit := func([]bool) int { return len(msgs) - 1 }
			calls, bytes := 0, 0
			count := func(i int) (int, error) {
				calls++
				p := promptMessagesFrom(msgs, i)
				var rendered strings.Builder
				for j := range p {
					rendered.WriteString(p[j].Role)
					rendered.WriteString(p[j].Content)
					rendered.WriteByte('\n')
				}
				bytes += rendered.Len()
				return len(strings.Fields(rendered.String())), nil
			}
			b.ReportAllocs()
			for b.Loop() {
				cut, err := fittingPromptStart(b.Context(), msgs, 20000, limit, count)
				if err != nil || cut != pos+2 {
					b.Fatalf("cut=%d err=%v", cut, err)
				}
			}
			b.ReportMetric(float64(calls)/float64(b.N), "counts/op")
			b.ReportMetric(float64(bytes)/float64(b.N), "rendered-B/op")
		})
	}
}
