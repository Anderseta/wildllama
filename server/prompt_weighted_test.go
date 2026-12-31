package server

import (
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func multiFilePrompt() []api.Message {
	messages := longTruncationHistory()[:193:193]
	for j, pos := range []int{12, 40, 116, 162} {
		id := fmt.Sprint(j)
		messages[pos] = api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{ID: id}}}
		messages[pos+1] = api.Message{Role: "tool", ToolCallID: id, Content: strings.Repeat("func f() int { return 1 }\n", 1100+j*150)}
	}
	return messages
}

func TestFittingMultipleLargeTools(t *testing.T) {
	msgs := multiFilePrompt()
	valid := promptTruncationStarts(msgs)
	for _, costs := range [][4]int{{8192, 9200, 10240, 11400}, {0, 3, 20, 8}, {19, 2, 80000, 1}} {
		sizes := make([]int, len(msgs)+1)
		k := len(costs)
		for i := len(msgs) - 1; i >= 0; i-- {
			sizes[i] = sizes[i+1]
			if msgs[i].Role == "tool" {
				k--
				sizes[i] += costs[k]
			} else if i%5 == 0 && i > 0 {
				sizes[i] += 3
			}
		}
		for budget := 0; budget <= sizes[0]; budget += max(1, sizes[0]/300) {
			want := 0
			for want < len(msgs)-1 && (!valid[want] || sizes[want] > budget) {
				want++
			}
			calls := 0
			got, err := fittingPromptStart(t.Context(), msgs, budget, func([]bool) int { return len(msgs) - 1 }, func(i int) (int, error) {
				calls++
				if !valid[i] {
					t.Fatal("split a tool group")
				}
				return sizes[i], nil
			})
			if err != nil || got != want || calls > 11 {
				t.Fatalf("costs=%v budget=%d cut=%d want=%d calls=%d err=%v", costs, budget, got, want, calls, err)
			}
		}
	}
}

func BenchmarkFittingMultipleLargeTools(b *testing.B) {
	msgs := multiFilePrompt()
	for _, budget := range []int{5000, 16000, 24000, 32000} {
		b.Run(fmt.Sprint(budget), func(b *testing.B) {
			var calls, rendered int64
			count := func(i int) (int, error) {
				calls++
				var text strings.Builder
				for _, m := range promptMessagesFrom(msgs, i) {
					text.WriteString(m.Role)
					text.WriteByte(' ')
					text.WriteString(m.Content)
					text.WriteByte('\n')
				}
				rendered += int64(text.Len())
				return len(strings.Fields(text.String())), nil
			}
			want, err := fittingPromptStart(b.Context(), msgs, budget, func([]bool) int { return -1 }, count)
			if err != nil {
				b.Fatal(err)
			}
			calls, rendered = 0, 0
			b.ReportAllocs()
			for b.Loop() {
				got, err := fittingPromptStart(b.Context(), msgs, budget, func([]bool) int { return len(msgs) - 1 }, count)
				if err != nil || got != want {
					b.Fatalf("cut=%d want=%d err=%v", got, want, err)
				}
			}
			b.ReportMetric(float64(calls)/float64(b.N), "counts/op")
			b.ReportMetric(float64(rendered)/float64(b.N), "rendered-B/op")
		})
	}
}
