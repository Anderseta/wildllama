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

func TestFittingShortHistoryWithDominantGroup(t *testing.T) {
	// The same large file may be nearly free for a particular tokenizer.
	// The byte hint must never change the retained slice, even on plateaus.
	for turns := 4; turns <= 14; turns += 2 {
		for pos := 2; pos < turns; pos += 2 {
			msgs := promptWithEdit(turns, pos, true)
			valid := promptTruncationStarts(msgs)
			for _, cost := range []int{0, 3, 20000} {
				for _, budget := range []int{0, 1, 2, 3, 7, 10, 10000, 20001, 20004, 20012} {
					count := func(i int) (int, error) {
						size := (len(msgs) - max(1, i) + 1) / 2
						if i <= pos {
							size += cost
						}
						return size, nil
					}
					want, err := fittingPromptStart(t.Context(), msgs, budget, func([]bool) int { return -1 }, count)
					if err != nil {
						t.Fatal(err)
					}
					seen := make(map[int]bool)
					got, err := fittingPromptStart(t.Context(), msgs, budget, func([]bool) int { return turns }, func(i int) (int, error) {
						if seen[i] || !valid[i] {
							t.Fatalf("invalid or repeated cut %d at pos=%d turns=%d", i, pos, turns)
						}
						seen[i] = true
						return count(i)
					})
					if err != nil || got != want || cost == 20000 && budget == 10000 && len(seen) > 3 {
						t.Fatalf("turns=%d pos=%d cost=%d budget=%d cut=%d want=%d seen=%v err=%v", turns, pos, cost, budget, got, want, seen, err)
					}
				}
			}
		}
	}
}

func BenchmarkFittingShortToolHistory(b *testing.B) {
	for _, rounds := range []int{2, 5, 12} {
		b.Run(fmt.Sprint(rounds), func(b *testing.B) {
			m, msgs := windowHistory(b, rounds, true, false)
			pos := len(msgs) - 2
			msgs[pos].Content = strings.Repeat("source code\n", 1<<14)
			limit := func(valid []bool) int { return monotonicPromptLimit(m, msgs, false, valid) }
			var calls, rendered int64
			history := promptHistory{messages: msgs}
			var scratch []api.Message
			count := func(i int) (int, error) {
				scratch = history.selectInto(scratch, i)
				prompt, err := renderPrompt(m, scratch, nil, nil)
				calls++
				rendered += int64(len(prompt))
				return len(prompt), err
			}
			b.ReportAllocs()
			for b.Loop() {
				cut, err := fittingPromptStart(b.Context(), msgs, 32000, limit, count)
				if err != nil || cut != pos+1 {
					b.Fatalf("cut=%d err=%v", cut, err)
				}
			}
			b.ReportMetric(float64(calls)/float64(b.N), "counts/op")
			b.ReportMetric(float64(rendered)/float64(b.N), "rendered-B/op")
		})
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
