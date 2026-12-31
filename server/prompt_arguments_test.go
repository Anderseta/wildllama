package server

import (
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func promptWithEdit(turns, pos int, nested bool) []api.Message {
	msgs := longTruncationHistory()[:turns:turns]
	msgs = append(msgs, api.Message{Role: "user", Content: "Continue"})
	payload := strings.Repeat("line of source\n", 1<<14)
	args := api.NewToolCallFunctionArguments()
	if nested {
		args.Set("files", []any{map[string]any{"path": "example", "edits": []any{map[string]any{"patch": payload}}}})
	} else {
		args.Set("patch", payload)
	}
	msgs[pos] = api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{ID: "a", Function: api.ToolCallFunction{Name: "edit", Arguments: args}}}}
	msgs[pos+1] = api.Message{Role: "tool", ToolCallID: "a", Content: "ok"}
	return msgs
}

func TestFittingLargeToolArguments(t *testing.T) {
	for _, turns := range []int{18, 130} {
		for _, pos := range []int{2, turns / 2, turns - 2} {
			for _, nested := range []bool{false, true} {
				msgs := promptWithEdit(turns, pos, nested)
				for _, cost := range []int{0, 11, 40000} {
					for _, budget := range []int{1, 7, 28, 100, 20000, 40010, 50000} {
						probes := 0
						count := func(i int) (int, error) {
							if i == pos+1 {
								t.Fatal("orphan tool result")
							}
							probes++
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
						got, err := fittingPromptStart(t.Context(), msgs, budget, func([]bool) int { return len(msgs) - 1 }, count)
						if err != nil || got != want || cost == 40000 && budget == 20000 && probes > 5 {
							t.Fatalf("turns=%d pos=%d nested=%v budget=%d cost=%d got=%d want=%d probes=%d err=%v", turns, pos, nested, budget, cost, got, want, probes, err)
						}
					}
				}
			}
		}
	}
}

func TestPromptGroupWeightBounded(t *testing.T) {
	var sizer promptSizer
	m := promptWithEdit(18, 4, true)
	group := m[4:6]
	if got := sizer.groupWeight(group); got < 200000 {
		t.Fatalf("missing patch: %d", got)
	}
	args := api.NewToolCallFunctionArguments()
	values := make(map[string]any)
	for i := range 300 {
		values[fmt.Sprint(i)] = strings.Repeat("x", i)
	}
	args.Set("edits", values)
	group[0].ToolCalls[0].Function.Arguments = args
	if got := sizer.groupWeight(group); got != 98 {
		t.Fatalf("partial map size included: %d", got)
	}
	cycle := map[string]any{}
	cycle["self"] = cycle
	args.Set("edits", cycle)
	if got := sizer.groupWeight(group); got != 98 {
		t.Fatalf("unbounded cycle: %d", got)
	}
}

func BenchmarkFittingToolArguments(b *testing.B) {
	for _, pos := range []int{24, 64, 104} {
		b.Run(fmt.Sprint(pos), func(b *testing.B) {
			msgs := promptWithEdit(130, pos, true)
			limit := func([]bool) int { return len(msgs) - 1 }
			probes, bytes := 0, 0
			count := func(i int) (int, error) {
				probes++
				var prompt strings.Builder
				for _, msg := range promptMessagesFrom(msgs, i) {
					prompt.WriteString(msg.Content)
					for _, call := range msg.ToolCalls {
						prompt.WriteString(call.Function.Arguments.String())
					}
					prompt.WriteByte('\n')
				}
				bytes += prompt.Len()
				return len(strings.Fields(prompt.String())), nil
			}
			for b.Loop() {
				cut, err := fittingPromptStart(b.Context(), msgs, 20000, limit, count)
				if err != nil || cut != pos+2 {
					b.Fatalf("cut %d err %v", cut, err)
				}
			}
			b.ReportMetric(float64(probes)/float64(b.N), "counts/op")
			b.ReportMetric(float64(bytes)/float64(b.N), "rendered-B/op")
		})
	}
}
