package server

import (
	"context"
	"crypto/sha256"
	"fmt"
	"slices"
	"sort"
	"strings"

	"github.com/ollama/ollama/api"
)

// Exclude starts rejected by the template, then report the last boundary
// eligible for binary search. Only reviewed ChatML renderers remove whole,
// independently delimited message blocks. Others need the linear fallback.
func monotonicPromptLimit(m *Model, messages []api.Message, native bool, starts []bool) int {
	if m == nil {
		return -1
	}
	var source string
	var requireQuery bool
	if native {
		if !strings.HasPrefix(m.metadata.String("general.architecture"), "qwen") {
			return -1
		}
		source = m.metadata.String("tokenizer.chat_template")
		requireQuery = strings.Contains(source, "raise_exception('No user query found in messages.')")
	} else {
		switch resolveRendererName(m) {
		case "qwen3.8", "d3":
			requireQuery = true
		case "qwen3.5", "tev1":
		default:
			return -1
		}
	}
	lastQuery := -1
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" {
			content := strings.TrimSpace(messages[i].Content)
			if !(strings.HasPrefix(content, "<tool_response>") && strings.HasSuffix(content, "</tool_response>")) {
				lastQuery = i
				break
			}
		}
	}
	if requireQuery && lastQuery >= 0 {
		// A final tool exchange can exceed the window on its own. Keep the
		// question it answers instead of submitting an invalid query-less turn.
		clear(starts[lastQuery+1:])
	}
	if len(messages) < 32 {
		return -1
	}
	if native {
		source = strings.ReplaceAll(source, "\r\n", "\n")
		switch fmt.Sprintf("%x", sha256.Sum256([]byte(source))) {
		case "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715", // Qwen3.5
			"514d5304fcac63bda60e6faf860d5657010cf43cbc4c633c8bf678ee184e7a37": // Qwen3.8
		default:
			return -1
		}
	}
	for i, message := range messages {
		if len(message.Images) > 0 {
			return -1
		}
		switch message.Role {
		case "system":
			if i != 0 {
				return -1
			}
		case "user", "assistant", "tool":
		default:
			return -1
		}
	}
	// Keeping the latest real user query preserves historical-thinking policy.
	for i := 0; i <= lastQuery; i++ {
		if messages[i].Role == "tool" && starts[i] {
			return -1
		}
	}
	return lastQuery
}

func promptInstruction(role string) bool {
	return role == "system" || role == "developer"
}

type promptHistory struct {
	messages     []api.Message
	instructions []int
}

// Build a candidate from the original messages every time: a renderer can
// edit the headers it receives. Index pinned instructions only after a cut.
func (h *promptHistory) selectInto(dst []api.Message, start int) []api.Message {
	if start == 0 {
		return append(dst[:0], h.messages...)
	}
	if h.instructions == nil {
		h.instructions = []int{}
		for i := range h.messages {
			if promptInstruction(h.messages[i].Role) {
				h.instructions = append(h.instructions, i)
			}
		}
	}
	before, _ := slices.BinarySearch(h.instructions, start)
	if size := len(h.messages) - start + before; cap(dst) < size {
		dst = make([]api.Message, 0, size)
	} else {
		dst = dst[:0]
	}
	for _, i := range h.instructions[:before] {
		dst = append(dst, h.messages[i])
	}
	return append(dst, h.messages[start:]...)
}

type strictBudgetKey struct{}

func strictInputBudget(ctx context.Context) int {
	n, _ := ctx.Value(strictBudgetKey{}).(int)
	return n
}

// A runner without a reported window still has to honor an explicit budget.
func promptInputLimit(window, strict int) int {
	if strict > 0 && (window <= 0 || strict < window) {
		return strict
	}
	return window
}

func checkStrictInputBudget(ctx context.Context, window, size int) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if maxInput := promptInputLimit(window, strictInputBudget(ctx)); size > maxInput {
		return api.StatusError{StatusCode: 400, ErrorMessage: fmt.Sprintf("context length exceeded: rendered prompt requires %d tokens, input budget %d", size, maxInput)}
	}
	return nil
}

func fittingPromptStart(ctx context.Context, messages []api.Message, budget int, limit func([]bool) int, count func(int) (int, error)) (int, error) {
	if len(messages) == 0 || ctx.Err() != nil {
		return 0, ctx.Err()
	}
	// Keeping the entire history is always a legal boundary, including tool
	// groups. Only build the tool-ownership map when truncation is necessary.
	size, err := count(0)
	if err != nil {
		return 0, err
	}
	if strictInputBudget(ctx) > 0 {
		return 0, checkStrictInputBudget(ctx, budget, size)
	}
	if size <= budget || ctx.Err() != nil {
		return 0, ctx.Err()
	}
	valid := promptTruncationStarts(messages)
	monotonicLimit := limit(valid)
	starts := make([]int, 0, len(messages))
	changed := true
	for i := range messages {
		if i > 0 && !promptInstruction(messages[i-1].Role) {
			changed = true
		}
		if valid[i] && changed {
			starts = append(starts, i)
			changed = false
		}
	}
	countAt := func(index int) (int, error) {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
		size, err := count(starts[index])
		if err == nil {
			err = ctx.Err()
		}
		return size, err
	}
	next := 1
	if len(starts) >= 32 {
		high := sort.Search(len(starts), func(i int) bool { return starts[i] > monotonicLimit }) - 1
		if high > 1 {
			highTokens, err := countAt(high)
			if err != nil {
				return 0, err
			}
			if highTokens <= budget {
				low, lowTokens := 0, size
				// Estimate the next legal cut from the two exact counts. Halve the
				// maximum remaining span on every probe: even one enormous tool
				// reply or a long plateau costs at most one extra bisection probe.
				span := high
				for high-low > 1 {
					gap := high - low
					fraction := float64(lowTokens-budget) / float64(lowTokens-highTokens)
					offset := int(float64(gap)*fraction + 0.5)
					// Probe one boundary toward the midpoint. If the estimate
					// lies just short of a cut near an endpoint, this can
					// bracket it there rather than retaining the whole interval.
					if offset < gap/2 {
						offset++
					} else if offset > gap/2 {
						offset--
					}
					offset = min(max(offset, 1, gap-span), gap-1, span)
					mid := low + offset
					tokens, err := countAt(mid)
					if err != nil {
						return 0, err
					}
					if tokens <= budget {
						high, highTokens = mid, tokens
					} else {
						low, lowTokens = mid, tokens
					}
					span -= span / 2
				}
				return starts[high], nil
			}
			next = high + 1
		}
	}
	for i := next; i < len(starts); i++ {
		tokens, err := countAt(i)
		if err != nil || tokens <= budget {
			return starts[i], err
		}
	}
	// An oversized final tool group must retain the assistant that called it.
	return starts[len(starts)-1], nil
}
