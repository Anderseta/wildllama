package server

import (
	"context"
	"crypto/sha256"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"
	"sync"

	"github.com/ollama/ollama/api"
)

// Below eight possible cuts a linear walk is normally small. A dominant
// payload can still justify a direct probe on either side of its group.
const promptSearchThreshold = 8

// Exclude starts rejected by the template, then report the last boundary
// eligible for binary search. Only reviewed templates remove whole,
// independently delimited message blocks. Others need the linear fallback.
func monotonicPromptLimit(m *Model, messages []api.Message, native bool, starts []bool) int {
	var sizer promptSizer
	return sizer.monotonicLimit(m, messages, native, starts)
}

func (sizer *promptSizer) monotonicLimit(m *Model, messages []api.Message, native bool, starts []bool) int {
	if m == nil {
		return -1
	}
	var source, arch string
	var requireQuery bool
	if native {
		arch = m.metadata.String("general.architecture")
		source = m.metadata.String("tokenizer.chat_template")
		requireQuery = strings.HasPrefix(arch, "qwen") && strings.Contains(source, "raise_exception('No user query found in messages.')")
	} else {
		switch resolveRendererName(m) {
		case "qwen3.8", "d3":
			requireQuery = true
			sizer.retainThinking = true
		case "qwen3.5", "tev1", "qwen3-vl-instruct", "qwen3-vl-thinking":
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
	if len(messages) < 3 || lastQuery < 0 {
		return -1
	}
	if native {
		if !knownHistorySource(source, arch) {
			return -1
		}
		// Only inspect reviewed templates. Some read reasoning_content
		// exclusively after the last query, outside the removable history.
		sizer.retainThinking = strings.Contains(source, "preserve_thinking is undefined or preserve_thinking is true")
	}
	// The last query is present at every probe. Attachments on that query
	// keep the same numbering and media budget. For earlier Qwen attachments
	// we can only search within windows of identical retained media.
	qwen := !native || strings.HasPrefix(arch, "qwen")
	fixedMedia := qwen || arch == "muse-glimmer"
	plainText := arch == "gemma4" || arch == "nemochonk"
	for i := range messages {
		message := &messages[i]
		if len(message.Images) > 0 && (!fixedMedia || i != lastQuery) {
			if !sizer.allowMediaWindows || !qwen || i >= lastQuery || message.Role != "user" || !starts[i] {
				return -1
			}
			sizer.splitMedia = true
		}
		// Gemma folds consecutive assistant messages together. NemoChonk's
		// text template only defines user and assistant turns.
		if plainText && (len(message.ToolCalls) > 0 || message.Role == "tool" ||
			message.Role == "assistant" && i > 0 && messages[i-1].Role == "assistant") {
			return -1
		}
		switch message.Role {
		case "system", "developer":
			// Go Qwen renderers retain the same leading instructions at
			// every cut. Interleaved instructions need the linear fallback.
			if native && (i != 0 || message.Role != "system") || i > 0 && !promptInstruction(messages[i-1].Role) {
				return -1
			}
		case "tool":
			// Muse can resolve tool names by scanning other messages.
			// Keep the general path when the result has no explicit ID.
			if arch == "muse-glimmer" && message.ToolCallID == "" {
				return -1
			}
		case "user", "assistant":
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

// At most one normalized string per reviewed digest. Never cache unknown
// templates or retain model buffers, rendered prompts or private messages.
var knownHistoryDigests sync.Map

func knownHistorySource(source, arch string) bool {
	// The largest reviewed source is under 18 KiB, including CRLF.
	if source == "" || len(source) > 32<<10 {
		return false
	}
	source = strings.ReplaceAll(source, "\r\n", "\n")
	if digest, ok := knownHistoryDigests.Load(source); ok {
		return reviewedHistoryTemplate(digest.(string), arch)
	}
	digest := fmt.Sprintf("%x", sha256.Sum256([]byte(source)))
	if !reviewedHistoryTemplate(digest, arch) {
		return false
	}
	knownHistoryDigests.Store(strings.Clone(source), digest)
	return true
}

// Match the exact embedded source, never a model name. The Qwen4 template
// orders results within a tool group, so the caller must retain whole groups.
// Muse chooses the end marker from the *next* role, unchanged by prefix cuts.
func reviewedHistoryTemplate(digest, arch string) bool {
	switch arch {
	case "muse-glimmer":
		return digest == "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3"
	case "nemochonk":
		return digest == "cc1ede0b07bfb931eeafea64edd9d2e2018add2587aa5a491b8d48ff64f34a36"
	case "gemma4":
		return digest == "36e3a42e5cf14cd0020e72d92e1fdd9970f59b82170e421f0cbe1bb42bead3f0"
	case "spark2_5":
		return digest == "480576bd2ef80726a0dba6406d72ca37f4f4f9ca747c7f1c8d159dbdf40f6929"
	case "nanbeige":
		return digest == "f2b1e2a1be25d277e8c903a2aa4d69ca5fd8a0fcb37d4792088e72426df5b91c"
	}
	if !strings.HasPrefix(arch, "qwen") {
		return false
	}
	switch digest {
	case "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715", // Qwen3.5
		"c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041", // Qwen3.5, reasoning instructions
		"9dd2fbd270feaa1fbef2d4f634d7887c9c506e3bde140f8e7351c8944e8fd235", // Qwen3.5, preserved thinking
		"514d5304fcac63bda60e6faf860d5657010cf43cbc4c633c8bf678ee184e7a37", // Qwen3.8
		"fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f": // Qwen4
		return true
	default:
		return false
	}
}

func promptInstruction(role string) bool {
	return role == "system" || role == "developer"
}

type promptHistory struct {
	messages     []api.Message
	instructions []int
}

// Index pinned instructions only after a cut.
func (h *promptHistory) hasPinnedPrefix(start int) bool {
	if h.instructions == nil {
		h.instructions = []int{}
		for i := range h.messages {
			if promptInstruction(h.messages[i].Role) {
				h.instructions = append(h.instructions, i)
			}
		}
	}
	return len(h.instructions) != 0 && h.instructions[0] < start
}

// Build a candidate from the original messages every time: a renderer can
// edit the headers it receives.
func (h *promptHistory) selectInto(dst []api.Message, start int) []api.Message {
	if start == 0 || !h.hasPinnedPrefix(start) {
		return append(dst[:0], h.messages[start:]...)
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

// Tool arguments can carry entire patches even when message.Content is
// empty. Inspect only ordinary JSON values, never run a custom marshaler
// or allocate a second copy of the patch just to choose a probe.
type promptArgumentSize struct {
	bytes     int64
	remaining int
	visit     func(string, any) bool
}

func (s *promptArgumentSize) add(v any, depth int) {
	s.remaining--
	if depth > 4 {
		return
	}
	switch x := v.(type) {
	case string:
		s.bytes += int64(len(x))
	case []any:
		for _, item := range x {
			if s.remaining == 0 {
				return
			}
			s.add(item, depth+1)
		}
	case map[string]any:
		for _, item := range x {
			if s.remaining == 0 {
				return
			}
			s.add(item, depth+1)
		}
	}
}

// Reuse one ordered-map visitor for the entire search. Text-only histories
// and tools with no arguments need no scratch allocation.
type promptSizer struct {
	args              *promptArgumentSize
	media             chatMediaBudget
	retainThinking    bool
	allowMediaWindows bool
	splitMedia        bool
}

// A call and its results are indivisible. Several medium payloads in one
// group can therefore dominate even when no single message does.
func (s *promptSizer) groupWeight(messages []api.Message) int64 {
	var size int64
	if s.args != nil {
		s.args.bytes, s.args.remaining = 0, 257
	}
	for i := range messages {
		msg := &messages[i]
		if promptInstruction(msg.Role) {
			continue
		}
		size += int64(len(msg.Content)) + 48 // role and delimiters
		// Only some templates replay reasoning from before the last query.
		// A short visible answer can follow a much larger reasoning block.
		if s.retainThinking && msg.Role == "assistant" {
			size += int64(len(msg.Thinking))
		}
		for j := range msg.ToolCalls {
			values := &msg.ToolCalls[j].Function.Arguments
			if values.Len() == 0 {
				continue
			}
			if s.args == nil {
				args := &promptArgumentSize{remaining: 257}
				args.visit = func(_ string, v any) bool {
					args.add(v, 0)
					return args.remaining != 0
				}
				s.args = args
			}
			if s.args.remaining == 0 {
				break
			}
			values.All()(s.args.visit)
		}
	}
	// Discard partial totals to keep hints independent of map iteration order.
	if s.args != nil && s.args.remaining > 0 {
		size += s.args.bytes
	}
	return size
}

// A pasted file or a large tool result can account for most of a chat.
// Interpolating by turn count alone then repeatedly sends the same file to
// the tokenizer. Use text length only to choose a probe, never as a token
// count. The two exact counts must still bracket the earliest fitting cut.
func (sizer *promptSizer) probeHints(messages []api.Message, starts []int, high int) (dominant int, weights []int64, uniform bool) {
	if high < 2 {
		return -1, nil, false
	}
	var total, largest int64
	smallest := int64(math.MaxInt64)
	var index int
	for i := range high {
		size := sizer.groupWeight(messages[starts[i]:starts[i+1]])
		total += size
		smallest = min(smallest, size)
		if size > largest {
			largest, index = size, i
		}
	}
	if largest >= 16<<10 && largest >= total-total/4 {
		return index, nil, false
	}
	if high >= 32 && largest-smallest <= smallest/4 {
		return -1, nil, true
	}
	// Several large results separated by short turns skew interpolation by
	// turn count. Index cumulative bytes at legal cuts only for skewed inputs.
	if high < 32 || largest < 4096 || total < 32<<10 || largest < 4*(total/int64(high)) || high > 65536 {
		return -1, nil, false
	}
	weights = make([]int64, high+1)
	for group := range high {
		weights[group+1] = weights[group] + sizer.groupWeight(messages[starts[group]:starts[group+1]])
	}
	return -1, weights, false
}

func fittingPromptStart(ctx context.Context, messages []api.Message, budget int, limit func([]bool) int, count func(int) (int, error)) (int, error) {
	var sizer promptSizer
	return sizer.fittingStart(ctx, messages, budget, limit, count)
}

func (sizer *promptSizer) fittingStart(ctx context.Context, messages []api.Message, budget int, limit func([]bool) int, count func(int) (int, error)) (int, error) {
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
	if sizer.splitMedia && monotonicLimit > 0 && len(starts) > 2 && sizer.media.at(0) > budget {
		// Text counts need not be monotonic across image boundaries, but
		// the retained media cost can only decrease. Skip cuts that cannot
		// fit even with zero text. Always probe the final legal fallback.
		next = sort.Search(len(starts), func(i int) bool {
			return i == len(starts)-1 || starts[i] >= monotonicLimit || sizer.media.at(starts[i]) <= budget
		})
	}
	if monotonicLimit > 0 && !sizer.splitMedia && len(starts) > 2 {
		high := sort.Search(len(starts), func(i int) bool { return starts[i] > monotonicLimit }) - 1
		group, weights, uniform := sizer.probeHints(messages, starts, high)
		if high > 1 && (len(starts) >= promptSearchThreshold || group >= 0) {
			low, lowTokens := 0, size
			var highTokens int
			var highKnown bool
			if group >= 0 {
				// Try removing the large payload before probing other cuts.
				// If it alone crosses the budget we can certify the cut
				// without sending it with each preceding short turn.
				for _, mid := range [...]int{group + 1, group} {
					if mid == 0 {
						break // Already counted the full history.
					}
					tokens, err := countAt(mid)
					if err != nil {
						return 0, err
					}
					if tokens > budget {
						low, lowTokens = mid, tokens
						break
					}
					high, highTokens, highKnown = mid, tokens, true
				}
			} else if len(starts) < 32 || len(messages[starts[high]].Images) != 0 {
				// Keep the two-call path for small histories and fixed media.
				low = 1
				lowTokens, err = countAt(low)
				if err != nil || lowTokens <= budget {
					return starts[low], err
				}
			}
			if low == high {
				highTokens = lowTokens
			} else if !highKnown {
				highTokens, err = countAt(high)
				if err != nil {
					return 0, err
				}
			}
			if highTokens <= budget {
				// Estimate the next legal cut from the two exact counts. Halve the
				// maximum remaining span on every probe: even one enormous tool
				// reply or a long plateau costs at most one extra bisection probe.
				span := high - low
				for high-low > 1 {
					gap := high - low
					fraction := float64(lowTokens-budget) / float64(lowTokens-highTokens)
					var offset int
					if weights != nil {
						target := float64(weights[high]-weights[low]) * fraction
						offset = sort.Search(gap, func(i int) bool {
							return float64(weights[low+i]-weights[low]) >= target
						})
						// If the estimate lands inside a large late group,
						// try its near edge first. When that group is too
						// expensive the very next probe can omit it without
						// being clamped back to the middle of a long history.
						if offset > gap/2 && offset > 1 && weights[low+offset]-weights[low+offset-1] >= 4096 {
							offset--
						}
					} else if uniform {
						// Try the estimated first fit on the left, or its
						// predecessor on the right. For equal-sized turns
						// the next probe then certifies the adjacent cut.
						offset = int(math.Ceil(float64(gap) * float64(lowTokens-budget) / float64(lowTokens-highTokens)))
						if fraction > 0.5 {
							offset--
						}
					} else {
						// For uneven costs bias toward the midpoint to avoid
						// retaining a large interval on a near miss.
						offset = int(float64(gap)*fraction + 0.5)
						if offset < gap/2 {
							offset++
						} else if offset > gap/2 {
							offset--
						}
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
		// Keep the first possible cut cheap, including after media pruning.
		// Outside reviewed windows we still need to check every cut.
		if i == next || !sizer.splitMedia || starts[i] >= monotonicLimit {
			tokens, err := countAt(i)
			if err != nil || tokens <= budget {
				return starts[i], err
			}
			continue
		}
		// Cutting past a picture can renumber every later placeholder.
		// Probe the shortest history retaining these same attachments
		// first. If it is too large, skip the entire window without
		// rendering its longer candidates.
		end := i
		for end+1 < len(starts) && starts[end+1] <= monotonicLimit && len(messages[starts[end]].Images) == 0 {
			end++
		}
		tokens, err := countAt(end)
		if err != nil {
			return 0, err
		}
		if tokens > budget {
			i = end
			continue
		}
		for i < end {
			mid := i + (end-i)/2
			tokens, err := countAt(mid)
			if err != nil {
				return 0, err
			}
			if tokens <= budget {
				end = mid
			} else {
				i = mid + 1
			}
		}
		return starts[end], nil
	}
	// An oversized final tool group must retain the assistant that called it.
	return starts[len(starts)-1], nil
}
