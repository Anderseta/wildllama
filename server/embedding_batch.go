package server

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"hash/maphash"
	"math"
	"net/http"
	"slices"
	"sort"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"golang.org/x/sync/errgroup"
)

type embeddingInput struct {
	text  string
	media [][]byte
}

// Different inputs can have identical retained tokens after truncation.
// Borrow IDs only from the current sequential tokenizer window. Keep four
// recent results inline and a bounded overflow for interleaved documents.
// Individual workers and physical-limit retries use a nil window.
type embeddingPrefix struct {
	ids  []int
	text string
}

type embeddingPrefixWindow struct {
	recent [4]embeddingPrefix
	next   int
	older  []embeddingPrefix
	bytes  int
}

func (w *embeddingPrefixWindow) detokenize(ctx context.Context, r llm.LlamaServer, ids []int) (string, error) {
	if w == nil {
		return r.Detokenize(ctx, ids)
	}
	for _, prefix := range w.recent {
		if slices.Equal(prefix.ids, ids) {
			return prefix.text, nil
		}
	}
	for _, prefix := range w.older {
		if len(prefix.ids) == len(ids) && prefix.ids[len(ids)-1] == ids[len(ids)-1] &&
			prefix.ids[len(ids)/2] == ids[len(ids)/2] && slices.Equal(prefix.ids, ids) {
			return prefix.text, nil
		}
	}
	text, err := r.Detokenize(ctx, ids)
	if err == nil {
		// The rows themselves are already live until releaseTokens. Bound
		// both the extra text retained and the worst-case comparison work.
		old := w.recent[w.next]
		const olderLimit = 64 - len(w.recent)
		if len(old.ids) > 0 && len(w.older) < olderLimit && len(old.ids) <= 8192 && len(old.text) <= (256<<10)-w.bytes {
			if w.older == nil {
				w.older = make([]embeddingPrefix, 0, olderLimit)
			}
			w.older = append(w.older, old)
			w.bytes += len(old.text)
		}
		w.recent[w.next] = embeddingPrefix{ids, text}
		w.next = (w.next + 1) % len(w.recent)
	}
	return text, err
}

// Single-slot workers can overlap tokenizer windows. Admit only prefixes
// already repeated in a window. Copy just the retained IDs so the tokenizer's
// shared backing array can be released. Each entry points at a source row,
// never a vector being written by a worker.
type embeddingHotPrefixes struct {
	entries [8]struct {
		ids []int
		row int
	}
	next int
}

func (h *embeddingHotPrefixes) lookup(ids []int) (int, bool) {
	if h.entries[0].ids == nil {
		return 0, false
	}
	for _, entry := range h.entries {
		if len(entry.ids) != 0 && slices.Equal(entry.ids, ids) {
			return entry.row, true
		}
	}
	return 0, false
}

func (h *embeddingHotPrefixes) admit(ids []int, row, limit int) {
	// At most 16K IDs per request. The model limit bounds every prefix
	// even when BOS or EOS change the effective size by a token.
	if len(ids) == 0 || len(ids) > limit || limit > 16<<10 {
		return
	}
	entry := &h.entries[h.next]
	if cap(entry.ids) < len(ids) {
		entry.ids = make([]int, len(ids))
	}
	entry.ids = entry.ids[:len(ids)]
	copy(entry.ids, ids)
	entry.row = row
	h.next = (h.next + 1) % min(len(h.entries), (16<<10)/limit)
}

// A runner can report an allocation failure as 413. Repacking the same
// work or shortening the input would hide the diagnostic from the caller.
func retryEmbeddingLimit(err error) bool {
	var status api.StatusError
	return errors.As(err, &status) && status.StatusCode == http.StatusRequestEntityTooLarge && !llm.IsOutOfMemory(err)
}

func addEmbeddingTokens(total *int, n int) error {
	if n < 0 || n > math.MaxInt-*total {
		return api.StatusError{StatusCode: http.StatusInternalServerError, ErrorMessage: "invalid embedding token count from runner"}
	}
	*total += n
	return nil
}

type embeddingTruncation struct {
	contextLimit, bos, eos   int
	addBOS, addEOS, truncate bool
}

// Planning and execution must agree on the exact prefix sent to Detokenize.
func (p embeddingTruncation) capacity(tokens []int, limit int) int {
	n := p.contextLimit
	if limit > 0 {
		n = min(n, limit)
	}
	if len(tokens) > 0 && p.addBOS && tokens[0] != p.bos {
		n--
	}
	// Truncation may discard a terminal EOS or expose one earlier.
	if retained := min(len(tokens), n); p.addEOS && retained > 0 && tokens[retained-1] != p.eos {
		n--
	}
	return n
}

// Each active input owns its tokenizer result through a possible retry.
// Reuse only within the request, with the same ordered media payloads.
func embedIndividualInputs(ctx context.Context, inputs []embeddingInput, batcher llm.EmbeddingBatchRunner, policy embeddingTruncation, single func(context.Context, embeddingInput, []int) ([]float32, int, error)) ([][]float32, int, error) {
	if len(inputs) == 1 {
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		vector, count, err := single(ctx, inputs[0], nil)
		if err != nil {
			return nil, 0, err
		}
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		var total int
		if err := addEmbeddingTokens(&total, count); err != nil {
			return nil, 0, err
		}
		return [][]float32{vector}, total, nil
	}
	group, workCtx := errgroup.WithContext(ctx)
	// Like SGLang's dynamic tokenizer, batch pending texts independently
	// of inference capacity. Only combine work already in this request.
	// Eight active rows plus one tokenization window stay within the
	// original 16-row retention bound, without a timer or background queue.
	const window = 8
	if batcher != nil {
		if slots, tokens := batcher.EmbeddingBatchLimits(); slots != 1 || tokens <= 0 {
			batcher = nil
		}
	}
	var stopWorkers context.CancelFunc
	if batcher != nil {
		workCtx, stopWorkers = context.WithCancel(workCtx)
		defer stopWorkers()
		group.SetLimit(window)
	} else {
		group.SetLimit(16)
	}
	vectors := make([][]float32, len(inputs))
	counts := make([]int, len(inputs))
	first := make(map[string]int)
	type mediaKey struct {
		text        string
		attachments [2]uint64 // image and audio, in runner order
	}
	var firstMedia map[mediaKey]int
	var seed maphash.Seed
	// A raw duplicate may be discovered before its source gets folded into
	// an earlier token prefix. Resolve in input order after all workers finish.
	var duplicateOf []int
	reuse := func(from, to int) {
		if duplicateOf == nil {
			duplicateOf = make([]int, len(inputs))
		}
		duplicateOf[to] = from + 1
	}
	submit := func(i int, ids []int) {
		group.Go(func() error {
			if err := workCtx.Err(); err != nil {
				return err
			}
			vec, count, err := single(workCtx, inputs[i], ids)
			if err == nil {
				vectors[i], counts[i] = vec, count
			}
			return err
		})
	}
	var pending [window]int
	var hot embeddingHotPrefixes
	var texts []string
	var textBytes int
	flush := func() error {
		if len(texts) == 0 {
			return nil
		}
		if err := workCtx.Err(); err != nil {
			return err
		}
		var rows [][]int
		if len(texts) > 1 {
			var err error
			rows, err = batcher.TokenizeBatch(workCtx, texts)
			if cause := workCtx.Err(); cause != nil {
				return cause
			}
			switch {
			case errors.Is(err, llm.ErrTokenizationBatchUnsupported), err != nil && retryEmbeddingLimit(err):
				// Old or size-limited endpoints still accept single texts.
				batcher, rows = nil, nil
			case err != nil:
				return err
			case len(rows) != len(texts):
				return fmt.Errorf("invalid tokenization batch length")
			}
		}
		// Only truncated texts go through Detokenize. Equal token IDs do
		// not imply identical raw strings for inputs that fit. Match before
		// handing any rows to workers. Never retain the original arrays.
		if policy.truncate && len(rows) > 1 {
			var prefixes [window][]int
			for j, ids := range rows {
				n := policy.capacity(ids, 0)
				if n <= 0 || len(ids) <= n {
					continue
				}
				prefixes[j] = ids[:n]
				if source, found := hot.lookup(prefixes[j]); found {
					reuse(source, pending[j])
					continue
				}
				for k, prev := range prefixes[:j] {
					if slices.Equal(prev, prefixes[j]) {
						reuse(pending[k], pending[j])
						if pending[len(rows)-1]+1 < len(inputs) {
							hot.admit(prev, pending[k], policy.contextLimit)
						}
						break
					}
				}
			}
		}
		for j := range texts {
			if duplicateOf != nil && duplicateOf[pending[j]] != 0 {
				continue
			}
			var ids []int
			if rows != nil {
				ids = rows[j]
			}
			submit(pending[j], ids)
		}
		clear(texts)
		texts, textBytes = texts[:0], 0
		return nil
	}
	var prepErr error
	for i, item := range inputs {
		if workCtx.Err() != nil {
			break
		}
		if len(item.media) == 0 {
			if previous, found := first[item.text]; found {
				reuse(previous, i)
				continue
			}
			first[item.text] = i
		}
		const windowBytes = 256 << 10
		if len(texts) == window || len(item.text) > windowBytes-textBytes || len(item.media) > 0 {
			if prepErr = flush(); prepErr != nil {
				break
			}
		}
		if len(item.media) > 0 && len(item.media) <= 2 {
			if firstMedia == nil {
				firstMedia = make(map[mediaKey]int)
				seed = maphash.MakeSeed()
			}
			key := mediaKey{text: item.text}
			for j, data := range item.media {
				key.attachments[j] = maphash.Bytes(seed, data)
			}
			// A hash only selects a candidate. Verify every byte and each
			// attachment boundary before reusing the original row.
			if previous, found := firstMedia[key]; found && slices.EqualFunc(inputs[previous].media, item.media, bytes.Equal) {
				reuse(previous, i)
				continue
			}
			firstMedia[key] = i
		}
		if batcher == nil || len(item.media) > 0 || len(item.text) > windowBytes {
			submit(i, nil)
			continue
		}
		pending[len(texts)] = i
		texts = append(texts, item.text)
		textBytes += len(item.text)
	}
	if prepErr == nil {
		prepErr = flush()
	}
	if prepErr != nil && workCtx.Err() == nil {
		// A tokenization error must also unblock a full set of workers.
		// Do not queue cancellation behind an occupied inference slot.
		stopWorkers()
		_ = group.Wait()
		return nil, 0, prepErr
	}
	if err := group.Wait(); err != nil {
		return nil, 0, err
	}
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	var total int
	for i, n := range counts {
		if duplicateOf != nil && duplicateOf[i] != 0 {
			if err := ctx.Err(); err != nil {
				return nil, 0, err
			}
			from := duplicateOf[i] - 1
			vectors[i] = slices.Clone(vectors[from])
			n = counts[from]
			counts[i] = n
		}
		if len(vectors[i]) != len(vectors[0]) {
			return nil, 0, fmt.Errorf("inconsistent embedding dimensions in response")
		}
		if err := addEmbeddingTokens(&total, n); err != nil {
			return nil, 0, err
		}
	}
	return vectors, total, nil
}

type embeddingJob struct {
	text    string
	cost    int
	indices []int
}

func embeddingGroupSize(jobs []embeddingJob, maxItems, maxTokens int) int {
	n := 0
	for n < len(jobs) && n < maxItems && jobs[n].cost <= maxTokens {
		maxTokens -= jobs[n].cost
		n++
	}
	// Let the single-input path handle an oversized row.
	return max(1, n)
}

// After sorting by length, some long inputs can end up alone even though
// they fit alongside a short one. Compare the plans before changing order.
// On a tie keep similar lengths together to minimize padding.
func packEmbeddingJobs(jobs []embeddingJob, maxItems, maxTokens int) []embeddingJob {
	slices.SortStableFunc(jobs, func(a, b embeddingJob) int { return a.cost - b.cost })
	if len(jobs) < 3 || jobs[0].cost == jobs[len(jobs)-1].cost {
		return jobs
	}
	groups, singles := 0, 0
	for rest := jobs; len(rest) > 0; {
		n := embeddingGroupSize(rest, maxItems, maxTokens)
		groups++
		if n == 1 {
			singles++
		}
		rest = rest[n:]
	}
	minGroups := 1 + (len(jobs)-1)/maxItems
	if groups == minGroups || jobs[0].cost > maxTokens-jobs[1].cost {
		return jobs
	}
	// Compare plans without allocating. A single long row plus many tiny
	// ones can fill all slots with half the token budget still available.
	// Also try fitting multiple long rows before filling the remaining gaps.
	best, solo := planEmbeddingJobs(jobs, maxItems, maxTokens, false, nil)
	if best >= groups || solo > singles {
		best, solo = groups, singles
	}
	multi := false
	if maxItems > 2 && best > minGroups && jobs[0].cost <= maxTokens-jobs[1].cost-jobs[2].cost {
		if n, s := planEmbeddingJobs(jobs, maxItems, maxTokens, true, nil); n < best && s <= solo {
			best, solo, multi = n, s, true
		}
	}
	if maxItems > 2 && best > minGroups && tighterEmbeddingGroupsPossible(jobs, maxTokens, best) {
		if packed := packLargestFitting(jobs, maxItems, maxTokens, best, solo); packed != nil {
			return packed
		}
	}
	if best == groups {
		return jobs
	}
	packed := make([]embeddingJob, len(jobs))
	planEmbeddingJobs(jobs, maxItems, maxTokens, multi, packed)
	return packed
}

// A row over half the token budget needs its own group of shorter rows.
// Count capacity without summing possibly overflowing token counts. Skip
// the extra planning pass when either lower bound is already attained.
func tighterEmbeddingGroupsPossible(jobs []embeddingJob, tokens, best int) bool {
	groups, room, long := 0, 0, 0
	for _, job := range jobs {
		if job.cost > tokens/2 {
			long++
		}
		cost := min(tokens, job.cost)
		if cost > room {
			groups++
			room = tokens - (cost - room)
		} else {
			room -= cost
		}
	}
	return max(groups, long) < best
}

// Mixed RAG batches can fit a medium row alongside a large one while
// consuming the shortest rows first leaves a gap. Pick the largest row
// fitting each gap. A predecessor set skips used rows without shifting
// slices or scanning the same gaps on every group. Index zero is empty.
func packLargestFitting(jobs []embeddingJob, slots, tokens, best, solo int) []embeddingJob {
	var small [257]int
	scratch := small[:]
	if size := len(jobs)*2 + 1; size > len(scratch) {
		scratch = make([]int, size)
	}
	prev, order := scratch[:len(jobs)+1], scratch[len(jobs)+1:][:0]
	for i := range prev {
		prev[i] = i
	}
	find := func(i int) int {
		for prev[i] != i {
			prev[i] = prev[prev[i]]
			i = prev[i]
		}
		return i
	}
	for len(order) < len(jobs) {
		best--
		if best <= 0 {
			return nil // ties keep the existing plan
		}
		start, room := len(order), tokens
		for i := find(len(jobs)); i != 0; {
			order = append(order, i-1)
			prev[i] = find(i - 1)
			room -= jobs[i-1].cost
			if len(order)-start == slots || room < jobs[0].cost {
				break
			}
			i = prev[i]
			if i != 0 && jobs[i-1].cost > room {
				i = find(sort.Search(i, func(k int) bool { return jobs[k].cost > room }))
			}
		}
		if len(order)-start == 1 {
			solo--
			if solo < 0 {
				return nil
			}
		}
	}
	packed := make([]embeddingJob, len(jobs))
	for i, j := range order {
		packed[i] = jobs[j]
	}
	return packed
}

// Each group exhausts its slots or cannot fit even the shortest remaining
// row, so replaying the flattened plan yields exactly the same boundaries.
func planEmbeddingJobs(jobs []embeddingJob, items, tokens int, multi bool, out []embeddingJob) (calls, singles int) {
	for left, right := 0, len(jobs); left < right; {
		end := right
		right--
		budget := tokens - jobs[right].cost
		for multi && left < right && end-right < items && jobs[right-1].cost <= budget {
			right--
			budget -= jobs[right].cost
		}
		start := left
		for left < right && end-right+left-start < items && jobs[left].cost <= budget {
			budget -= jobs[left].cost
			left++
		}
		calls++
		if end-right+left-start == 1 {
			singles++
		}
		if out != nil {
			out = out[copy(out, jobs[right:end]):]
			out = out[copy(out, jobs[start:left]):]
		}
	}
	return
}

func prepareEmbeddingBatch(ctx context.Context, runner llm.LlamaServer, inputs []embeddingInput,
	remember func(string, []int), releaseTokens func(), tokens func(string) ([]int, error),
	prepare func(string) (string, bool, error), single func(embeddingInput) ([]float32, int, error), finish func([]float32) ([]float32, error),
) ([][]float32, int, bool, error) {
	batcher, ok := runner.(llm.EmbeddingBatchRunner)
	if !ok || len(inputs) < 2 {
		return nil, 0, false, nil
	}
	maxItems, maxTokens := batcher.EmbeddingBatchLimits()
	if maxItems < 2 || maxTokens <= 0 {
		return nil, 0, false, nil
	}
	defer releaseTokens()
	texts := make([]string, 0, len(inputs))
	// The ordinal follows texts through the tokenization windows. Hash the
	// input only while deduplicating, never again to find its output row.
	positions := make(map[string]int, min(len(inputs), 256))
	first := make([]int, len(inputs))
	var duplicates map[int][]int
	for index, item := range inputs {
		if err := ctx.Err(); err != nil {
			return nil, 0, true, err
		}
		if len(item.media) != 0 {
			return nil, 0, false, nil
		}
		if len(item.text) > 16*1024*1024 {
			return nil, 0, false, nil
		}
		if ordinal, seen := positions[item.text]; seen {
			if duplicates == nil {
				duplicates = make(map[int][]int)
			}
			indices := duplicates[ordinal]
			if indices == nil {
				indices = first[ordinal : ordinal+1 : ordinal+1]
			}
			duplicates[ordinal] = append(indices, index)
		} else {
			ordinal = len(texts)
			first[ordinal] = index
			positions[item.text] = ordinal
			texts = append(texts, item.text)
		}
	}
	jobs := make([]embeddingJob, 0, len(texts))
	var byText map[string]int
	var prefixes []int
	tokenizeRows := 64
	for offset := 0; offset < len(texts); {
		if err := ctx.Err(); err != nil {
			return nil, 0, true, err
		}
		end, size := offset, 0
		for end < len(texts) && end-offset < tokenizeRows && len(texts[end]) <= 16*1024*1024-size {
			size += len(texts[end])
			end++
		}
		part := texts[offset:end]
		result, err := batcher.TokenizeBatch(ctx, part)
		if cause := ctx.Err(); cause != nil {
			return nil, 0, true, cause
		}
		if err != nil {
			// The tokenizer's HTTP body limit can be lower than our raw text
			// window, especially after escaping. Retry only unprocessed rows.
			if len(part) > 1 && retryEmbeddingLimit(err) {
				tokenizeRows = len(part) / 2
				continue
			}
			if errors.Is(err, llm.ErrTokenizationBatchUnsupported) {
				return nil, 0, false, nil
			}
			return nil, 0, true, err
		}
		if len(result) != len(part) {
			return nil, 0, true, fmt.Errorf("invalid tokenization batch length")
		}
		for i, value := range result {
			remember(part[i], value)
		}
		prefixes = prefixes[:0]
		for i, original := range part {
			if err := ctx.Err(); err != nil {
				return nil, 0, true, err
			}
			text, _, err := prepare(original)
			if err != nil {
				return nil, 0, true, err
			}
			ordinal := offset + i
			indices := duplicates[ordinal]
			if len(indices) == 0 {
				// A merged prefix must not overwrite the next input's slot.
				indices = first[ordinal : ordinal+1 : ordinal+1]
			}
			// Original inputs are unique. Only truncation or another
			// transformation can make two prepared strings coincide.
			if byText == nil && text != original {
				byText = make(map[string]int, len(jobs))
				for i := range jobs {
					byText[jobs[i].text] = i
				}
			}
			if byText != nil {
				if existing, found := byText[text]; found {
					jobs[existing].indices = append(jobs[existing].indices, indices...)
					continue
				}
				byText[text] = len(jobs)
			}
			// Avoid hashing the full string again just to retrieve the row
			// we already have. A different prefix needs its own token count.
			cost := len(result[i]) + 2
			if text != original {
				if pos, known := positions[text]; known && pos >= offset && pos < end {
					cost = len(result[pos-offset]) + 2
				} else {
					prefixes = append(prefixes, len(jobs))
				}
			}
			jobs = append(jobs, embeddingJob{text: text, cost: cost, indices: indices})
		}
		// Keep prepared text and exact costs for the global packer, but not all
		// token arrays for a potentially huge indexing request. The single-item
		// fallback accepts already prepared text and only retokenizes on a 413.
		releaseTokens()
		if len(prefixes) != 0 {
			if err := countEmbeddingPrefixes(ctx, batcher, jobs, prefixes, tokens); err != nil {
				return nil, 0, true, err
			}
			releaseTokens()
		}
		offset = end
	}
	jobs = packEmbeddingJobs(jobs, maxItems, maxTokens)
	// All tokenizer calls have returned. Reuse the text window for the
	// final order. Each inference group gets a disjoint, capacity-limited
	// view, including when a rejected group is split into smaller ones.
	for i := range jobs {
		texts[i] = jobs[i].text
	}
	result := make([][]float32, len(inputs))
	total, width := 0, 0
	// Some runners reject pairs or triples even after advertising several
	// slots. Remember only this request's rejected sizes. A cheaper group
	// or a different row count may still fit.
	var rejected [4]int
	for offset := 0; offset < len(jobs); {
		if err := ctx.Err(); err != nil {
			return nil, 0, true, err
		}
		n := embeddingGroupSize(jobs[offset:], maxItems, maxTokens)
		var cost int
		if n == 2 || n == 3 {
			for _, job := range jobs[offset : offset+n] {
				cost += job.cost
			}
			for n > 1 && rejected[n] > 0 && cost >= rejected[n] {
				n--
				cost -= jobs[offset+n].cost
			}
		}
		end := offset + n
		group := jobs[offset:end]
		var vectors [][]float32
		var count int
		var err error
		if len(group) > 1 {
			vectors, count, err = batcher.EmbeddingBatch(ctx, texts[offset:end:end])
		}
		tooLarge := err != nil && retryEmbeddingLimit(err)
		if tooLarge && len(group) >= 4 {
			// The runner can have a lower physical limit than it advertised.
			// Repack from the same offset. Only successful work advances it.
			maxItems = len(group) / 2
			continue
		}
		if tooLarge {
			rejected[n] = cost
			// With more work queued, try a pair immediately. Otherwise a
			// refused triple wastes three single calls before learning that
			// two rows fit. The final group keeps the direct fallback.
			if n == 3 && end < len(jobs) {
				continue
			}
		}
		if len(group) == 1 || tooLarge {
			vectors, count, err = make([][]float32, len(group)), 0, nil
			for i, job := range group {
				if err := ctx.Err(); err != nil {
					return nil, 0, true, err
				}
				var n int
				vectors[i], n, err = single(embeddingInput{text: job.text})
				if err != nil {
					break
				}
				if err := addEmbeddingTokens(&count, n); err != nil {
					return nil, 0, true, err
				}
			}
		}
		if err != nil {
			return nil, 0, true, err
		}
		if len(vectors) != len(group) {
			return nil, 0, true, fmt.Errorf("invalid embedding batch result")
		}
		if err := addEmbeddingTokens(&total, count); err != nil {
			return nil, 0, true, err
		}
		for i, job := range group {
			if err := ctx.Err(); err != nil {
				return nil, 0, true, err
			}
			// The tail of a packed batch may use the single-input path.
			// Check native dimensions before user-requested prefix truncation.
			if offset == 0 && i == 0 {
				width = len(vectors[i])
			} else if len(vectors[i]) != width {
				return nil, 0, true, fmt.Errorf("inconsistent embedding dimensions in response")
			}
			vector, err := finish(vectors[i])
			if err != nil {
				return nil, 0, true, err
			}
			result[job.indices[0]] = vector
			// A large identical-input batch can spend most of its time copying.
			for n, index := range job.indices[1:] {
				if n%64 == 0 && ctx.Err() != nil {
					return nil, 0, true, ctx.Err()
				}
				result[index] = slices.Clone(vector)
			}
		}
		offset = end
	}
	if err := ctx.Err(); err != nil {
		return nil, 0, true, err
	}
	return result, total, true, nil
}

// Detokenizing a prefix can change its exact token count. Recount only
// distinct new texts after releasing the original token window. A runner
// rejecting a combined request can still accept each prefix individually.
func countEmbeddingPrefixes(ctx context.Context, batcher llm.EmbeddingBatchRunner, jobs []embeddingJob, pending []int, single func(string) ([]int, error)) error {
	limit := 64
	for len(pending) > 0 {
		if err := ctx.Err(); err != nil {
			return err
		}
		n, room := 0, 16<<20
		for n < len(pending) && n < limit && len(jobs[pending[n]].text) <= room {
			room -= len(jobs[pending[n]].text)
			n++
		}
		if n > 1 {
			texts := make([]string, n)
			for i, pos := range pending[:n] {
				texts[i] = jobs[pos].text
			}
			rows, err := batcher.TokenizeBatch(ctx, texts)
			if cause := ctx.Err(); cause != nil {
				return cause
			}
			if err == nil {
				if len(rows) != n {
					return fmt.Errorf("invalid prefix tokenization batch length")
				}
				for i, row := range rows {
					jobs[pending[i]].cost = len(row) + 2
				}
				pending = pending[n:]
				continue
			}
			if retryEmbeddingLimit(err) {
				// Prefixes can be numerous. A size refusal does not imply
				// the runner needs a separate request for each prefix.
				limit = n / 2
				continue
			}
			if !errors.Is(err, llm.ErrTokenizationBatchUnsupported) {
				return err
			}
		}
		n = max(n, 1)
		for _, pos := range pending[:n] {
			if err := ctx.Err(); err != nil {
				return err
			}
			row, err := single(jobs[pos].text)
			if err != nil {
				return err
			}
			jobs[pos].cost = len(row) + 2
		}
		pending = pending[n:]
	}
	return ctx.Err()
}
