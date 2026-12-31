package server

import (
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"slices"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"golang.org/x/sync/errgroup"
)

type embeddingInput struct {
	text  string
	media [][]byte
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

// Each active input owns its tokenizer result through a possible retry.
// Reuse the finished embedding for identical text. Media inputs can carry
// different bytes for the same text and must be processed independently.
func embedIndividualInputs(ctx context.Context, inputs []embeddingInput, single func(context.Context, embeddingInput) ([]float32, int, error)) ([][]float32, int, error) {
	if len(inputs) == 1 {
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		vector, count, err := single(ctx, inputs[0])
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
	group.SetLimit(16)
	vectors := make([][]float32, len(inputs))
	counts := make([]int, len(inputs))
	first := make(map[string]int)
	type duplicate struct{ from, to int }
	var duplicates []duplicate
	for i, item := range inputs {
		if workCtx.Err() != nil {
			break
		}
		if len(item.media) == 0 {
			if previous, found := first[item.text]; found {
				duplicates = append(duplicates, duplicate{previous, i})
				continue
			}
			first[item.text] = i
		}
		group.Go(func() error {
			if err := workCtx.Err(); err != nil {
				return err
			}
			vec, count, err := single(workCtx, item)
			if err == nil {
				vectors[i], counts[i] = vec, count
			}
			return err
		})
	}
	if err := group.Wait(); err != nil {
		return nil, 0, err
	}
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	for _, d := range duplicates {
		if err := ctx.Err(); err != nil {
			return nil, 0, err
		}
		vectors[d.to], counts[d.to] = slices.Clone(vectors[d.from]), counts[d.from]
	}
	var total int
	for i, n := range counts {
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
// they fit alongside a short one. Compare both plans before changing order.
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
	if groups == 1+(len(jobs)-1)/maxItems {
		return jobs
	}
	// Plan without allocating. Only materialize a strictly cheaper order.
	var packed []embeddingJob
	for {
		left, right := 0, len(jobs)
		calls, solo := 0, 0
		for left < right {
			right--
			start := left
			budget := maxTokens - jobs[right].cost
			for left < right && left-start < maxItems-1 && jobs[left].cost <= budget {
				budget -= jobs[left].cost
				left++
			}
			calls++
			if left == start {
				solo++
			}
			if calls >= groups || solo > singles {
				return jobs
			}
			if packed != nil {
				packed = append(packed, jobs[right])
				packed = append(packed, jobs[start:left]...)
			}
		}
		if packed != nil {
			return packed
		}
		packed = make([]embeddingJob, 0, len(jobs))
	}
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
	positions := make(map[string][]int, min(len(inputs), 256))
	first := make([]int, len(inputs))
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
		if indices, seen := positions[item.text]; seen {
			positions[item.text] = append(indices, index)
		} else {
			texts = append(texts, item.text)
			// A duplicate must not overwrite the next input's slot.
			first[index] = index
			positions[item.text] = first[index : index+1 : index+1]
		}
	}
	jobs := make([]embeddingJob, 0, len(texts))
	var byText map[string]int
	for offset := 0; offset < len(texts); {
		if err := ctx.Err(); err != nil {
			return nil, 0, true, err
		}
		end, size := offset, 0
		for end < len(texts) && end-offset < 64 && len(texts[end]) <= 16*1024*1024-size {
			size += len(texts[end])
			end++
		}
		part := texts[offset:end]
		result, err := batcher.TokenizeBatch(ctx, part)
		if err != nil {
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
		for i, original := range part {
			if err := ctx.Err(); err != nil {
				return nil, 0, true, err
			}
			text, _, err := prepare(original)
			if err != nil {
				return nil, 0, true, err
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
					jobs[existing].indices = append(jobs[existing].indices, positions[original]...)
					continue
				}
				byText[text] = len(jobs)
			}
			// Avoid hashing the full string again just to retrieve the row
			// we already have. A different prefix needs its own token count.
			tokenized := result[i]
			if text != original {
				tokenized, err = tokens(text)
				if err != nil {
					return nil, 0, true, err
				}
			}
			jobs = append(jobs, embeddingJob{text: text, cost: len(tokenized) + 2, indices: positions[original]})
		}
		// Keep prepared text and exact costs for the global packer, but not all
		// token arrays for a potentially huge indexing request. The single-item
		// fallback accepts already prepared text and only retokenizes on a 413.
		releaseTokens()
		offset = end
	}
	jobs = packEmbeddingJobs(jobs, maxItems, maxTokens)
	result := make([][]float32, len(inputs))
	total, width := 0, 0
	for offset := 0; offset < len(jobs); {
		if err := ctx.Err(); err != nil {
			return nil, 0, true, err
		}
		end := offset + embeddingGroupSize(jobs[offset:], maxItems, maxTokens)
		group := jobs[offset:end]
		var vectors [][]float32
		var count int
		var err error
		if len(group) > 1 {
			values := make([]string, len(group))
			for i, job := range group {
				values[i] = job.text
			}
			vectors, count, err = batcher.EmbeddingBatch(ctx, values)
		}
		tooLarge := retryEmbeddingLimit(err)
		if tooLarge && len(group) >= 4 {
			// The runner can have a lower physical limit than it advertised.
			// Repack from the same offset. Only successful work advances it.
			maxItems = len(group) / 2
			continue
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
