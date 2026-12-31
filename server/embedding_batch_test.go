package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
)

type blockingWindowFixture struct {
	oneSlotTokenizer
	started chan struct{}
}

func (r *blockingWindowFixture) TokenizeBatch(ctx context.Context, texts []string) ([][]int, error) {
	if r.batches.Load() == 0 {
		return r.oneSlotTokenizer.TokenizeBatch(ctx, texts)
	}
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-r.started:
		return nil, api.StatusError{StatusCode: 413, ErrorMessage: "out of memory"}
	}
}

func TestEmbeddingSingleSlotErrorStopsWorkers(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	r := &blockingWindowFixture{started: make(chan struct{}, 1)}
	inputs := make([]embeddingInput, 16)
	for i := range inputs {
		inputs[i].text = fmt.Sprint(i)
	}
	vec, n, err := embedIndividualInputs(ctx, inputs, r, embeddingTruncation{}, func(ctx context.Context, _ embeddingInput, ids []int) ([]float32, int, error) {
		if len(ids) != 1 {
			return nil, 0, errors.New("unexpected individual fallback")
		}
		select {
		case r.started <- struct{}{}:
		default:
		}
		<-ctx.Done()
		return nil, 0, ctx.Err()
	})
	var status api.StatusError
	if !errors.As(err, &status) || status.ErrorMessage != "out of memory" || vec != nil || n != 0 || ctx.Err() != nil {
		t.Fatalf("got vectors=%v count=%d err=%v ctx=%v", vec, n, err, ctx.Err())
	}
}

func TestEmbeddingSingleSlotRetainedTokens(t *testing.T) {
	// This tokenizer assigns identical IDs to any texts of equal length.
	// Only the truncated ones will actually be sent as identical text.
	inputs := []embeddingInput{{text: "a b"}, {text: "c d"}, {text: "e f g"}, {text: "h i j"}, {text: "h i j"}}
	var calls atomic.Int32
	rows, total, err := embedIndividualInputs(t.Context(), inputs, &oneSlotTokenizer{}, embeddingTruncation{contextLimit: 2, truncate: true},
		func(_ context.Context, item embeddingInput, ids []int) ([]float32, int, error) {
			calls.Add(1)
			if len(ids) > 2 {
				return []float32{42}, 2, nil
			}
			return []float32{float32(item.text[0])}, len(ids), nil
		})
	if err != nil || calls.Load() != 3 || total != 10 || len(rows) != 5 || rows[0][0] != 'a' || rows[1][0] != 'c' {
		t.Fatalf("rows=%v count=%d calls=%d err=%v", rows, total, calls.Load(), err)
	}
	for i, v := range rows[2:] {
		if len(v) != 1 || v[0] != 42 {
			t.Fatalf("row %d shared storage or lost its source: %v", i+2, v)
		}
		v[0]++
	}
}

func TestEmbeddingSingleSlotBypassesMediaAndLargeInputs(t *testing.T) {
	r := &oneSlotTokenizer{}
	inputs := []embeddingInput{{text: "alpha"}, {text: "beta"}, {text: "beta", media: [][]byte{{1}}}, {text: strings.Repeat("a", 256<<10+1)}, {text: "gamma"}, {text: "delta"}, {text: "alpha"}}
	rows, n, err := embedIndividualInputs(t.Context(), inputs, r, embeddingTruncation{}, func(_ context.Context, item embeddingInput, ids []int) ([]float32, int, error) {
		individual := len(item.media) > 0 || len(item.text) > 256<<10
		if (ids == nil) != individual {
			return nil, 0, fmt.Errorf("wrong tokenization path for %d bytes, media=%d", len(item.text), len(item.media))
		}
		return []float32{float32(len(item.media))}, 1, nil
	})
	if err != nil || n != len(inputs) || r.batches.Load() != 2 || rows[2][0] != 1 || rows[1][0] != 0 {
		t.Fatalf("rows=%v count=%d batches=%d err=%v", rows, n, r.batches.Load(), err)
	}
}

type batchFixture struct {
	mockLlm
	groups [][]string
	fail   bool
}

func (f *batchFixture) EmbeddingBatchLimits() (int, int) { return 3, 12 }
func (f *batchFixture) TokenizeBatch(ctx context.Context, inputs []string) ([][]int, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	result := make([][]int, len(inputs))
	for i, value := range inputs {
		result[i] = make([]int, len(strings.Fields(value)))
	}
	return result, nil
}
func (f *batchFixture) EmbeddingBatch(ctx context.Context, inputs []string) ([][]float32, int, error) {
	f.groups = append(f.groups, inputs)
	if err := ctx.Err(); err != nil {
		return nil, 0, err
	}
	if f.fail {
		return nil, 0, api.StatusError{StatusCode: 413, ErrorMessage: "too large"}
	}
	result := make([][]float32, len(inputs))
	for i, value := range inputs {
		result[i] = []float32{float32(len(value)), 1}
	}
	return result, len(inputs), nil
}
func TestEmbeddingBatchGroupingDedupAndFallback(t *testing.T) {
	for _, fail := range []bool{false, true} {
		fixture := &batchFixture{fail: fail}
		cache := map[string][]int{}
		singles := 0
		inputs := []embeddingInput{{text: "one two"}, {text: "short"}, {text: "one two"}, {text: "three four five"}}
		result, _, used, err := prepareEmbeddingBatch(t.Context(), fixture, inputs,
			func(text string, tokens []int) { cache[text] = tokens },
			func() { clear(cache) },
			func(text string) ([]int, error) { return cache[text], nil },
			func(text string) (string, bool, error) { return text, false, nil },
			func(item embeddingInput) ([]float32, int, error) {
				singles++
				return []float32{float32(len(item.text)), 1}, 1, nil
			}, rawEmbedding)
		if err != nil || !used || len(result) != len(inputs) {
			t.Fatalf("batch result: %v %v", used, err)
		}
		if len(fixture.groups) != 1 {
			t.Fatalf("expected one native batch, got %d", len(fixture.groups))
		}
		if fail && singles != 3 {
			t.Fatalf("fallback should process only unique inputs: %d", singles)
		}
		for i, item := range inputs {
			if result[i][0] != float32(len(item.text)) {
				t.Fatal("order changed")
			}
		}
		result[0][0] = -1
		if result[2][0] < 0 {
			t.Fatal("duplicate outputs alias each other")
		}
	}
}

func rawEmbedding(v []float32) ([]float32, error) { return v, nil }

// Two 6-token rows and two 4-token rows fit two ten-token batches.
// The fixture tokenizer counts words and the packer reserves BOS/EOS.
type mixedSizeEmbeddingRunner struct{ batchFixture }

func (*mixedSizeEmbeddingRunner) EmbeddingBatchLimits() (int, int) { return 4, 10 }

func runMixedEmbeddingBatch(t testing.TB, f *mixedSizeEmbeddingRunner, inputs []embeddingInput) int {
	t.Helper()
	cache := make(map[string][]int)
	singles := 0
	result, count, used, err := prepareEmbeddingBatch(t.Context(), f, inputs,
		func(text string, tokens []int) { cache[text] = tokens }, func() { clear(cache) },
		func(text string) ([]int, error) { return cache[text], nil },
		func(text string) (string, bool, error) { return text, false, nil },
		func(item embeddingInput) ([]float32, int, error) {
			singles++
			return []float32{float32(len(item.text)), 1}, 1, nil
		}, rawEmbedding)
	if err != nil || !used || count != len(inputs) || len(result) != len(inputs) {
		t.Fatalf("count=%d used=%v err=%v", count, used, err)
	}
	for i, v := range result {
		if v[0] != float32(len(inputs[i].text)) {
			t.Fatal("embedding order changed")
		}
	}
	return singles + len(f.groups)
}

func TestEmbeddingMixedLengths(t *testing.T) {
	f := &mixedSizeEmbeddingRunner{}
	inputs := []embeddingInput{{text: "one two three four"}, {text: "ab cd"}, {text: "a b"}, {text: "f g h i"}}
	if calls := runMixedEmbeddingBatch(t, f, inputs); calls != 2 || len(f.groups) != 2 {
		t.Fatalf("want two native batches, got %d calls, %v", calls, f.groups)
	}
}

func TestEmbeddingPackingUsesPreparedCosts(t *testing.T) {
	f := &mixedSizeEmbeddingRunner{}
	inputs := []embeddingInput{{text: "a b"}, {text: "c d"}, {text: "e f g h i"}, {text: "e f g h"}, {text: "j k l m"}}
	cost := func(text string) ([]int, error) {
		t.Fatalf("retokenized %q despite having its exact row in this window", text)
		return nil, nil
	}
	prepare := func(text string) (string, bool, error) {
		prefix, changed := strings.CutSuffix(text, " i")
		return prefix, changed, nil
	}
	rows, count, used, err := prepareEmbeddingBatch(t.Context(), f, inputs,
		func(string, []int) {}, func() {}, cost, prepare,
		func(embeddingInput) ([]float32, int, error) { return nil, 0, errors.New("unexpected single") }, rawEmbedding)
	if err != nil || !used || count != 4 || len(rows) != 5 || len(f.groups) != 2 {
		t.Fatalf("used=%v count=%d groups=%v err=%v", used, count, f.groups, err)
	}
	rows[2][0] = 0
	if rows[3][0] != 7 {
		t.Fatal("truncated row overwrote another output")
	}
}

func TestEmbeddingPackingLimits(t *testing.T) {
	count := func(jobs []embeddingJob, items, budget int) (calls, solo int) {
		for len(jobs) > 0 {
			n := embeddingGroupSize(jobs, items, budget)
			sum := 0
			for _, j := range jobs[:n] {
				sum += j.cost
			}
			if n > items || n > 1 && sum > budget {
				t.Fatalf("invalid group: %v, limits %d, %d", jobs[:n], items, budget)
			}
			calls++
			if n == 1 {
				solo++
			}
			jobs = jobs[n:]
		}
		return
	}
	for items := 2; items <= 8; items++ {
		for budget := 1; budget <= 48; budget++ {
			for n := 0; n <= 32; n++ {
				jobs := make([]embeddingJob, n)
				for i := range jobs {
					jobs[i] = embeddingJob{cost: 2 + i*17%23, indices: []int{i}}
				}
				packed := packEmbeddingJobs(jobs, items, budget)
				before, singleBefore := count(jobs, items, budget) // sorted in-place
				after, singleAfter := count(packed, items, budget)
				if len(packed) != n || after > before || singleAfter > singleBefore {
					t.Fatalf("packing regression for %d rows, limits %d, %d", n, items, budget)
				}
				seen := make([]bool, n)
				for i, job := range packed {
					id := job.indices[0]
					if seen[id] || after == before && id != jobs[i].indices[0] {
						t.Fatal("duplicate row or reordered tie")
					}
					seen[id] = true
				}
			}
		}
	}
}

func BenchmarkEmbeddingMixedLengths(b *testing.B) {
	inputs := make([]embeddingInput, 256)
	for i := range inputs {
		inputs[i].text = fmt.Sprintf("doc%d %s", i, strings.Repeat("word ", 1+2*(i%2)))
	}
	b.ReportAllocs()
	var calls int
	for b.Loop() {
		calls = runMixedEmbeddingBatch(b, &mixedSizeEmbeddingRunner{}, inputs)
	}
	b.ReportMetric(float64(calls), "inference-calls/op")
}

type invalidUsageBatch struct {
	batchFixture
	count int
}

func (f *invalidUsageBatch) EmbeddingBatch(ctx context.Context, inputs []string) ([][]float32, int, error) {
	vecs, _, err := f.batchFixture.EmbeddingBatch(ctx, inputs)
	return vecs, f.count, err
}

func TestEmbeddingBatchRejectsInvalidUsage(t *testing.T) {
	for _, fallback := range []bool{false, true} {
		for _, count := range []int{-1, math.MaxInt} {
			f := &invalidUsageBatch{batchFixture: batchFixture{fail: fallback}, count: count}
			// First group has three items. The tail either overflows an
			// accepted native count, or the fallback overflows inside the group.
			input := []embeddingInput{{text: "a"}, {text: "b"}, {text: "c"}, {text: "d"}}
			result, _, used, err := prepareEmbeddingBatch(t.Context(), f, input,
				func(string, []int) {}, func() {},
				func(string) ([]int, error) { return []int{1}, nil },
				func(text string) (string, bool, error) { return text, false, nil },
				func(embeddingInput) ([]float32, int, error) { return []float32{1, 2}, count, nil }, rawEmbedding)
			var status api.StatusError
			if !used || result != nil || !errors.As(err, &status) || status.StatusCode != 500 {
				t.Errorf("fallback=%t count=%d vectors=%v err=%v", fallback, count, result, err)
			}
		}
	}
}

type limitedEmbeddingBatch struct {
	batchFixture
	attempts []int
}

func (*limitedEmbeddingBatch) EmbeddingBatchLimits() (int, int) { return 16, 2048 }
func (f *limitedEmbeddingBatch) EmbeddingBatch(ctx context.Context, inputs []string) ([][]float32, int, error) {
	f.attempts = append(f.attempts, len(inputs))
	if len(inputs) > 4 {
		return nil, 0, api.StatusError{StatusCode: 413}
	}
	return f.batchFixture.EmbeddingBatch(ctx, inputs)
}

func TestEmbeddingBatchAdaptsToPhysicalLimit(t *testing.T) {
	f := &limitedEmbeddingBatch{}
	cache := make(map[string][]int)
	inputs := make([]embeddingInput, 64)
	for i := range inputs {
		inputs[i].text = fmt.Sprintf("%d%s", i, strings.Repeat("x", i))
	}
	inputs = append(inputs, inputs[7])
	singles := 0
	result, count, used, err := prepareEmbeddingBatch(t.Context(), f, inputs,
		func(text string, tokens []int) { cache[text] = tokens }, func() { clear(cache) },
		func(text string) ([]int, error) { return cache[text], nil },
		func(text string) (string, bool, error) { return text, false, nil },
		func(item embeddingInput) ([]float32, int, error) {
			singles++
			return []float32{float32(len(item.text)), 1}, 1, nil
		}, rawEmbedding)
	if err != nil || !used || count != 64 || len(result) != len(inputs) {
		t.Fatalf("count=%d, vectors=%d, used=%v, err=%v", count, len(result), used, err)
	}
	for i, item := range inputs {
		if result[i][0] != float32(len(item.text)) {
			t.Fatalf("wrong vector at %d", i)
		}
	}
	t.Logf("%d native calls for 64 unique inputs (%d batch, %d individual)", len(f.attempts)+singles, len(f.attempts), singles)
	if len(f.attempts) != 18 || !slices.Equal(f.attempts[:2], []int{16, 8}) || singles != 0 {
		t.Fatalf("batch sizes=%v, singles=%d", f.attempts, singles)
	}
}

func TestEmbeddingMediaOrder(t *testing.T) {
	item := map[string]any{"audio": "YQ==", "text": "both", "image": "aQ=="}
	for range 64 {
		got, err := parseEmbeddingItem(item)
		if err != nil || got.text != "both" || len(got.media) != 2 || string(got.media[0]) != "i" || string(got.media[1]) != "a" {
			t.Fatalf("unexpected runner input %+v, err=%v", got, err)
		}
	}
}

func TestIndividualEmbeddingReuseExcludesMedia(t *testing.T) {
	input := []embeddingInput{{text: "same"}, {text: "same", media: [][]byte{{2}}}, {text: "same"}, {text: "same", media: [][]byte{{4}}}}
	vectors, count, err := embedIndividualInputs(t.Context(), input, nil, embeddingTruncation{}, func(_ context.Context, item embeddingInput, _ []int) ([]float32, int, error) {
		val := 1
		if len(item.media) != 0 {
			val = int(item.media[0][0])
		}
		return []float32{float32(val)}, val, nil
	})
	if err != nil || count != 8 || len(vectors) != 4 {
		t.Fatalf("vectors=%v count=%d err=%v", vectors, count, err)
	}
	vectors[0][0] = 9
	if vectors[1][0] != 2 || vectors[2][0] != 1 || vectors[3][0] != 4 {
		t.Fatalf("media order or independence changed: %v", vectors)
	}
}

func TestIndividualEmbeddingMediaIdentity(t *testing.T) {
	input := []embeddingInput{
		{text: "a", media: [][]byte{{1, 2}, {3}}},
		{text: "a", media: [][]byte{{1}, {2, 3}}},
		{text: "a", media: [][]byte{{3}, {1, 2}}},
		{text: "b", media: [][]byte{{1, 2}, {3}}},
		{text: "a", media: [][]byte{{1, 2}, {4}}},
		{text: "a", media: [][]byte{{1, 2}, {3}}},
		{text: "a", media: [][]byte{{1, 2}}},
		{text: "a", media: [][]byte{{1, 2}}},
		{text: "a"},
	}
	var calls atomic.Int32
	rows, n, err := embedIndividualInputs(t.Context(), input, nil, embeddingTruncation{}, func(_ context.Context, item embeddingInput, _ []int) ([]float32, int, error) {
		calls.Add(1)
		v := int(item.text[0] - 'a')
		for _, data := range item.media {
			v = v*10 + int(data[0])
		}
		return []float32{float32(v)}, v, nil
	})
	want := []float32{13, 12, 31, 113, 14, 13, 1, 1, 0}
	if err != nil || len(rows) != len(want) || n != 198 {
		t.Fatalf("rows=%v n=%d err=%v", rows, n, err)
	}
	for i, v := range want {
		if rows[i][0] != v {
			t.Fatalf("row %d got %v want %v", i, rows[i], v)
		}
		rows[i][0] = -1 // Duplicates must have independent output storage.
	}
	if calls.Load() != 7 {
		t.Fatalf("runner calls = %d, want 7 distinct inputs", calls.Load())
	}
}

// Include the JSON encoding of media sent to the runner, with no inference.
func BenchmarkEmbeddingMediaReuse(b *testing.B) {
	for _, distinct := range []int{1, 4, 16} {
		b.Run(fmt.Sprintf("distinct%d", distinct), func(b *testing.B) {
			input := make([]embeddingInput, 16)
			for i := range input {
				data := make([]byte, 32<<10)
				data[len(data)-1] = byte(i % distinct)
				input[i] = embeddingInput{text: "document", media: [][]byte{data}}
			}
			var calls atomic.Int64
			single := func(_ context.Context, item embeddingInput, _ []int) ([]float32, int, error) {
				calls.Add(1)
				buf, err := json.Marshal(item.media)
				return []float32{float32(len(buf))}, 1, err
			}
			b.ReportAllocs()
			for b.Loop() {
				rows, n, err := embedIndividualInputs(b.Context(), input, nil, embeddingTruncation{}, single)
				if err != nil || n != len(input) || len(rows) != n {
					b.Fatalf("rows=%d n=%d err=%v", len(rows), n, err)
				}
			}
			b.ReportMetric(float64(calls.Load())/float64(b.N), "runner-calls/op")
		})
	}
}

func TestFinalizeEmbeddingBatchOncePerPreparedText(t *testing.T) {
	f := &embeddingRetentionFixture{cache: make(map[string][]int)}
	input := []embeddingInput{{text: "long"}, {text: "other"}, {text: "trimmed"}, {text: "long"}}
	prepare := func(s string) (string, bool, error) {
		if s == "trimmed" {
			return "long", true, nil
		}
		return s, false, nil
	}
	calls := 0
	finish := func(vector []float32) ([]float32, error) {
		calls++
		return finalizeEmbedding(vector, 128, []int{128, 768})
	}
	got, count, used, err := prepareEmbeddingBatch(t.Context(), f, input, f.remember, f.clear, f.tokens, prepare, f.single, finish)
	if err != nil || !used || calls != 2 || count != 2048 || len(got) != 4 {
		t.Fatalf("count=%d calls=%d used=%v err=%v", count, calls, used, err)
	}
	for _, v := range got {
		if len(v) != 128 || v[0] != 1 {
			t.Fatalf("unexpected vector of length %d", len(v))
		}
	}
	got[0][0] = 0
	if got[2][0] != 1 || got[3][0] != 1 {
		t.Fatal("repeated outputs share storage")
	}
}
func TestFinalizeEmbeddingPreservesNormalization(t *testing.T) {
	input := []float32{.25, -8.3, 1.8, 4.2}
	first, _ := normalize(slices.Clone(input))
	want, _ := normalize(first[:2])
	got, err := finalizeEmbedding(slices.Clone(input), 2, []int{2, 4})
	if err != nil || !slices.Equal(got, want) {
		t.Fatal(got, want, err)
	}
	for _, dim := range []int{3, 5} {
		if _, err := finalizeEmbedding(slices.Clone(input), dim, []int{2, 4}); err == nil {
			t.Fatal("accepted dimension", dim)
		}
	}
	if _, err := finalizeEmbedding([]float32{1, 2, float32(math.Inf(1))}, 2, nil); err == nil {
		t.Fatal("accepted nonfinite suffix")
	}
	f := &embeddingRetentionFixture{cache: make(map[string][]int)}
	fail := errors.New("invalid output")
	_, _, _, err = prepareEmbeddingBatch(t.Context(), f, []embeddingInput{{text: "a"}, {text: "a"}}, f.remember, f.clear, f.tokens, f.prepare, f.single, func([]float32) ([]float32, error) { return nil, fail })
	if !errors.Is(err, fail) {
		t.Fatal(err)
	}
}

func TestFinalizeEmbeddingPrefixStorageAndBits(t *testing.T) {
	for _, scale := range []float32{0, 1e-30, 1, 1e19} {
		input := make([]float32, 1024)
		for i := range input {
			input[i] = float32(i%39-17) * scale
		}
		for _, width := range []int{1, 17, 128, 512, 513, 1023, 1024} {
			full, err := normalize(slices.Clone(input))
			if err != nil {
				t.Fatal(err)
			}
			want := full
			if width < len(input) {
				want, err = normalize(full[:width])
				if err != nil {
					t.Fatal(err)
				}
			}
			source := slices.Clone(input)
			got, err := finalizeEmbedding(source, width, nil)
			if err != nil || len(got) != width {
				t.Fatalf("width %d: length %d, err %v", width, len(got), err)
			}
			for i := range want {
				if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
					t.Fatalf("scale %g, width %d: element %d differs", scale, width, i)
				}
			}
			if (&got[0] != &source[0]) != (width <= len(input)/2) {
				t.Fatalf("unexpected storage for width %d", width)
			}
			if width < len(input) && cap(got) != width {
				t.Fatalf("prefix of width %d exposed capacity %d", width, cap(got))
			}
		}
	}
}

func TestEmbeddingBatchRejectsLateCompletionAfterCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	f := &embeddingRetentionFixture{cache: make(map[string][]int)}
	input := []embeddingInput{{text: "one"}, {text: "two"}}
	finished := 0
	rows, count, used, err := prepareEmbeddingBatch(ctx, f, input, f.remember, f.clear, f.tokens, f.prepare, f.single,
		func(v []float32) ([]float32, error) {
			finished++
			if finished == len(input) {
				cancel()
			}
			return v, nil
		})
	if !used || !errors.Is(err, context.Canceled) || count != 0 || rows != nil {
		t.Fatalf("unexpected batch after cancellation: rows=%d count=%d err=%v", len(rows), count, err)
	}
}

func TestIndividualEmbeddingIgnoresLateCompletionAfterCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	rows, count, err := embedIndividualInputs(ctx, []embeddingInput{{text: "one"}}, nil, embeddingTruncation{}, func(context.Context, embeddingInput, []int) ([]float32, int, error) {
		cancel()
		return []float32{1}, 1, nil
	})
	if !errors.Is(err, context.Canceled) || count != 0 || rows != nil {
		t.Fatalf("unexpected result after cancellation: %v, %d, %v", rows, count, err)
	}
}

func TestEmbeddingDimensionsMustMatchAcrossGroups(t *testing.T) {
	f := &batchFixture{}
	cache := map[string][]int{}
	input := []embeddingInput{{text: "one"}, {text: "two"}, {text: "three"}, {text: "four"}}
	// The runner returns two dimensions for the first three inputs. The
	// single-item tail reports only one, even though both calls succeeded.
	single := func(item embeddingInput) ([]float32, int, error) { return []float32{1}, 1, nil }
	rows, n, used, err := prepareEmbeddingBatch(t.Context(), f, input,
		func(text string, tokens []int) { cache[text] = tokens }, func() { clear(cache) },
		func(text string) ([]int, error) { return cache[text], nil },
		func(text string) (string, bool, error) { return text, false, nil }, single, rawEmbedding)
	if !used || err == nil || n != 0 || rows != nil {
		t.Errorf("batch rows=%v count=%d used=%v err=%v", rows, n, used, err)
	}
	rows, n, err = embedIndividualInputs(t.Context(), input, nil, embeddingTruncation{}, func(_ context.Context, item embeddingInput, _ []int) ([]float32, int, error) {
		if item.text == "four" {
			return single(item)
		}
		return []float32{1, 2}, 1, nil
	})
	if err == nil || n != 0 || rows != nil {
		t.Errorf("individual rows=%v count=%d err=%v", rows, n, err)
	}
}
