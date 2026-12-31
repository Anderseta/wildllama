package server

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

type capacityRunner struct {
	mockLlm
	slots, limit, calls, refusals int
	costs                         map[string]int
}

func (r *capacityRunner) EmbeddingBatchLimits() (int, int) { return r.slots, 2048 }

func (r *capacityRunner) TokenizeBatch(_ context.Context, input []string) ([][]int, error) {
	row := make([]int, 2048)
	out := make([][]int, len(input))
	for i, s := range input {
		out[i] = row[:r.costs[s]-2]
	}
	return out, nil
}

func (r *capacityRunner) EmbeddingBatch(_ context.Context, input []string) ([][]float32, int, error) {
	r.calls++
	sum := 0
	for _, s := range input {
		sum += r.costs[s]
	}
	if sum > 2048 || len(input) > r.slots {
		return nil, 0, fmt.Errorf("invalid batch: %d rows, %d tokens", len(input), sum)
	}
	if sum > r.limit {
		r.refusals++
		return nil, 0, api.StatusError{StatusCode: 413, ErrorMessage: "too many tokens"}
	}
	out := make([][]float32, len(input))
	for i, s := range input {
		out[i] = []float32{float32(r.costs[s]), float32(s[0])}
	}
	return out, sum, nil
}

func (r *capacityRunner) run(t testing.TB, inputs []embeddingInput) {
	t.Helper()
	r.calls, r.refusals = 0, 0
	out, n, used, err := prepareEmbeddingBatch(t.Context(), r, inputs,
		func(string, []int) {}, func() {}, nil,
		func(s string) (string, bool, error) { return s, false, nil },
		func(item embeddingInput) ([]float32, int, error) {
			r.calls++
			c := r.costs[item.text]
			return []float32{float32(c), float32(item.text[0])}, c, nil
		}, rawEmbedding)
	if err != nil || !used || len(out) != len(inputs) {
		t.Fatalf("used=%v rows=%d err=%v", used, len(out), err)
	}
	for i, item := range inputs {
		c := r.costs[item.text]
		if !slices.Equal(out[i], []float32{float32(c), float32(item.text[0])}) {
			t.Fatalf("wrong vector at %d: %v", i, out[i])
		}
		n -= c
	}
	if n != 0 {
		t.Fatalf("incorrect token count by %d", n)
	}
}

func capacityInputs(costs []int, slots, limit int) (*capacityRunner, []embeddingInput) {
	r := &capacityRunner{slots: slots, limit: limit, costs: make(map[string]int)}
	in := make([]embeddingInput, 72)
	for i := range in {
		in[i].text = string(rune('!' + i))
		r.costs[in[i].text] = costs[i%len(costs)]
	}
	return r, in
}

func TestEmbeddingCapacity(t *testing.T) {
	// Each 1344-token row pairs exactly with a 704-token row. The 384s
	// then fill five groups. Pairing with the shortest first takes 36.
	mixed, rows := capacityInputs([]int{384, 704, 1344}, 8, 2048)
	mixed.run(t, rows)
	if mixed.calls != 29 || mixed.refusals != 0 {
		t.Fatalf("mixed lengths took %d calls with %d refusals", mixed.calls, mixed.refusals)
	}
	r, inputs := capacityInputs([]int{64, 128, 768}, 8, 2048)
	r.run(t, inputs)
	if r.calls != 12 || r.refusals != 0 {
		t.Fatalf("mixed lengths took %d calls with %d refusals", r.calls, r.refusals)
	}
	for _, tc := range []struct{ slots, limit, calls, failures int }{
		{2, 128, 73, 1}, {3, 128, 74, 2}, {3, 256, 37, 1},
	} {
		r, inputs = capacityInputs([]int{128}, tc.slots, tc.limit)
		r.run(t, inputs)
		if r.calls != tc.calls || r.refusals != tc.failures {
			t.Fatalf("%+v caused %d calls, %d rejected", tc, r.calls, r.refusals)
		}
		// Another request can have different capacity, even on the same runner.
		r.limit = 2048
		r.run(t, inputs)
		if r.calls != len(inputs)/tc.slots || r.refusals != 0 {
			t.Fatal("refusal leaked across requests")
		}
	}
}

func TestEmbeddingCapacityAcrossWindows(t *testing.T) {
	r, unique := capacityInputs([]int{64, 128, 768}, 8, 2048)
	inputs := slices.Insert(slices.Clone(unique), 1, unique[0], unique[0])
	inputs = append(inputs, unique[0], unique[68], unique[68])
	out, total, used, err := prepareEmbeddingBatch(t.Context(), r, inputs,
		func(string, []int) {}, func() {}, nil,
		func(s string) (string, bool, error) { return s, false, nil },
		nil, rawEmbedding)
	if err != nil || !used || len(out) != len(inputs) || total != 24*(64+128+768) || r.calls != 12 {
		t.Fatalf("used=%v rows=%d tokens=%d calls=%d err=%v", used, len(out), total, r.calls, err)
	}
	for i, item := range inputs {
		if !slices.Equal(out[i], []float32{float32(r.costs[item.text]), float32(item.text[0])}) {
			t.Fatalf("wrong or aliased vector at %d: %v", i, out[i])
		}
		out[i][0] = -1
	}
}

func BenchmarkEmbeddingCapacity(b *testing.B) {
	for _, tc := range []struct {
		name         string
		costs        []int
		slots, limit int
	}{
		{"mixed", []int{64, 128, 768}, 8, 2048},
		{"medium-gaps", []int{384, 704, 1344}, 8, 2048},
		{"clamped", []int{128}, 3, 256},
		{"uniform", []int{128}, 8, 2048},
	} {
		b.Run(tc.name, func(b *testing.B) {
			r, inputs := capacityInputs(tc.costs, tc.slots, tc.limit)
			b.ReportAllocs()
			for b.Loop() {
				r.run(b, inputs)
			}
			b.ReportMetric(float64(r.calls), "runner-calls/op")
			b.ReportMetric(float64(r.refusals), "413s/op")
		})
	}
}

type embeddingPrefixRunner struct {
	*capacityRunner
	tokenCalls, singleCounts int
	retryErr                 error
	shortReply               bool
	cancel                   context.CancelFunc
}

func (r *embeddingPrefixRunner) TokenizeBatch(ctx context.Context, texts []string) ([][]int, error) {
	r.tokenCalls++
	if len(texts) > 64 {
		return nil, fmt.Errorf("unexpected token count window")
	}
	if r.tokenCalls == 2 {
		if r.cancel != nil {
			r.cancel()
		}
		if r.shortReply || r.retryErr != nil {
			return nil, r.retryErr
		}
	}
	return r.capacityRunner.TokenizeBatch(ctx, texts)
}

func embeddingPrefixInputs() (*embeddingPrefixRunner, []embeddingInput) {
	r, inputs := capacityInputs([]int{384, 704, 1344}, 8, 2048)
	for i := range inputs {
		inputs[i].text += "-long"
		r.costs[inputs[i].text] = 2048
	}
	return &embeddingPrefixRunner{capacityRunner: r}, inputs
}

func (r *embeddingPrefixRunner) prefixes(ctx context.Context, input []embeddingInput) error {
	r.calls, r.tokenCalls, r.singleCounts = 0, 0, 0
	rows, n, used, err := prepareEmbeddingBatch(ctx, r, input, func(string, []int) {}, func() {},
		func(text string) ([]int, error) {
			r.singleCounts++
			return make([]int, r.costs[text]-2), nil
		}, func(text string) (string, bool, error) {
			return strings.TrimSuffix(text, "-long"), true, nil
		}, func(item embeddingInput) ([]float32, int, error) {
			r.calls++
			cost := r.costs[item.text]
			return []float32{float32(cost), float32(item.text[0])}, cost, nil
		}, rawEmbedding)
	if err != nil {
		return err
	}
	if !used || len(rows) != len(input) {
		return fmt.Errorf("unexpected row count: %d", len(rows))
	}
	for i, item := range input {
		cost := r.costs[strings.TrimSuffix(item.text, "-long")]
		if !slices.Equal(rows[i], []float32{float32(cost), float32(item.text[0])}) {
			return fmt.Errorf("incorrect embedding for row %d", i)
		}
		n -= cost
	}
	if n != 0 {
		return fmt.Errorf("usage mismatch by %d tokens", n)
	}
	return nil
}

func TestEmbeddingPrefixCounts(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
	}{
		{"ok", nil},
		{"legacy", llm.ErrTokenizationBatchUnsupported},
		{"body limit", api.StatusError{StatusCode: 413, ErrorMessage: "text too large"}},
		{"memory", api.StatusError{StatusCode: 413, ErrorMessage: "out of memory"}},
		{"invalid length", nil},
		{"cancel", nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r, input := embeddingPrefixInputs()
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			r.retryErr = tc.err
			r.shortReply = tc.name == "invalid length"
			if tc.name == "cancel" {
				r.cancel = cancel
			}
			err := r.prefixes(ctx, input)
			switch tc.name {
			case "invalid length", "memory", "cancel":
				if err == nil || r.calls != 0 || r.singleCounts != 0 {
					t.Fatalf("inference or fallback after invalid count: %+v, %v", r, err)
				}
			default:
				want, batches := 0, 4
				if tc.name == "body limit" {
					batches = 6 // one rejected window, two accepted halves
				} else if tc.err != nil {
					want = 64
				}
				if err != nil || r.calls != 29 || r.tokenCalls != batches || r.singleCounts != want {
					t.Fatalf("calls=%d token batches=%d singles=%d error=%v", r.calls, r.tokenCalls, r.singleCounts, err)
				}
			}
		})
	}
}

func BenchmarkEmbeddingPrefixCounts(b *testing.B) {
	r, inputs := embeddingPrefixInputs()
	b.ReportAllocs()
	for b.Loop() {
		if err := r.prefixes(b.Context(), inputs); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(r.calls), "runner-calls/op")
	b.ReportMetric(float64(r.tokenCalls+r.singleCounts), "tokenize-calls/op")
}
