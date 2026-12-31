package server

import (
	"context"
	"errors"
	"slices"
	"testing"

	"github.com/ollama/ollama/api"
)

type tokenWindowRunner struct {
	*capacityRunner
	limit    int
	attempts []int
	accepted []string
	err      error
	cancel   context.CancelFunc
}

func (r *tokenWindowRunner) TokenizeBatch(ctx context.Context, input []string) ([][]int, error) {
	r.attempts = append(r.attempts, len(input))
	if len(input) > r.limit {
		if r.cancel != nil {
			r.cancel()
		}
		return nil, r.err
	}
	r.accepted = append(r.accepted, input...)
	return r.capacityRunner.TokenizeBatch(ctx, input)
}

func TestEmbeddingTokenWindowRecovery(t *testing.T) {
	for _, tc := range []struct {
		name     string
		limit    int
		message  string
		attempts []int
	}{
		{"smaller", 16, "request body too large", []int{64, 32, 16, 16, 16, 16, 8}},
		{"one", 0, "too long", []int{64, 32, 16, 8, 4, 2, 1}},
		{"memory", 1, "CUDA error: out of memory", []int{64}},
		{"cancel", 1, "too long", []int{64}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			base, inputs := capacityInputs([]int{64, 128, 768}, 8, 2048)
			r := &tokenWindowRunner{capacityRunner: base, limit: tc.limit, err: api.StatusError{StatusCode: 413, ErrorMessage: tc.message}}
			if tc.name == "cancel" {
				r.cancel = cancel
			}
			inputs = append(inputs, inputs[3])
			rows, total, used, err := prepareEmbeddingBatch(ctx, r, inputs, func(string, []int) {}, func() {}, nil,
				func(s string) (string, bool, error) { return s, false, nil }, nil, rawEmbedding)
			if !used || !slices.Equal(r.attempts, tc.attempts) {
				t.Fatalf("used=%v attempts=%v error=%v", used, r.attempts, err)
			}
			if tc.name != "smaller" {
				if err == nil || r.calls != 0 || len(rows) != 0 || total != 0 || (tc.name == "cancel" && !errors.Is(err, context.Canceled)) {
					t.Fatalf("terminal error=%v calls=%d", err, r.calls)
				}
				return
			}
			if err != nil || len(rows) != len(inputs) || total != 24*(64+128+768) || len(r.accepted) != 72 {
				t.Fatalf("rows=%d tokens=%d err=%v", len(rows), total, err)
			}
			for i, item := range inputs {
				if (i < 72 && r.accepted[i] != item.text) || !slices.Equal(rows[i], []float32{float32(r.costs[item.text]), float32(item.text[0])}) {
					t.Fatalf("wrong tokenization or embedding row %d", i)
				}
			}
		})
	}
}

func BenchmarkEmbeddingPrefixRefusal(b *testing.B) {
	r, inputs := embeddingPrefixInputs()
	r.retryErr = api.StatusError{StatusCode: 413, ErrorMessage: "request body too large"}
	b.ReportAllocs()
	for b.Loop() {
		if err := r.prefixes(b.Context(), inputs); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(r.tokenCalls+r.singleCounts), "tokenize-calls/op")
	b.ReportMetric(float64(r.calls), "runner-calls/op")
}
