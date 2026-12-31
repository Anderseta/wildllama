package server

import (
	"bytes"
	"context"
	"encoding/json"
	"log/slog"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync/atomic"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
)

type singlePrefixRunner struct {
	prefixWindowRunner
	decodes, vectors atomic.Int32
}

func (*singlePrefixRunner) EmbeddingBatchLimits() (int, int) { return 1, 4096 }

func (r *singlePrefixRunner) Detokenize(ctx context.Context, ids []int) (string, error) {
	r.decodes.Add(1)
	// The multi-slot fixture has a sequential counter. Keep it local.
	return new(prefixWindowRunner).Detokenize(ctx, ids)
}

func (r *singlePrefixRunner) Embedding(ctx context.Context, text string, media [][]byte) ([]float32, int, error) {
	r.vectors.Add(1)
	return r.prefixWindowRunner.Embedding(ctx, text, media)
}

func TestEmbeddingSinglePrefix(t *testing.T) {
	r := &singlePrefixRunner{}
	r.contextLength = 258
	s := embeddingWindowServer(t, r)
	texts := prefixWindowInputs(16, 2)
	// The raw duplicate points to a row that becomes a duplicate itself.
	texts = slices.Insert(texts, 3, texts[2])
	// Preserve even a single difference at the last retained token.
	texts[7] = texts[7][:255] + "Z" + texts[7][256:]
	for range 2 {
		res := createRequest(t, s.EmbedHandler, api.EmbedRequest{Model: "embedding-window", Input: texts})
		var out api.EmbedResponse
		if res.Code != http.StatusOK || json.Unmarshal(res.Body.Bytes(), &out) != nil || len(out.Embeddings) != len(texts) || out.PromptEvalCount != len(texts)*256 {
			t.Fatalf("unexpected response %d %s", res.Code, res.Body)
		}
		for i, v := range out.Embeddings {
			if len(v) != 2 || math.Abs(float64(v[0]/v[1])-float64(texts[i][128])) > 1e-4 {
				t.Fatalf("row %d: %v", i, v)
			}
		}
	}
	t.Run("reuse", func(t *testing.T) {
		if r.decodes.Load() != 6 || r.vectors.Load() != 6 {
			t.Fatalf("want 3 distinct prefixes per request, got %d decodes and %d vectors", r.decodes.Load(), r.vectors.Load())
		}
	})
	truncate := false
	res := createRequest(t, s.EmbedHandler, api.EmbedRequest{Model: "embedding-window", Input: texts, Truncate: &truncate})
	if res.Code != http.StatusBadRequest {
		t.Fatalf("truncate=false: %d %s", res.Code, res.Body)
	}
}

func TestEmbeddingSingleWindowReuse(t *testing.T) {
	r := &singlePrefixRunner{}
	r.contextLength = 258
	s := embeddingWindowServer(t, r)
	texts := prefixWindowInputs(32, 4)
	// Equal lengths, first, middle and last IDs are insufficient. One
	// difference before the cutoff must still reach the runner.
	texts[9] = texts[9][:200] + "X" + texts[9][201:]
	texts[18] = texts[18][:256] // fits exactly, preserve the raw input
	resp := createRequest(t, s.EmbedHandler, api.EmbedRequest{Model: "embedding-window", Input: texts})
	var out api.EmbedResponse
	if resp.Code != 200 || json.Unmarshal(resp.Body.Bytes(), &out) != nil || len(out.Embeddings) != 32 || out.PromptEvalCount != 32*256 {
		t.Fatalf("response %d %s", resp.Code, resp.Body)
	}
	if r.decodes.Load() != 5 || r.vectors.Load() != 6 {
		t.Fatalf("decodes=%d vectors=%d", r.decodes.Load(), r.vectors.Load())
	}
	for i, v := range out.Embeddings {
		if len(v) != 2 || math.Abs(float64(v[0]/v[1])-float64(texts[i][128])) > 1e-4 {
			t.Fatalf("row %d: %v", i, v)
		}
	}
}

func TestEmbeddingHotPrefixBudget(t *testing.T) {
	var h embeddingHotPrefixes
	ids := make([]int, 4096)
	for i := range 24 {
		ids[1] = i
		h.admit(ids, i, len(ids))
	}
	h.admit(make([]int, 16385), 24, 16385)
	var total int
	for _, entry := range h.entries {
		total += cap(entry.ids)
	}
	if total > 16384 {
		t.Fatalf("retained %d IDs", total)
	}
	ids[1] = 21
	if row, ok := h.lookup(ids); !ok || row != 21 {
		t.Fatalf("stored prefix changed with tokenizer scratch: %d %v", row, ok)
	}
}

func BenchmarkEmbeddingSinglePrefix(b *testing.B) {
	previous := slog.Default()
	slog.SetDefault(slog.New(slog.DiscardHandler))
	b.Cleanup(func() { slog.SetDefault(previous) })
	for _, tc := range []struct {
		name            string
		distinct, limit int
	}{
		{"shared", 1, 258}, {"interleaved", 4, 258}, {"distinct", 64, 258}, {"fits", 64, 512},
	} {
		b.Run(tc.name, func(b *testing.B) {
			r := &singlePrefixRunner{}
			r.contextLength = tc.limit
			s := embeddingWindowServer(b, r)
			data, err := json.Marshal(api.EmbedRequest{Model: "embedding-window", Input: prefixWindowInputs(64, tc.distinct)})
			if err != nil {
				b.Fatal(err)
			}
			router := gin.New()
			router.POST("/api/embed", s.EmbedHandler)
			b.ReportAllocs()
			for b.Loop() {
				w := httptest.NewRecorder()
				router.ServeHTTP(w, httptest.NewRequest("POST", "/api/embed", bytes.NewReader(data)))
				if w.Code != http.StatusOK {
					b.Fatalf("response %d %s", w.Code, w.Body)
				}
			}
			b.ReportMetric(float64(r.decodes.Load())/float64(b.N), "detokenize/op")
			b.ReportMetric(float64(r.vectors.Load())/float64(b.N), "runner-calls/op")
		})
	}
}
