package server

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
)

// One token per ASCII byte. Inputs have a distinct suffix beyond the
// 256-token cutoff and differ within it only at position 128.
type prefixWindowRunner struct {
	mockLlm
	calls int
}

func (*prefixWindowRunner) EmbeddingBatchLimits() (int, int) { return 8, 4096 }

func (r *prefixWindowRunner) TokenizeBatch(ctx context.Context, texts []string) ([][]int, error) {
	rows := make([][]int, len(texts))
	for i, text := range texts {
		rows[i] = make([]int, len(text))
		for j := range text {
			rows[i][j] = int(text[j])
		}
	}
	return rows, ctx.Err()
}

func (r *prefixWindowRunner) Tokenize(ctx context.Context, text string) ([]int, error) {
	rows, err := r.TokenizeBatch(ctx, []string{text})
	return rows[0], err
}

// Include the JSON token transfer to the mock detokenizer in-process.
func (r *prefixWindowRunner) Detokenize(ctx context.Context, ids []int) (string, error) {
	r.calls++
	body, err := json.Marshal(ids)
	if err != nil {
		return "", err
	}
	var tokens []int
	if err := json.Unmarshal(body, &tokens); err != nil {
		return "", err
	}
	out := make([]byte, len(tokens))
	for i, id := range tokens {
		out[i] = byte(id)
	}
	return string(out), ctx.Err()
}

func (r *prefixWindowRunner) EmbeddingBatch(ctx context.Context, texts []string) ([][]float32, int, error) {
	out := make([][]float32, len(texts))
	var count int
	for i, text := range texts {
		out[i] = []float32{float32(text[128]), 1}
		count += len(text)
	}
	return out, count, ctx.Err()
}

func (r *prefixWindowRunner) Embedding(ctx context.Context, text string, _ [][]byte) ([]float32, int, error) {
	rows, count, err := r.EmbeddingBatch(ctx, []string{text})
	return rows[0], count, err
}

func prefixWindowInputs(n, distinct int) []string {
	texts := make([]string, n)
	for i := range texts {
		texts[i] = fmt.Sprintf("%s%c%s%03d", strings.Repeat("a", 128), '!'+i%distinct, strings.Repeat("b", 127), i)
	}
	return texts
}

func TestEmbeddingPrefixWindow(t *testing.T) {
	r := &prefixWindowRunner{mockLlm: mockLlm{contextLength: 258}} // Reserve BOS and EOS.
	s := embeddingWindowServer(t, r)
	// Cross the 64-row tokenization boundary, then repeat the request.
	texts := prefixWindowInputs(70, 3)
	for range 2 {
		res := createRequest(t, s.EmbedHandler, api.EmbedRequest{Model: "embedding-window", Input: texts})
		var out api.EmbedResponse
		if res.Code != http.StatusOK || json.Unmarshal(res.Body.Bytes(), &out) != nil || len(out.Embeddings) != len(texts) || out.PromptEvalCount != 3*256 {
			t.Fatalf("unexpected response %d %s", res.Code, res.Body)
		}
		for i, v := range out.Embeddings {
			if len(v) != 2 || math.Abs(float64(v[0]/v[1])-float64(texts[i][128])) > 1e-4 {
				t.Fatalf("row %d: %v", i, v)
			}
		}
	}
	t.Run("reuse", func(t *testing.T) {
		if r.calls != 2*2*3 {
			t.Fatalf("got %d detokenizations, want three in each of four windows", r.calls)
		}
	})
}

func TestEmbeddingWidePrefixWindow(t *testing.T) {
	r := &prefixWindowRunner{mockLlm: mockLlm{contextLength: 258}}
	s := embeddingWindowServer(t, r)
	texts := prefixWindowInputs(64, 12)
	texts[32] = texts[32][:99] + "X" + texts[32][100:]
	res := createRequest(t, s.EmbedHandler, api.EmbedRequest{Model: "embedding-window", Input: texts})
	var out api.EmbedResponse
	if res.Code != 200 || json.Unmarshal(res.Body.Bytes(), &out) != nil || len(out.Embeddings) != 64 || out.PromptEvalCount != 13*256 || r.calls != 13 {
		t.Fatalf("detokenizations=%d status=%d %s", r.calls, res.Code, res.Body)
	}
}

func BenchmarkEmbeddingPrefixWindow(b *testing.B) {
	previous := slog.Default()
	slog.SetDefault(slog.New(slog.DiscardHandler))
	b.Cleanup(func() { slog.SetDefault(previous) })
	for _, tc := range []struct {
		name            string
		distinct, limit int
	}{
		{"shared", 1, 258}, {"interleaved", 4, 258}, {"wide", 12, 258}, {"distinct", 64, 258}, {"fits", 64, 512},
	} {
		b.Run(tc.name, func(b *testing.B) {
			r := &prefixWindowRunner{mockLlm: mockLlm{contextLength: tc.limit}}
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
			b.ReportMetric(float64(r.calls)/float64(b.N), "detokenize/op")
		})
	}
}
