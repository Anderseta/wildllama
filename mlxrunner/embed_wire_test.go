package mlxrunner

import (
	"context"
	"encoding/json"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

type sizedEmbeddingFixture struct{ stubEmbeddingModel }

func (*sizedEmbeddingFixture) EmbeddingDimensions() []int { return []int{2, 768} }

func TestMLXWireDimensions(t *testing.T) {
	for _, tc := range []struct {
		name, body       string
		status, width    int
		minimal, missing bool
	}{
		{"prefix", "{\"content\":\"hello\",\"dimensions\":2}", 200, 2, false, false},
		{"full", "{\"content\":\"hello\",\"dimensions\":768}", 200, 768, false, false},
		{"missing optional interface", "{\"content\":\"hello\",\"dimensions\":2}", 200, 2, true, false},
		{"negative", "{\"content\":\"hello\",\"dimensions\":-2}", 400, 0, false, false},
		{"unsupported", "{\"content\":\"hello\",\"dimensions\":3}", 400, 0, false, false},
		{"oversized", "{\"content\":\"hello\",\"dimensions\":769}", 400, 0, true, false},
		{"empty media", "{\"content\":\"hello\",\"media\":[\"\"]}", 400, 0, false, false},
		{"trailing", "{\"content\":\"hello\"} {}", 400, 0, false, false},
		{"closed response", "{\"content\":\"hello\"}", 500, 0, false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := &Runner{Model: &sizedEmbeddingFixture{}, EmbedRequests: make(chan EmbeddingRequest)}
			if tc.minimal {
				r.Model = &stubEmbeddingModel{}
			}
			ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
			defer cancel()
			go func() {
				select {
				case <-ctx.Done():
				case req := <-r.EmbedRequests:
					defer close(req.EmbedResponses)
					if !tc.missing {
						vec := make([]float32, 768)
						vec[0], vec[1], vec[2] = 0.3, 0.4, 0.5
						req.EmbedResponses <- EmbedResponse{Embedding: vec, PromptEvalCount: 13}
					}
				}
			}()
			req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/v1/embeddings", strings.NewReader(tc.body))
			w := httptest.NewRecorder()
			r.handleEmbed(w, req)
			require.Equal(t, tc.status, w.Code, w.Body.String())
			if tc.status != 200 {
				return
			}
			var result embedWireResponse
			require.NoError(t, json.Unmarshal(w.Body.Bytes(), &result))
			require.Equal(t, 13, result.PromptEvalCount)
			require.Len(t, result.Embedding, tc.width)
			if tc.width == 2 {
				require.InDeltaSlice(t, []float32{0.6, 0.8}, result.Embedding, 1e-6)
			}
		})
	}
}
func TestMLXWireRejectsUnusableVectors(t *testing.T) {
	for _, tc := range []struct {
		name string
		size int
		last float32
	}{
		{"nan", 768, float32(math.NaN())},
		{"infinite", 768, float32(math.Inf(1))},
		{"incomplete", 767, 0},
		{"oversized", 769, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := &Runner{Model: &sizedEmbeddingFixture{}, EmbedRequests: make(chan EmbeddingRequest)}
			ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
			defer cancel()
			go func() {
				select {
				case <-ctx.Done():
				case req := <-r.EmbedRequests:
					v := make([]float32, tc.size)
					v[len(v)-1] = tc.last
					req.EmbedResponses <- EmbedResponse{Embedding: v, PromptEvalCount: 1}
				}
			}()
			w := httptest.NewRecorder()
			r.handleEmbed(w, httptest.NewRequestWithContext(ctx, http.MethodPost, "/v1/embeddings", strings.NewReader(`{"content":"hello"}`)))
			require.Equal(t, http.StatusInternalServerError, w.Code)
			require.NotEmpty(t, w.Body.String())
		})
	}
}

func TestMLXWirePredictionSaturates(t *testing.T) {
	huge := int64(1) << 40
	if int64(int(huge)) != huge {
		t.Skip("64-bit test")
	}
	require.Equal(t, int64(math.MaxInt64), PredictedEmbedAllocationBytes(int(huge), 768))
	require.Equal(t, int64(math.MaxInt64), PredictedEmbedAllocationBytes(math.MaxInt, 0))
	require.Equal(t, int64(math.MaxInt64), PredictedEmbedAllocationBytes(512, int(math.MaxInt)))
	require.Equal(t, PredictedEmbedAllocationBytes(50, 0), PredictedEmbedAllocationBytes(50, -1))
}
