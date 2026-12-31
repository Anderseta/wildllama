package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

type oneSlotTokenizer struct {
	mockLlm
	batches, singles, vectors atomic.Int32
	failure                   error
	tokenizer                 *httptest.Server
}

func (*oneSlotTokenizer) EmbeddingBatchLimits() (int, int) { return 1, 128 }
func (*oneSlotTokenizer) EmbeddingBatch(context.Context, []string) ([][]float32, int, error) {
	return nil, 0, errors.New("cannot infer two rows at once")
}
func (r *oneSlotTokenizer) TokenizeBatch(_ context.Context, texts []string) ([][]int, error) {
	r.batches.Add(1)
	if r.failure != nil {
		return nil, r.failure
	}
	if r.tokenizer != nil {
		return r.remoteTokens(texts)
	}
	result := make([][]int, len(texts))
	for i, text := range texts {
		result[i] = preparedFixtureTokens(text)
	}
	return result, nil
}
func (r *oneSlotTokenizer) Tokenize(_ context.Context, text string) ([]int, error) {
	r.singles.Add(1)
	if r.tokenizer != nil {
		rows, err := r.remoteTokens([]string{text})
		if err != nil {
			return nil, err
		}
		return rows[0], nil
	}
	return preparedFixtureTokens(text), nil
}
func (r *oneSlotTokenizer) Embedding(_ context.Context, text string, _ [][]byte) ([]float32, int, error) {
	r.vectors.Add(1)
	n := len(strings.Fields(text))
	return []float32{float32(n), 1}, n, nil
}

func embeddingWindowServer(t testing.TB, runner llm.LlamaServer) *Server {
	t.Helper()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	writeShowManifestVariant(t, "embedding-window", manifest.RunnerGGML, manifest.FormatGGUF,
		model.ConfigV2{ModelFormat: manifest.FormatGGUF, Capabilities: []string{string(model.CapabilityEmbedding)}, EmbedLen: 2},
		map[string]any{"general.architecture": "llama", "llama.context_length": uint32(2048)})
	s := &Server{sched: InitScheduler(t.Context())}
	s.sched.getGpuFn, s.sched.getSystemInfoFn = getGpuFn, getSystemInfoFn
	s.sched.loadFn = func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
		req.successCh <- &runnerRef{llama: runner}
		return false
	}
	go s.sched.Run(t.Context())
	return s
}

func TestEmbeddingSingleSlotWindows(t *testing.T) {
	for _, tc := range []struct {
		name             string
		err              error
		batches, singles int32
	}{
		{"native", nil, 2, 1},
		{"legacy", llm.ErrTokenizationBatchUnsupported, 1, 17},
		{"body limit", api.StatusError{StatusCode: 413, ErrorMessage: "body too large"}, 1, 17},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := &oneSlotTokenizer{failure: tc.err}
			s := embeddingWindowServer(t, r)
			var texts []string
			for i := 1; i <= 17; i++ {
				text := strings.Repeat("a ", i)
				texts = append(texts, text, text)
			}
			res := createRequest(t, s.EmbedHandler, api.EmbedRequest{Model: "embedding-window", Input: texts})
			var out api.EmbedResponse
			if res.Code != 200 || json.Unmarshal(res.Body.Bytes(), &out) != nil || len(out.Embeddings) != 34 || out.PromptEvalCount != 306 {
				t.Fatalf("response %d %s", res.Code, res.Body.String())
			}
			for i, vec := range out.Embeddings {
				if len(vec) != 2 || int(vec[0]/vec[1]+0.5) != i/2+1 {
					t.Fatalf("bad vector %d: %v", i, vec)
				}
			}
			if r.batches.Load() != tc.batches || r.singles.Load() != tc.singles || r.vectors.Load() != 17 {
				t.Fatalf("batches=%d singles=%d vectors=%d", r.batches.Load(), r.singles.Load(), r.vectors.Load())
			}
		})
	}
}

// Include the loopback JSON transport in the benchmark. Tokenization and
// inference are deterministic CPU fixtures, with no artificial sleeps.
func (r *oneSlotTokenizer) remoteTokens(texts []string) ([][]int, error) {
	body, err := json.Marshal(texts)
	if err != nil {
		return nil, err
	}
	resp, err := r.tokenizer.Client().Post(r.tokenizer.URL+"/tokenize", "application/json", bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	var rows [][]int
	if err := json.NewDecoder(resp.Body).Decode(&rows); err != nil {
		return nil, err
	}
	if len(rows) != len(texts) {
		return nil, errors.New("invalid rows")
	}
	return rows, nil
}

func BenchmarkEmbeddingSingleSlotWindows(b *testing.B) {
	b.Run("in-process", func(b *testing.B) { benchmarkEmbeddingWindows(b, false) })
	b.Run("loopback", func(b *testing.B) { benchmarkEmbeddingWindows(b, true) })
}

func benchmarkEmbeddingWindows(b *testing.B, remote bool) {
	previous := slog.Default()
	slog.SetDefault(slog.New(slog.DiscardHandler))
	b.Cleanup(func() { slog.SetDefault(previous) })
	r := &oneSlotTokenizer{}
	if remote {
		r.tokenizer = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
			var values []string
			if err := json.NewDecoder(req.Body).Decode(&values); err != nil {
				http.Error(w, err.Error(), 400)
				return
			}
			rows := make([][]int, len(values))
			for i, text := range values {
				rows[i] = preparedFixtureTokens(text)
			}
			_ = json.NewEncoder(w).Encode(rows)
		}))
		b.Cleanup(r.tokenizer.Close)
	}
	s := embeddingWindowServer(b, r)
	texts := make([]string, 64)
	for i := range texts {
		texts[i] = fmt.Sprintf("passage %d %s", i, strings.Repeat("data ", 32))
	}
	data, err := json.Marshal(api.EmbedRequest{Model: "embedding-window", Input: texts})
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
			b.Fatalf("status %d %s", w.Code, w.Body.String())
		}
	}
	b.ReportMetric(float64(r.singles.Load()+r.batches.Load())/float64(b.N), "tokenize-calls/op")
	b.ReportMetric(float64(r.vectors.Load())/float64(b.N), "runner-calls/op")
}
