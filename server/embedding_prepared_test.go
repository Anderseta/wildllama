package server

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"weak"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

type failedEmbeddingFixture struct {
	batchFixture
	tokenizeErr      error
	batches, singles atomic.Int32
}

func (f *failedEmbeddingFixture) TokenizeBatch(ctx context.Context, texts []string) ([][]int, error) {
	if f.tokenizeErr != nil {
		return nil, f.tokenizeErr
	}
	return f.batchFixture.TokenizeBatch(ctx, texts)
}

func (*failedEmbeddingFixture) Tokenize(_ context.Context, text string) ([]int, error) {
	return preparedFixtureTokens(text), nil
}

func (f *failedEmbeddingFixture) EmbeddingBatch(context.Context, []string) ([][]float32, int, error) {
	f.batches.Add(1)
	return nil, 0, api.StatusError{StatusCode: 413, ErrorMessage: "out of memory: context size too large"}
}

func (f *failedEmbeddingFixture) Embedding(context.Context, string, [][]byte) ([]float32, int, error) {
	f.singles.Add(1)
	if f.tokenizeErr != nil {
		return []float32{3, 4}, 1, nil
	}
	return nil, 0, api.StatusError{StatusCode: 413, ErrorMessage: "out of memory: context size too large"}
}

func TestEmbeddingFailureDoesNotReplayInputs(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const name = "embedding-errors"
	writeShowManifestVariant(t, name, manifest.RunnerGGML, manifest.FormatGGUF,
		model.ConfigV2{ModelFormat: manifest.FormatGGUF, Capabilities: []string{string(model.CapabilityEmbedding)}, EmbedLen: 2},
		map[string]any{"general.architecture": "llama", "llama.context_length": uint32(2048)})
	for _, path := range []string{"tokenizer", "old-tokenizer", "batch", "single", "legacy"} {
		t.Run(path, func(t *testing.T) {
			runner := &failedEmbeddingFixture{}
			s := &Server{sched: InitScheduler(t.Context())}
			s.sched.getGpuFn, s.sched.getSystemInfoFn = getGpuFn, getSystemInfoFn
			s.sched.loadFn = func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
				req.successCh <- &runnerRef{llama: runner}
				return false
			}
			go s.sched.Run(t.Context())
			handler := s.EmbedHandler
			var req any = api.EmbedRequest{Model: name, Input: []string{"one", "two"}}
			status, wantSingles, wantBatches := 507, int32(0), int32(0)
			switch path {
			case "tokenizer":
				runner.tokenizeErr = api.StatusError{StatusCode: 503, ErrorMessage: "backend rejected invalid tokenization batch length"}
				status = 503
			case "old-tokenizer":
				runner.tokenizeErr = fmt.Errorf("tokenize: %w", llm.ErrTokenizationBatchUnsupported)
				status, wantSingles = 200, 2
			case "batch":
				wantBatches = 1
			case "single":
				req = api.EmbedRequest{Model: name, Input: "one"}
				wantSingles = 1
			case "legacy":
				handler, req = s.EmbeddingsHandler, api.EmbeddingRequest{Model: name, Prompt: "one"}
				wantSingles = 1
			}
			res := createRequest(t, handler, req)
			if res.Code != status || runner.singles.Load() != wantSingles || runner.batches.Load() != wantBatches {
				t.Fatalf("status=%d singles=%d batches=%d body=%s", res.Code, runner.singles.Load(), runner.batches.Load(), res.Body.String())
			}
			var body map[string]any
			if err := json.Unmarshal(res.Body.Bytes(), &body); err != nil {
				t.Fatal(err)
			}
			if status == 507 && (body["code"] != "out_of_memory" || body["retryable"] != false || !strings.Contains(res.Body.String(), "context size too large")) {
				t.Fatalf("lost memory diagnostics: %s", res.Body.String())
			}
		})
	}
}

type invalidEmbeddingFixture struct{ mockLlm }

func (*invalidEmbeddingFixture) Tokenize(context.Context, string) ([]int, error) {
	return []int{1}, nil
}

func (*invalidEmbeddingFixture) Embedding(_ context.Context, text string, _ [][]byte) ([]float32, int, error) {
	switch text {
	case "empty":
		return nil, 1, nil
	case "wide":
		return []float32{3, 4, 5}, 1, nil
	case "negative":
		return []float32{3, 4}, -1, nil
	case "overflow":
		return []float32{3, 4}, math.MaxInt, nil
	case "nan":
		return []float32{1, float32(math.NaN())}, 1, nil
	}
	return []float32{3, 4}, 1, nil
}

func TestEmbeddingRejectsInvalidRunnerOutput(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const name = "embedding-malformed"
	writeShowManifestVariant(t, name, manifest.RunnerGGML, manifest.FormatGGUF,
		model.ConfigV2{ModelFormat: manifest.FormatGGUF, Capabilities: []string{string(model.CapabilityEmbedding)}, EmbedLen: 2},
		map[string]any{"general.architecture": "llama", "llama.context_length": uint32(2048)})
	s := &Server{sched: InitScheduler(t.Context())}
	s.sched.getGpuFn, s.sched.getSystemInfoFn = getGpuFn, getSystemInfoFn
	s.sched.loadFn = func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
		req.successCh <- &runnerRef{llama: &invalidEmbeddingFixture{}}
		return false
	}
	go s.sched.Run(t.Context())
	for _, req := range []api.EmbedRequest{
		{Model: name, Input: []string{"ok", "wide"}, Dimensions: 1},
		{Model: name, Input: []string{"wide", "wide"}, Dimensions: 1},
		{Model: name, Input: "wide"},
		{Model: name, Input: "negative"},
		{Model: name, Input: []string{"overflow", "ok"}},
		{Model: name, Input: "empty"},
		{Model: name, Input: "ok", Dimensions: -1},
	} {
		res := createRequest(t, s.EmbedHandler, req)
		if res.Code < 400 || !strings.Contains(res.Body.String(), "error") {
			t.Errorf("accepted %#v: %d %s", req, res.Code, res.Body.String())
		}
	}
	for _, prompt := range []string{"empty", "nan"} {
		res := createRequest(t, s.EmbeddingsHandler, api.EmbeddingRequest{Model: name, Prompt: prompt})
		if res.Code < 400 || !strings.Contains(res.Body.String(), "error") {
			t.Errorf("legacy accepted %s: %d %s", prompt, res.Code, res.Body.String())
		}
	}
	valid := createRequest(t, s.EmbeddingsHandler, api.EmbeddingRequest{Model: name, Prompt: "ok"})
	if valid.Code != http.StatusOK || !strings.Contains(valid.Body.String(), "[3,4]") {
		t.Fatalf("legacy vector changed: %d %s", valid.Code, valid.Body.String())
	}
	s.requestAdmission().limits.OutputBytes = 16
	large := createRequest(t, s.EmbeddingsHandler, api.EmbeddingRequest{Model: name, Prompt: "wide"})
	if large.Code != http.StatusRequestEntityTooLarge {
		t.Errorf("legacy float64 output exceeded 16 bytes: %d %s", large.Code, large.Body.String())
	}
	s.requestAdmission().limits.OutputBytes = 1
	for _, input := range []any{"", nil, []string{}} {
		res := createRequest(t, s.EmbedHandler, api.EmbedRequest{Model: name, Input: input})
		if res.Code != http.StatusOK {
			t.Errorf("load-only request %v charged for an embedding: %d %s", input, res.Code, res.Body.String())
		}
	}
}

type canceledEmbeddingFixture struct {
	batchFixture
	cancel context.CancelFunc
	stage  string
	calls  int
}

func (f *canceledEmbeddingFixture) Tokenize(context.Context, string) ([]int, error) {
	if f.stage == "tokenize" {
		f.cancel()
	} else if f.stage == "batch-trim" {
		f.calls++
	}
	return []int{1, 2, 3, 4, 5}, nil
}

func (f *canceledEmbeddingFixture) Detokenize(context.Context, []int) (string, error) {
	f.calls++
	if f.stage == "batch-trim" {
		f.cancel()
	}
	return "short", nil
}

func (f *canceledEmbeddingFixture) Embedding(context.Context, string, [][]byte) ([]float32, int, error) {
	f.calls++
	f.cancel()
	if f.stage == "retry" {
		return nil, 0, api.StatusError{StatusCode: 413}
	}
	return []float32{3, 4}, 1, nil
}

func TestEmbeddingCancellationStopsFurtherWork(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const name = "embedding-canceled"
	writeShowManifestVariant(t, name, manifest.RunnerGGML, manifest.FormatGGUF,
		model.ConfigV2{ModelFormat: manifest.FormatGGUF, Capabilities: []string{string(model.CapabilityEmbedding)}},
		map[string]any{"general.architecture": "llama", "llama.context_length": uint32(64)})
	for _, stage := range []string{"tokenize", "batch-trim", "retry", "legacy"} {
		t.Run(stage, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			runner := &canceledEmbeddingFixture{stage: stage, cancel: cancel}
			s := &Server{sched: InitScheduler(t.Context())}
			s.sched.getGpuFn, s.sched.getSystemInfoFn = getGpuFn, getSystemInfoFn
			s.sched.loadFn = func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
				req.successCh <- &runnerRef{llama: runner}
				return false
			}
			go s.sched.Run(t.Context())
			handler, want := s.EmbedHandler, 1
			var req any = api.EmbedRequest{Model: name, Input: "text", Options: map[string]any{"num_batch": 4}}
			switch stage {
			case "tokenize":
				want = 0
			case "batch-trim":
				req = api.EmbedRequest{Model: name, Input: []string{strings.Repeat("word ", 70), "ok"}}
			case "legacy":
				handler, req = s.EmbeddingsHandler, api.EmbeddingRequest{Model: name, Prompt: "text"}
			}
			res := createRequest(t, func(c *gin.Context) {
				c.Request = c.Request.WithContext(ctx)
				handler(c)
			}, req)
			if res.Code != 499 || res.Body.Len() != 0 || runner.calls != want {
				t.Errorf("status=%d calls=%d want %d body=%s", res.Code, runner.calls, want, res.Body.String())
			}
		})
	}
}

func TestEmbeddingBOSBudgetDistinguishesZeroFromMissing(t *testing.T) {
	for _, declared := range []bool{false, true} {
		t.Run(fmt.Sprint(declared), func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			const name = "embedding-bos"
			md := map[string]any{"general.architecture": "llama", "llama.context_length": uint32(4),
				"tokenizer.ggml.add_bos_token": true, "tokenizer.ggml.add_eos_token": false}
			const text = "one two three four" // Fixture IDs start at zero.
			want := "trim trim trim"
			if declared {
				md["tokenizer.ggml.bos_token_id"] = uint32(0)
				want = text
			}
			writeShowManifestVariant(t, name, manifest.RunnerGGML, manifest.FormatGGUF,
				model.ConfigV2{ModelFormat: manifest.FormatGGUF, Capabilities: []string{string(model.CapabilityEmbedding)}}, md)
			runner := &preparedEmbeddingFixture{}
			s := newServerWithMockRunner(t, runner)
			res := createRequest(t, s.EmbedHandler, api.EmbedRequest{Model: name, Input: text})
			if res.Code != 200 || len(runner.embedded) != 1 || runner.embedded[0] != want {
				t.Fatalf("status %d, embedded %v; want %q", res.Code, runner.embedded, want)
			}
		})
	}
}

func TestEmbeddingEOSBudgetUsesRetainedPrefix(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	for _, tc := range []struct {
		name string
		eos  uint32
		want string
	}{
		{"removed", 4, "trim trim trim"},
		{"retained", 3, "trim trim trim trim"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const name = "embedding-eos"
			writeShowManifestVariant(t, name, manifest.RunnerGGML, manifest.FormatGGUF,
				model.ConfigV2{ModelFormat: manifest.FormatGGUF, Capabilities: []string{string(model.CapabilityEmbedding)}},
				map[string]any{"general.architecture": "llama", "llama.context_length": uint32(4),
					"tokenizer.ggml.add_bos_token": false, "tokenizer.ggml.add_eos_token": true,
					"tokenizer.ggml.eos_token_id": tc.eos})
			runner := &preparedEmbeddingFixture{}
			s := &Server{sched: InitScheduler(t.Context())}
			s.sched.getGpuFn, s.sched.getSystemInfoFn = getGpuFn, getSystemInfoFn
			s.sched.loadFn = func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
				req.successCh <- &runnerRef{llama: runner}
				return false
			}
			go s.sched.Run(t.Context())
			// Fixture token IDs are [0,1,2,3,4]. EOS can be in either the
			// retained prefix or the discarded suffix.
			text := "one two three four five"
			for _, input := range []any{text, []string{text, text}} {
				runner.embedded = nil
				res := createRequest(t, s.EmbedHandler, api.EmbedRequest{Model: name, Input: input})
				if res.Code != 200 || len(runner.embedded) != 1 || runner.embedded[0] != tc.want {
					t.Errorf("got status %d, embedded %v; want %q", res.Code, runner.embedded, tc.want)
				}
			}
		})
	}
}

type preparedEmbeddingFixture struct {
	mockLlm
	tokenBatches, tokenizations, detokenizations int
	embedded                                     []string
	rejectLong                                   bool
}

type individualEmbeddingFixture struct {
	mockLlm
	mu          sync.Mutex
	tokenArrays []weak.Pointer[int]
	liveAtLast  int
	inferences  atomic.Int32
}

func (f *individualEmbeddingFixture) Tokenize(_ context.Context, text string) ([]int, error) {
	tokens := make([]int, 1024)
	f.mu.Lock()
	defer f.mu.Unlock()
	f.tokenArrays = append(f.tokenArrays, weak.Make(&tokens[0]))
	if text == "last" {
		runtime.GC()
		for _, p := range f.tokenArrays {
			if p.Value() != nil {
				f.liveAtLast++
			}
		}
	}
	return tokens, nil
}

func (f *individualEmbeddingFixture) Embedding(context.Context, string, [][]byte) ([]float32, int, error) {
	f.inferences.Add(1)
	return []float32{3, 4}, 1024, nil
}

func TestIndividualEmbeddingsReleaseTokensAndReuseText(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	writeShowManifestVariant(t, "embedding-individual", manifest.RunnerGGML, manifest.FormatGGUF,
		model.ConfigV2{ModelFormat: manifest.FormatGGUF, Capabilities: []string{string(model.CapabilityEmbedding)}, EmbedLen: 2},
		map[string]any{"general.architecture": "llama", "llama.context_length": uint32(2048)})
	runner := &individualEmbeddingFixture{}
	s := &Server{sched: InitScheduler(t.Context())}
	s.sched.getGpuFn, s.sched.getSystemInfoFn = getGpuFn, getSystemInfoFn
	s.sched.loadFn = func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
		req.successCh <- &runnerRef{llama: runner}
		return false
	}
	go s.sched.Run(t.Context())
	texts := make([]string, 0, 129)
	for i := range 64 {
		text := fmt.Sprint(i)
		texts = append(texts, text, text)
	}
	texts = append(texts, "last")
	res := createRequest(t, s.EmbedHandler, api.EmbedRequest{Model: "embedding-individual", Input: texts, Options: map[string]any{"num_ctx": 2048}})
	if res.Code != http.StatusOK {
		t.Fatal(res.Body.String())
	}
	var output api.EmbedResponse
	if err := json.Unmarshal(res.Body.Bytes(), &output); err != nil {
		t.Fatal(err)
	}
	if runner.inferences.Load() != 65 || len(runner.tokenArrays) != 65 || runner.liveAtLast < 1 || runner.liveAtLast > 16 {
		t.Fatalf("inferences=%d, tokenizations=%d, live token vectors at last input=%d", runner.inferences.Load(), len(runner.tokenArrays), runner.liveAtLast)
	}
	t.Logf("%d inputs, %d distinct texts, %d token vectors live at last input", len(texts), len(runner.tokenArrays), runner.liveAtLast)
	if len(output.Embeddings) != len(texts) || output.PromptEvalCount != 1024*len(texts) {
		t.Fatalf("output count=%d, usage=%d", len(output.Embeddings), output.PromptEvalCount)
	}
}

func (f *preparedEmbeddingFixture) EmbeddingBatchLimits() (int, int) { return 3, 3 }
func (f *preparedEmbeddingFixture) TokenizeBatch(_ context.Context, texts []string) ([][]int, error) {
	f.tokenBatches++
	result := make([][]int, len(texts))
	for i, text := range texts {
		result[i] = preparedFixtureTokens(text)
	}
	return result, nil
}
func preparedFixtureTokens(text string) []int {
	result := make([]int, len(strings.Fields(text)))
	for i := range result {
		result[i] = i
	}
	return result
}
func (f *preparedEmbeddingFixture) Tokenize(_ context.Context, text string) ([]int, error) {
	f.tokenizations++
	return preparedFixtureTokens(text), nil
}
func (f *preparedEmbeddingFixture) Detokenize(_ context.Context, tokens []int) (string, error) {
	f.detokenizations++
	return strings.TrimSpace(strings.Repeat("trim ", len(tokens))), nil
}
func (f *preparedEmbeddingFixture) EmbeddingBatch(context.Context, []string) ([][]float32, int, error) {
	return nil, 0, fmt.Errorf("expected prepared single-item groups")
}
func (f *preparedEmbeddingFixture) Embedding(_ context.Context, text string, _ [][]byte) ([]float32, int, error) {
	f.embedded = append(f.embedded, text)
	if f.rejectLong && len(strings.Fields(text)) > 2 {
		return nil, 0, api.StatusError{StatusCode: 413, ErrorMessage: "input too long"}
	}
	return []float32{3, 4}, len(strings.Fields(text)), nil
}

func TestEmbedHandlerPreparedSingleAvoidsRetokenization(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	writeShowManifestVariant(t, "embedding-prepared", manifest.RunnerGGML, manifest.FormatGGUF, model.ConfigV2{
		ModelFormat: manifest.FormatGGUF, Capabilities: []string{string(model.CapabilityEmbedding)},
	}, map[string]any{"general.architecture": "llama", "llama.context_length": uint32(64),
		"tokenizer.ggml.bos_token_id": uint32(0)}) // Fixture includes BOS, so only EOS costs a slot.
	for _, strict := range []bool{false, true} {
		for _, nativeLimit := range []bool{false, true} {
			t.Run(fmt.Sprintf("strict=%v/native-limit=%v", strict, nativeLimit), func(t *testing.T) {
				runner := &preparedEmbeddingFixture{rejectLong: nativeLimit}
				s := &Server{sched: &Scheduler{
					pendingReqCh: make(chan *LlmRequest, 1), finishedReqCh: make(chan *LlmRequest, 1), expiredCh: make(chan *runnerRef, 1),
					unloadedCh: make(chan any, 1), loaded: make(map[string]*runnerRef), getGpuFn: getGpuFn, getSystemInfoFn: getSystemInfoFn, waitForRecovery: 250 * time.Millisecond,
					loadFn: func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
						req.successCh <- &runnerRef{llama: runner}
						return false
					},
				}}
				go s.sched.Run(t.Context())
				truncate := !strict
				texts := []string{"one", "two", "one"}
				if nativeLimit {
					texts = []string{"one two three four", "one"}
				}
				response := createRequest(t, s.EmbedHandler, api.EmbedRequest{Model: "embedding-prepared", Input: texts, Truncate: &truncate, Options: map[string]any{"num_batch": 3}})
				status := http.StatusOK
				if strict && nativeLimit {
					status = http.StatusRequestEntityTooLarge
				}
				if response.Code != status {
					t.Fatalf("status=%d want=%d body=%s", response.Code, status, response.Body.String())
				}
				wantTokens, wantDetokens := 0, 0
				if nativeLimit && !strict {
					wantTokens, wantDetokens = 1, 1
				}
				if runner.tokenBatches != 1 || runner.tokenizations != wantTokens || runner.detokenizations != wantDetokens {
					t.Fatalf("batch=%d separate-tokenize=%d detokenize=%d; expected1/%d/%d", runner.tokenBatches, runner.tokenizations, runner.detokenizations, wantTokens, wantDetokens)
				}
				if status == http.StatusOK {
					var result api.EmbedResponse
					if err := json.Unmarshal(response.Body.Bytes(), &result); err != nil {
						t.Fatal(err)
					}
					if len(result.Embeddings) != len(texts) {
						t.Fatalf("outputs=%d", len(result.Embeddings))
					}
					for _, vector := range result.Embeddings {
						if len(vector) != 2 || vector[0] != float32(0.6) || vector[1] != float32(0.8) {
							t.Fatalf("normalized embedding changed: %v", vector)
						}
					}
				}
				if nativeLimit && !strict && runner.embedded[len(runner.embedded)-1] != "trim trim" {
					t.Fatalf("physical limit retry changed: %v", runner.embedded)
				}
			})
		}
	}
}

func TestEmbeddingUsesLoadedContextBeforeInference(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const name = "embedding-effective-window"
	writeShowManifestVariant(t, name, manifest.RunnerGGML, manifest.FormatGGUF,
		model.ConfigV2{ModelFormat: manifest.FormatGGUF, Capabilities: []string{string(model.CapabilityEmbedding)}},
		map[string]any{"general.architecture": "llama", "llama.context_length": uint32(128),
			"tokenizer.ggml.add_bos_token": false, "tokenizer.ggml.add_eos_token": false})
	runner := &preparedEmbeddingFixture{mockLlm: mockLlm{contextLength: 4}}
	s := &Server{sched: InitScheduler(t.Context())}
	s.sched.getGpuFn, s.sched.getSystemInfoFn = getGpuFn, getSystemInfoFn
	s.sched.loadFn = func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
		req.successCh <- &runnerRef{llama: runner}
		return false
	}
	go s.sched.Run(t.Context())
	const text = "one two three four five"
	for _, input := range []any{text, []string{text, text}} {
		for _, truncate := range []bool{true, false} {
			runner.embedded = nil
			req := api.EmbedRequest{Model: name, Input: input, Options: map[string]any{"num_ctx": 64}, Truncate: &truncate}
			res := createRequest(t, s.EmbedHandler, req)
			if !truncate {
				if res.Code != http.StatusBadRequest || len(runner.embedded) != 0 {
					t.Errorf("strict request exceeded active window, status=%d inputs=%v", res.Code, runner.embedded)
				}
			} else if res.Code != http.StatusOK || len(runner.embedded) != 1 || runner.embedded[0] != "trim trim trim trim" {
				t.Errorf("truncation used profile window, status=%d inputs=%v", res.Code, runner.embedded)
			}
		}
	}
}

func TestEmbedRetryFitsRunnerBatch(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const name = "embedding-runner-batch"
	writeShowManifestVariant(t, name, manifest.RunnerGGML, manifest.FormatGGUF,
		model.ConfigV2{ModelFormat: manifest.FormatGGUF, Capabilities: []string{string(model.CapabilityEmbedding)}},
		map[string]any{"general.architecture": "llama", "llama.context_length": uint32(128),
			"tokenizer.ggml.add_bos_token": false, "tokenizer.ggml.add_eos_token": true,
			"tokenizer.ggml.eos_token_id": uint32(9)})
	runner := &preparedEmbeddingFixture{rejectLong: true}
	s := newServerWithMockRunner(t, runner)
	const text = "one two three four"
	for _, input := range []any{text, []string{text, text}} {
		for _, truncate := range []bool{false, true} {
			runner.embedded = nil
			res := createRequest(t, s.EmbedHandler, api.EmbedRequest{Model: name, Input: input, Truncate: &truncate, Options: map[string]any{"num_batch": 64}})
			if !truncate {
				if res.Code != 413 || len(runner.embedded) != 1 {
					t.Errorf("strict: status=%d, embedded=%v", res.Code, runner.embedded)
				}
			} else if res.Code != 200 || len(runner.embedded) != 2 || runner.embedded[0] != text || runner.embedded[1] != "trim trim" {
				t.Errorf("retry: status=%d, embedded=%v, body=%s", res.Code, runner.embedded, res.Body)
			}
		}
	}
}

func TestEmbedAtConfiguredTokenBoundaries(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	writeShowManifestVariant(t, "embedding-boundaries", manifest.RunnerGGML, manifest.FormatGGUF, model.ConfigV2{ModelFormat: manifest.FormatGGUF, Capabilities: []string{string(model.CapabilityEmbedding)}}, map[string]any{
		"general.architecture": "llama", "llama.context_length": uint32(4),
		"tokenizer.ggml.add_bos_token": false, "tokenizer.ggml.add_eos_token": false,
		"tokenizer.ggml.bos_token_id": uint32(7), "tokenizer.ggml.eos_token_id": uint32(8),
	})
	for _, physicalLimit := range []bool{false, true} {
		runner := &preparedEmbeddingFixture{rejectLong: physicalLimit}
		s := &Server{sched: &Scheduler{
			pendingReqCh:    make(chan *LlmRequest, 1),
			finishedReqCh:   make(chan *LlmRequest, 1),
			expiredCh:       make(chan *runnerRef, 1),
			unloadedCh:      make(chan any, 1),
			loaded:          make(map[string]*runnerRef),
			getGpuFn:        getGpuFn,
			getSystemInfoFn: getSystemInfoFn,
			loadFn: func(req *LlmRequest, _ ml.SystemInfo, _ []ml.DeviceInfo, _ bool) bool {
				req.successCh <- &runnerRef{llama: runner}
				return false
			},
		}}
		go s.sched.Run(t.Context())
		req := api.EmbedRequest{Model: "embedding-boundaries", Input: "one two three four", Truncate: &physicalLimit, Options: map[string]any{"num_ctx": 4, "num_batch": 4, "num_ubatch": 2}}
		response := createRequest(t, s.EmbedHandler, req)
		if response.Code != http.StatusOK {
			t.Errorf("retry=%v status=%d body=%s", physicalLimit, response.Code, response.Body.String())
			continue
		}
		want := "one two three four"
		if physicalLimit {
			want = "trim trim"
		}
		if len(runner.embedded) == 0 || runner.embedded[0] != req.Input || runner.embedded[len(runner.embedded)-1] != want {
			t.Errorf("retry=%v embedded=%v", physicalLimit, runner.embedded)
		}
	}
}
