package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
)

func TestPreparedCompletionOwnership(t *testing.T) {
	ids, reply := completionTokenFixture(t, 4096)
	prompt := strings.Repeat("query ", 2048)
	var calls atomic.Int32
	transport := nativeReplyFixture(func(req *http.Request) (*http.Response, error) {
		var body struct {
			Content string
			Count   bool `json:"count_only"`
			Special bool `json:"add_special"`
		}
		if err := json.NewDecoder(req.Body).Decode(&body); err != nil || body.Count || !body.Special || !strings.HasPrefix(body.Content, prompt) {
			t.Errorf("bad tokenization flags or BOS, count=%t special=%t err=%v", body.Count, body.Special, err)
		}
		calls.Add(1)
		return &http.Response{StatusCode: 200, ContentLength: int64(len(reply)), Body: io.NopCloser(bytes.NewReader(reply))}, nil
	})
	runner := func() *llamaServerRunner {
		return &llamaServerRunner{
			options:  api.Options{Runner: api.Runner{NumCtx: 8192}},
			metadata: loadTestGGUF(t, gguftest.KV{"general.architecture": "llama", "tokenizer.ggml.add_bos_token": true}),
			client:   &http.Client{Transport: transport},
			launch:   llamaServerLaunchConfig{config: LlamaServerConfig{ContextShift: true}},
		}
	}
	s, other := runner(), runner()
	n, saved, err := s.PrepareCompletionPrompt(t.Context(), "<s>"+prompt, "<s>", false)
	if err != nil || n != len(ids) || saved == nil || calls.Load() != 1 {
		t.Fatalf("prepare count=%d calls=%d err=%v", n, calls.Load(), err)
	}
	request := CompletionRequest{Prompt: "<s>" + prompt, LeadingBOS: "<s>", Truncate: true, PreparedPrompt: saved}
	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := s.completionPromptForRequest(canceled, request); !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled submission: %v", err)
	}
	media := request
	media.Media = []MediaData{{ID: 3}}
	if got, err := s.completionPromptForRequest(t.Context(), media); err != nil || got != prompt || calls.Load() != 1 {
		t.Fatalf("media prompt changed: %v", err)
	}
	submit := func(s *llamaServerRunner, req CompletionRequest) {
		opts := api.DefaultOptions()
		opts.NumPredict = -1
		req.Options = &opts
		got, err := s.completionPromptForRequest(t.Context(), req)
		if err != nil || opts.NumPredict != 4096 {
			t.Errorf("remaining context=%d err=%v", opts.NumPredict, err)
			return
		}
		wire, err := encodeNativeCompletion(llamaServerCompletionRequest{Prompt: got})
		var body struct{ Prompt []int }
		if err != nil || json.Unmarshal(wire.Bytes(), &body) != nil || !slices.Equal(body.Prompt, ids) {
			t.Errorf("incorrect IDs: %v", err)
		}
	}
	changed := request
	changed.Prompt += "!"
	submit(s, changed)
	submit(other, request)
	if calls.Load() != 3 {
		t.Fatalf("changed model or text reused stale IDs: %d calls", calls.Load())
	}
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() { submit(s, request) })
	}
	wg.Wait()
	if calls.Load() != 6 {
		t.Fatalf("expected exactly one transfer of IDs, got %d total calls", calls.Load())
	}
}

func TestPreparedCompletionLimits(t *testing.T) {
	s := &llamaServerRunner{
		options: api.Options{Runner: api.Runner{NumCtx: 2048}},
		client: &http.Client{Transport: nativeReplyFixture(func(req *http.Request) (*http.Response, error) {
			body, err := io.ReadAll(req.Body)
			if err != nil || !bytes.Contains(body, []byte(`"count_only":true`)) {
				t.Errorf("expected count-only path, %v", err)
			}
			return &http.Response{StatusCode: 200, ContentLength: 11, Body: io.NopCloser(strings.NewReader(`{"count":3}`))}, nil
		})},
	}
	for _, size := range []int{23, 10241, 1<<20 + 1} {
		if size > 1<<20 {
			s.options.NumCtx = 512 << 10
		}
		n, saved, err := s.PrepareCompletionPrompt(t.Context(), strings.Repeat("a", size), "", true)
		if n != 3 || saved != nil || err != nil {
			t.Fatalf("size=%d saved=%v n=%d err=%v", size, saved != nil, n, err)
		}
	}
}

func BenchmarkSizedCompletion(b *testing.B) {
	const count = 49152
	_, reply := completionTokenFixture(b, count)
	for _, reuse := range []bool{false, true} {
		label := "recount"
		if reuse {
			label = "transfer"
		}
		b.Run(label, func(b *testing.B) {
			countOnly := !reuse
			s := &llamaServerRunner{
				options: api.Options{Runner: api.Runner{NumCtx: 65536}},
				client: &http.Client{Transport: nativeReplyFixture(func(req *http.Request) (*http.Response, error) {
					_, err := io.Copy(io.Discard, req.Body)
					if err != nil {
						return nil, err
					}
					result := reply
					if countOnly {
						result = []byte(`{"count":49152}`)
					}
					if !reuse {
						countOnly = !countOnly
					}
					return &http.Response{StatusCode: 200, ContentLength: int64(len(result)), Body: io.NopCloser(bytes.NewReader(result))}, nil
				})},
			}
			text := strings.Repeat("for n := 0; n < 123; n++ {\n    run(n)\n}\n", 4096)
			b.ReportAllocs()
			for b.Loop() {
				req := CompletionRequest{Prompt: text, Truncate: true, Shift: true}
				var n int
				var err error
				if reuse {
					n, req.PreparedPrompt, err = s.PrepareCompletionPrompt(b.Context(), text, "", true)
				} else {
					n, err = s.CompletionTokenCount(b.Context(), text, "")
				}
				if err != nil || n != count {
					b.Fatal(n, err)
				}
				got, err := s.completionPromptForRequest(b.Context(), req)
				if err != nil || len(got.(compactCompletionTokens)) != len(reply) {
					b.Fatal(err)
				}
			}
		})
	}
}
