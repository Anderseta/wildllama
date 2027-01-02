package llm

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"testing/iotest"
	"testing/synctest"
	"time"

	"github.com/ollama/ollama/api"
	"golang.org/x/sync/semaphore"
)

func TestNativeAuxiliaryRequestsStopWithChild(t *testing.T) {
	for _, kind := range []string{"close", "exit"} {
		t.Run(kind, func(t *testing.T) {
			body := &streamFixtureBody{Reader: strings.NewReader(`{"tokens":[1]}`)}
			r := &llamaServerRunner{client: &http.Client{Transport: streamFixtureTransport{body: body, status: 200}}}
			r.pending, r.cancelPending = context.WithCancel(t.Context())
			defer r.cancelPending()
			if kind == "exit" {
				r.cancelPending()
			} else if err := r.Close(); err != nil {
				t.Fatal(err)
			}
			ctx := t.Context()
			_, tokenize := r.Tokenize(ctx, "text")
			_, batch := r.TokenizeBatch(ctx, []string{"text"})
			_, detokenize := r.Detokenize(ctx, []int{1})
			_, count := r.TokenCount(ctx, "text")
			_, _, input := r.CountChatInput(ctx, ChatRequest{})
			_, template := r.ApplyChatTemplate(ctx, ChatRequest{})
			_, checkpoint := r.checkpointPromptTokens(ctx, nativeChatWire{[]byte("{}")}, "")
			_, grammar := r.convertSchemaGrammar(ctx, json.RawMessage("{}"))
			r.launch.handoff = &imageHandoffConfig{}
			_, slot := r.handoffAction(ctx, "save")
			for name, err := range map[string]error{
				"tokenize": tokenize, "tokenize batch": batch, "detokenize": detokenize, "slot": slot,
				"count": count, "input": input, "template": template, "checkpoint": checkpoint, "grammar": grammar,
			} {
				if !errors.Is(err, errRunnerClosed) {
					t.Errorf("%s after shutdown returned %v", name, err)
				}
			}
			if n := body.closes.Load(); n != 0 {
				t.Fatalf("sent %d requests to a stale endpoint", n)
			}
		})
	}
}

func TestNativeErrorRepliesBounded(t *testing.T) {
	ctx := t.Context()
	for kind, call := range map[string]func(*llamaServerRunner) error{
		"tokenize":   func(s *llamaServerRunner) error { _, err := s.Tokenize(ctx, "test"); return err },
		"detokenize": func(s *llamaServerRunner) error { _, err := s.Detokenize(ctx, []int{1}); return err },
		"template":   func(s *llamaServerRunner) error { _, err := s.ApplyChatTemplate(ctx, ChatRequest{}); return err },
		"grammar":    func(s *llamaServerRunner) error { _, err := s.convertSchemaGrammar(ctx, []byte("{}")); return err },
		"embedding":  func(s *llamaServerRunner) error { _, _, err := s.Embedding(ctx, "test", nil); return err },
		"batch":      func(s *llamaServerRunner) error { _, _, err := s.EmbeddingBatch(ctx, []string{"test"}); return err },
		"decision":   func(s *llamaServerRunner) error { _, _, err := s.SystemOne(ctx, nil, nil, nil); return err },
	} {
		t.Run(kind, func(t *testing.T) {
			input := strings.NewReader("diagnostic " + strings.Repeat("x", 128<<10))
			body := &streamFixtureBody{Reader: input}
			r := &llamaServerRunner{sem: semaphore.NewWeighted(1),
				client: &http.Client{Transport: streamFixtureTransport{body: body, status: 503}}}
			if err := call(r); err == nil || !strings.Contains(err.Error(), "diagnostic") || !strings.Contains(err.Error(), "truncated") {
				t.Error("missing failure or truncation notice")
			}
			if n := int(input.Size()) - input.Len(); n > (64<<10)+1 || body.closes.Load() != 1 || !r.sem.TryAcquire(1) {
				t.Fatalf("error response read %d bytes, closes=%d, slot unavailable or unbounded", n, body.closes.Load())
			}
		})
	}
}

func TestNativeErrorLimitPreservesLongPrompts(t *testing.T) {
	text := strings.Repeat("x", 128<<10)
	body := &streamFixtureBody{Reader: strings.NewReader(`{"content":"` + text + `"}`)}
	s := &llamaServerRunner{client: &http.Client{Transport: streamFixtureTransport{body: body, status: 200}}}
	if got, err := s.Detokenize(t.Context(), []int{1}); err != nil || got != text || body.closes.Load() != 1 {
		t.Fatalf("long successful reply: length=%d closes=%d err=%v", len(got), body.closes.Load(), err)
	}
}

func TestNativeEmbeddingCancellationUnblocksDiagnostic(t *testing.T) {
	for _, interrupted := range []bool{false, true} {
		synctest.Test(t, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
			defer cancel()
			body := &stalledStreamBody{cancel: func() {}, closed: make(chan struct{})}
			if interrupted {
				body.cancel = cancel
			}
			s := &llamaServerRunner{sem: semaphore.NewWeighted(1),
				client: &http.Client{Transport: streamFixtureTransport{body: body, status: 503}}}
			start := time.Now()
			_, _, err := s.EmbeddingBatch(ctx, []string{"test"})
			if !s.sem.TryAcquire(1) {
				t.Fatal("stalled diagnostic retained the inference slot")
			}
			if interrupted {
				if !errors.Is(err, context.Canceled) || time.Since(start) != 0 {
					t.Fatalf("diagnostic ignored cancellation: %v", err)
				}
			} else {
				var status api.StatusError
				if !errors.As(err, &status) || status.StatusCode != 503 || time.Since(start) != 2*time.Second {
					t.Fatalf("stalled diagnostic after %s: %v", time.Since(start), err)
				}
			}
		})
	}
}

func TestNativeSuccessCancellationUnblocksRead(t *testing.T) {
	for name, call := range map[string]func(context.Context, *llamaServerRunner) error{
		"count": func(ctx context.Context, s *llamaServerRunner) error { _, err := s.TokenCount(ctx, "text"); return err },
		"input": func(ctx context.Context, s *llamaServerRunner) error {
			_, _, err := s.CountChatInput(ctx, ChatRequest{})
			return err
		},
		"batch": func(ctx context.Context, s *llamaServerRunner) error {
			_, _, err := s.EmbeddingBatch(ctx, []string{"a"})
			return err
		},
		"checkpoint": func(ctx context.Context, s *llamaServerRunner) error {
			_, err := s.checkpointPromptTokens(ctx, nativeChatWire{[]byte("{}")}, "")
			return err
		},
	} {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				body := &stalledStreamBody{cancel: cancel, closed: make(chan struct{})}
				s := &llamaServerRunner{sem: semaphore.NewWeighted(1),
					client: &http.Client{Transport: streamFixtureTransport{body: body, status: 200}}}
				start := time.Now()
				rescue := time.AfterFunc(time.Minute, func() { _ = body.Close() })
				defer rescue.Stop()
				err := call(ctx, s)
				if !errors.Is(err, context.Canceled) || time.Since(start) != 0 || !s.sem.TryAcquire(1) {
					t.Fatalf("cancelled read took %v or retained a slot: %v", time.Since(start), err)
				}
			})
		})
	}
}

func TestNativeInputCountRequiresCompleteFrame(t *testing.T) {
	const valid = `{"input_tokens":37}`
	for name, data := range map[string]io.Reader{
		"late read error": io.MultiReader(strings.NewReader(valid), iotest.ErrReader(io.ErrUnexpectedEOF)),
		"second value":    strings.NewReader(valid + `{"error":"bad"}`),
		"oversize":        strings.NewReader(valid + strings.Repeat(" ", 65536)),
	} {
		t.Run(name, func(t *testing.T) {
			body := &streamFixtureBody{Reader: data}
			r := &llamaServerRunner{client: &http.Client{Transport: streamFixtureTransport{body: body, status: 200}}}
			if n, ok, err := r.CountChatInput(t.Context(), ChatRequest{}); err == nil || ok || n != 0 || body.closes.Load() != 1 {
				t.Fatalf("partial count=%d ok=%t err=%v closes=%d", n, ok, err, body.closes.Load())
			}
		})
	}
}

func TestNativeEnvelopeErrorsOverrideResults(t *testing.T) {
	const failure = `"error":{"message":"request failed","code":503}`
	for _, payload := range []string{
		`"tokens":[1],"count":1`,
		`"count":1,"tokens":[1]`,
		`"tokens":[` + strings.Repeat("1,", 2500) + `2]`,
	} {
		reply := tokenBatchReply(`{` + payload + `,"content":"abc","input_tokens":1,"answers":{"q":true},"n_written":5,"generation_settings/grammar":"abc",` + failure + `}`)
		r := &llamaServerRunner{client: &http.Client{Transport: reply}, sem: semaphore.NewWeighted(1)}
		ctx := t.Context()
		ids, tokenize := r.Tokenize(ctx, "text")
		content, detokenize := r.Detokenize(ctx, []int{1})
		n, count := r.TokenCount(ctx, "text")
		m, ok, input := r.CountChatInput(ctx, ChatRequest{})
		tokens, checkpoint := r.checkpointPromptTokens(ctx, nativeChatWire{[]byte("{}")}, "")
		prompt, template := r.ApplyChatTemplate(ctx, ChatRequest{})
		rules, grammar := r.convertSchemaGrammar(ctx, json.RawMessage("{}"))
		answers, usage, decision := r.SystemOne(ctx, []byte("{}"), []byte("{}"), nil)
		r.launch.handoff = &imageHandoffConfig{}
		written, slot := r.handoffAction(ctx, "save")
		for name, err := range map[string]error{
			"tokenize": tokenize, "detokenize": detokenize, "count": count, "input": input, "checkpoint": checkpoint,
			"grammar": grammar, "decision": decision, "slot": slot, "template": template,
		} {
			var status api.StatusError
			if !errors.As(err, &status) || status.StatusCode != 503 || status.ErrorMessage != "request failed" {
				t.Errorf("%s lost the native failure: %v", name, err)
			}
		}
		if ids != nil || content != "" || n != 0 || m != 0 || ok || tokens != nil || rules != "" || answers != nil || usage != nil || written != 0 || prompt != "" {
			t.Error("partial result escaped the failed request")
		}
		if !r.sem.TryAcquire(1) {
			t.Fatal("failed decision retained the slot")
		}
		r.sem.Release(1)
	}
}

func TestNativeRequiredFieldsAllowExplicitEmptyResults(t *testing.T) {
	for _, payload := range []tokenBatchReply{`{}`, `{"answers":null,"content":null}`, `{"answers":{},"content":"","error":null}`} {
		r := &llamaServerRunner{client: &http.Client{Transport: payload}, sem: semaphore.NewWeighted(1)}
		wantSuccess := strings.Contains(string(payload), `"error":null`)
		text, err := r.Detokenize(t.Context(), []int{})
		if text != "" || (err == nil) != wantSuccess {
			t.Errorf("detokenize %s returned %q, %v", payload, text, err)
		}
		answers, _, err := r.SystemOne(t.Context(), []byte("{}"), []byte("{}"), nil)
		if (err == nil) != wantSuccess || wantSuccess && string(answers) != "{}" {
			t.Errorf("SystemOne %s returned %s, %v", payload, answers, err)
		}
	}
}

type nativeReplyFixture func(*http.Request) (*http.Response, error)

func (f nativeReplyFixture) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Body != nil {
		defer req.Body.Close()
	}
	return f(req)
}

func TestNativeResponseRejectsIncompleteSuccess(t *testing.T) {
	for _, test := range []struct {
		name   string
		status int
	}{
		{"partial", 206}, {"accepted", 202}, {"range", 200}, {"not modified", 304},
	} {
		t.Run(test.name, func(t *testing.T) {
			var bodies []*streamFixtureBody
			r := &llamaServerRunner{sem: semaphore.NewWeighted(1)}
			r.client = &http.Client{Transport: nativeReplyFixture(func(*http.Request) (*http.Response, error) {
				const reply = `{"status":"ok","tokens":[1],"count":1,"tokens_batch":[[1]],
					"data":[{"embedding":[1]}],"prompt":"partial","input_tokens":1,"content":"partial",
					"n_written":1,"generation_settings/grammar":"partial"}`
				body := &streamFixtureBody{Reader: strings.NewReader(reply)}
				bodies = append(bodies, body)
				resp := &http.Response{StatusCode: test.status, Body: body}
				if test.status == 200 {
					resp.Header = http.Header{"Content-Range": {"bytes 0-15/500"}}
				}
				return resp, nil
			})}
			ctx := t.Context()
			_, health := r.getServerStatus(ctx)
			_, tokenize := r.Tokenize(ctx, "hello")
			_, batch := r.TokenizeBatch(ctx, []string{"hello"})
			_, _, embedding := r.Embedding(ctx, "hello", nil)
			_, detokenize := r.Detokenize(ctx, []int{1})
			_, input := r.ApplyChatTemplate(ctx, ChatRequest{})
			_, _, count := r.CountChatInput(ctx, ChatRequest{})
			_, grammar := r.convertSchemaGrammar(ctx, json.RawMessage("{}"))
			r.launch.handoff = &imageHandoffConfig{}
			_, slot := r.handoffAction(ctx, "save")
			for name, err := range map[string]error{
				"health": health, "tokenize": tokenize, "batch": batch, "embedding": embedding,
				"detokenize": detokenize, "input": input, "count": count, "grammar": grammar, "slot": slot,
			} {
				if err == nil {
					t.Errorf("%s accepted incomplete reply", name)
				}
			}
			for i, body := range bodies {
				if body.closes.Load() != 1 {
					t.Errorf("body %d closed %d times", i, body.closes.Load())
				}
			}
			if !r.sem.TryAcquire(1) {
				t.Fatal("leaked embedding slot")
			}
			r.sem.Release(1)
		})
	}
	for _, chat := range []bool{true, false} {
		stream := "data: {\"stop\":true}\n\n"
		if chat {
			stream = "data: {\"choices\":[{\"finish_reason\":\"stop\",\"delta\":{}}]}\n\ndata: [DONE]\n\n"
		}
		done, err := runStreamFixture(t, t.Context(), chat, 206, strings.NewReader(stream), nil)
		if done || err == nil {
			t.Errorf("partial stream reported success chat=%t done=%t err=%v", chat, done, err)
		}
	}
}

type finalNativeRead struct {
	data string
	err  error
}

func (r *finalNativeRead) Read(p []byte) (int, error) {
	if r.data == "" {
		return 0, io.EOF
	}
	n := copy(p, r.data)
	r.data = r.data[n:]
	if r.data == "" {
		return n, r.err
	}
	return n, nil
}

func TestNativeReplyPreservesTransportErrorAlongsideJSON(t *testing.T) {
	for _, cause := range []error{io.ErrUnexpectedEOF, context.Canceled} {
		var reply map[string]int
		err := decodeNativeReply(&finalNativeRead{data: "{\"ok\":1}", err: cause}, &reply, "batch")
		if !errors.Is(err, cause) {
			t.Fatalf("lost terminal read error %v: %v", cause, err)
		}
	}
}

func TestNativeBatchChecksFullFrameBeforeDecoding(t *testing.T) {
	const data = `{"tokens_batch":[[1,2]]}`
	for _, tc := range []struct {
		length int64
		err    error
	}{
		{int64(len(data)), io.ErrUnexpectedEOF},
		{int64(len(data)), context.Canceled},
		{int64(len(data)) - 1, nil},
		{int64(len(data)) + 1, nil},
	} {
		r := &http.Response{Body: io.NopCloser(&finalNativeRead{data: data, err: tc.err}), ContentLength: tc.length}
		if rows, err := decodeBatchTokenIDs(r, 1); err == nil || rows != nil || tc.err != nil && !errors.Is(err, tc.err) {
			t.Errorf("length=%d read error=%v produced rows=%v error=%v", tc.length, tc.err, rows, err)
		}
	}
}

func TestNativeMissingPromptAndCountCannotSizeContext(t *testing.T) {
	for _, reply := range []tokenBatchReply{`{}`, `null`, `{"prompt":null,"prepared":true}`, `{"tokens":null}`} {
		r := &llamaServerRunner{client: &http.Client{Transport: reply}}
		if _, err := r.ApplyChatTemplate(t.Context(), ChatRequest{}); err == nil {
			t.Errorf("missing template accepted %s", reply)
		}
		if _, err := r.Tokenize(t.Context(), "input"); err == nil {
			t.Errorf("missing tokens accepted %s", reply)
		}
		if _, err := r.TokenCount(t.Context(), "input"); err == nil {
			t.Errorf("missing count accepted %s", reply)
		}
	}
	for _, reply := range []tokenBatchReply{`{"tokens":[4],"count":7}`, `{"count":7,"tokens":[4]}`, `{"tokens":[1],"count":-1}`} {
		r := &llamaServerRunner{client: &http.Client{Transport: reply}}
		if _, err := r.TokenCount(t.Context(), "input"); err == nil {
			t.Errorf("conflicting count accepted %s", reply)
		}
	}
	r := &llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(`{"prepared":false,"token_count":45}`)}}
	if n, submit, err := r.PrepareChatSnapshot(t.Context(), ChatRequest{}, "test", 20); err != nil || n != 45 || submit != nil {
		t.Errorf("legitimate oversized reply lost n=%d err=%v", n, err)
	}
	r.client.Transport = tokenBatchReply(`{"tokens":[],"prompt":"","count":0}`)
	if prompt, err := r.ApplyChatTemplate(t.Context(), ChatRequest{}); err != nil || prompt != "" {
		t.Errorf("empty template failed %v", err)
	}
	if tokens, err := r.Tokenize(t.Context(), ""); err != nil || len(tokens) != 0 {
		t.Errorf("empty input failed %v", err)
	}
}

func TestNativeReusableRunnerResetsNumKeep(t *testing.T) {
	for _, prompt := range []any{"normal prompt", compactCompletionTokens(`{"tokens":[1,2,3]}`)} {
		buf, err := encodeNativeCompletion(llamaServerCompletionRequest{Prompt: prompt, NKeep: 0})
		if err != nil {
			t.Fatal(err)
		}
		var opts struct {
			NKeep int `json:"n_keep"`
		}
		opts.NKeep = 1024 // a previous request set the launch-time --keep option
		if err := json.Unmarshal(buf.Bytes(), &opts); err != nil || opts.NKeep != 0 {
			t.Errorf("old n_keep=%d inherited: %v", opts.NKeep, err)
		}
	}
}

func TestNativeHealthRejectsContradictoryRunnerStatus(t *testing.T) {
	for _, tt := range []struct {
		code int
		body string
		oom  bool
	}{
		{500, `{"status":"loading model","error":{"message":"out of memory"}}`, true},
		{503, `{"status":"no slot available","error":{"message":"CUDA error: out of memory"}}`, true},
		{200, `{"status":"loading model","message":"compute buffer allocation failed"}`, true},
		{503, `{"status":"ok","error":"failed to allocate graph"}`, true},
		{400, `{"error":{"message":"loading model"}}`, false},
		{200, `{"status":"loading model","error":{"message":"invalid GGUF"}}`, false},
		{503, `{"error":{"message":"no slot available","code":500}}`, false},
		{503, `{"status":"no slot available","error":{"message":"loading model"}}`, false},
	} {
		r := &llamaServerRunner{client: &http.Client{Transport: nativeReplyFixture(func(*http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: tt.code, Body: io.NopCloser(strings.NewReader(tt.body))}, nil
		})}}
		status, err := r.getServerStatus(t.Context())
		if status != ServerStatusError || err == nil || IsOutOfMemory(err) != tt.oom || !strings.Contains(err.Error(), tt.body) {
			t.Errorf("health HTTP %d %s: got status %v error %v", tt.code, tt.body, status, err)
		}
	}
}

func TestNativeHealthRejectsUnboundedReply(t *testing.T) {
	reader := strings.NewReader(`{"status":"ok","log":"` + strings.Repeat(".", 1<<20) + `"}`)
	r := &llamaServerRunner{client: &http.Client{Transport: nativeReplyFixture(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: http.StatusOK, ContentLength: -1, Body: io.NopCloser(reader)}, nil
	})}}
	if err := r.Ping(t.Context()); err == nil || reader.Len() < 900<<10 {
		t.Errorf("read %d bytes on a health poll, err %v", reader.Size()-int64(reader.Len()), err)
	}
}

func TestNativeStaleBusyProbeCannotKeepRunnerAlive(t *testing.T) {
	for _, payload := range []string{`{"status":"no slot available"}`, `{"error":{"message":"loading model"}}`} {
		r := &llamaServerRunner{}
		r.client = &http.Client{Transport: nativeReplyFixture(func(*http.Request) (*http.Response, error) {
			r.processMu.Lock()
			r.closed = true
			r.processMu.Unlock()
			return &http.Response{StatusCode: 503, Body: io.NopCloser(strings.NewReader(payload))}, nil
		})}
		if err := r.Ping(t.Context()); !errors.Is(err, errRunnerClosed) {
			t.Errorf("stale probe reported healthy: %v", err)
		}
	}
}

func TestNativeHealthRechecksChildAfterClosingReply(t *testing.T) {
	for _, event := range []string{"shutdown", "replacement", "cancel"} {
		t.Run(event, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			r := &llamaServerRunner{}
			r.client = &http.Client{Transport: nativeReplyFixture(func(*http.Request) (*http.Response, error) {
				body := cancelTerminalBody{strings.NewReader(`{"status":"ok"}`), func() {
					switch event {
					case "shutdown":
						_ = r.Close()
					case "replacement":
						r.processMu.Lock()
						r.done = make(chan struct{})
						r.processMu.Unlock()
					case "cancel":
						cancel()
					}
				}}
				return &http.Response{StatusCode: http.StatusOK, Body: body}, nil
			})}
			want := errRunnerClosed
			if event == "cancel" {
				want = context.Canceled
			}
			if err := r.Ping(ctx); !errors.Is(err, want) {
				t.Fatalf("stale health response: err=%v, want %v", err, want)
			}
		})
	}
}

type redirectFixture struct{ calls int }

func (tr *redirectFixture) RoundTrip(req *http.Request) (*http.Response, error) {
	tr.calls++
	if tr.calls > 1 {
		return tokenBatchReply(`{"tokens":[42]}`).RoundTrip(req)
	}
	req.Body.Close()
	return &http.Response{StatusCode: http.StatusTemporaryRedirect, Header: http.Header{"Location": {"/elsewhere"}}, Body: http.NoBody}, nil
}

func TestNativeRejectsRequestReplayOnRedirect(t *testing.T) {
	client := newLlamaServerHTTPClient()
	tr := &redirectFixture{}
	client.Transport = tr
	r := &llamaServerRunner{client: client}
	if ids, err := r.Tokenize(t.Context(), "private input"); err == nil || ids != nil || tr.calls != 1 {
		t.Fatalf("redirect replayed input: ids=%v err=%v calls=%d", ids, err, tr.calls)
	}
}
