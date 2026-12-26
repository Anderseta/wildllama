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
			_, checkpoint := r.checkpointPromptTokens(ctx, []byte("{}"))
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
		tokens, checkpoint := r.checkpointPromptTokens(ctx, []byte("{}"))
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
