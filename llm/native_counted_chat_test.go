package llm

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"golang.org/x/sync/semaphore"
)

func countedChatRunner(reply string, check func(*http.Request)) *llamaServerRunner {
	r := &llamaServerRunner{sem: semaphore.NewWeighted(1), options: api.Options{Runner: api.Runner{NumCtx: 65536}}}
	r.launch.config.ContextShift = true
	r.client = &http.Client{Transport: nativeReplyFixture(func(req *http.Request) (*http.Response, error) {
		if check != nil {
			check(req)
		}
		var body string
		switch req.URL.Path {
		case "/health":
			body = `{"status":"ok"}`
		case "/apply-template":
			body = reply
		case "/tokenize":
			body = `{"count":64000}`
		case "/v1/chat/completions":
			body = "data: " + `{"choices":[{"delta":{},"finish_reason":"stop"}],"timings":{"prompt_n":64000,"predicted_n":1}}` + "\n\ndata: [DONE]\n\n"
		default:
			return nil, http.ErrNotSupported
		}
		return &http.Response{StatusCode: 200, ContentLength: int64(len(body)), Body: io.NopCloser(strings.NewReader(body))}, nil
	})}
	return r
}

func TestDirectCountedChatWire(t *testing.T) {
	for _, tc := range []struct {
		name, reply       string
		requested, capped int
		logprobs          bool
	}{
		{"capped", `{"prompt":"rendered","token_count":64000}`, -1, 1536, false},
		{"unchanged", `{"prompt":"rendered","token_count":64000}`, 12, 12, false},
		{"legacy", `{"prompt":"rendered"}`, 9000, 1536, false},
		{"tools and logprobs", `{"prompt":"rendered","token_count":64000}`, 9000, 1536, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := nativeBudgetRequest(100, true)
			req.Options.NumPredict = tc.requested
			req.PreparedChat = "stale_key"
			req.Logprobs = tc.logprobs
			req.Tools = api.Tools{{Type: "function", Function: api.ToolFunction{Name: "write"}}}
			var spy preparationTestMarshaler
			req.Messages[2].ToolCalls[0].Function.Arguments.Set("data", &spy)
			var got []byte
			r := countedChatRunner(tc.reply, func(httpReq *http.Request) {
				if httpReq.Header.Get(preparedChatHeader) != "" {
					t.Error("used stale key")
				}
				if httpReq.URL.Path == "/v1/chat/completions" {
					got, _ = io.ReadAll(httpReq.Body)
				}
			})
			if err := r.Chat(t.Context(), req, func(ChatResponse) {}); err != nil {
				t.Fatal(err)
			}
			if spy.calls.Load() != 1 || req.Options.NumPredict != tc.requested {
				t.Fatalf("argument encodes=%d, caller budget=%d", spy.calls.Load(), req.Options.NumPredict)
			}
			reference, err := r.llamaServerChatRequest(req, true)
			if err != nil {
				t.Fatal(err)
			}
			reference.NPredict = tc.capped
			want, err := encodeLlamaServerChatRequest(reference)
			if err != nil || !bytes.Equal(got, want.Bytes()) {
				t.Fatalf("submitted body differs from fresh generation request: %v", err)
			}
		})
	}
}

func TestUnlimitedChatBudgetSingleCopy(t *testing.T) {
	data, err := (&llamaServerRunner{}).llamaServerChatRequest(nativeBudgetRequest(2048, false), true)
	if err != nil {
		t.Fatal(err)
	}
	data.NPredict, data.CountTokens = -1, true
	wire, err := encodeLlamaServerChatRequest(data)
	if err != nil {
		t.Fatal(err)
	}
	got := cappedPreparedBody(wire.Bytes(), -1, 131072)
	if len(got) == 0 || len(got) != cap(got) {
		t.Fatalf("budget rewrite length %d, capacity %d", len(got), cap(got))
	}
}

func TestDirectChatTokenCount(t *testing.T) {
	matches := 0
	for _, raw := range []string{
		`{"prompt":"","token_count":0}`,
		`{"prompt":"Olá 🙂\n\t\",\"token_count\":13}","token_count":123}`,
		`{"prompt":"\ud83d\ude42","token_count":17}`,
		`{"prompt":"\ufffd","token_count":17}`,
		`{"prompt":"bad` + "\xff" + `","token_count":17}`,
		`{"prompt":"abc","token_count":1,"token_count":2}`,
		`{"prompt":"bad","token_count":3,"error":"late"}`,
		`{"prompt":"bad","token_count":9223372036854775808}`,
		`{"prompt":"bad","token_count":03}`,
		`{"prompt":"bad","token_count":}`,
		`{"prompt":"bad\q","token_count":1}`,
		`{"prompt":"bad","token_count":1}{}`,
		`{"prompt":"bad","error":"late","token_count":2}`,
		`{"prompt":"x","prompt":"y","token_count":27}`,
		`{"prompt":"bad\","token_count":7}`,
		`{"prompt":"bad` + "\n" + `","token_count":1}`,
		`{"prompt":"\ud83d\q","token_count":7}`,
	} {
		var ref llamaServerApplyTemplateResponse
		wantErr := json.Unmarshal([]byte(raw), &ref)
		if text, n, ok := countedChatPrompt([]byte(raw), true); ok {
			matches++
			if wantErr != nil || ref.Prompt == nil || ref.TokenCount == nil || n != *ref.TokenCount || text != "" {
				t.Errorf("invalid shortcut for %q: count=%d err=%v", raw, n, wantErr)
			}
		}
		runner := countedChatRunner(raw, nil)
		prompt, count, err := runner.ApplyChatTemplateWithTokenCount(t.Context(), ChatRequest{})
		if (err != nil) != (wantErr != nil) || err == nil && (prompt != *ref.Prompt || count != *ref.TokenCount) {
			t.Errorf("counted template %q: prompt=%q count=%d err=%v, reference error=%v", raw, prompt, count, err, wantErr)
		}
	}
	if matches != 5 {
		t.Fatalf("matched %d standard replies, want 5", matches)
	}
}

func TestCountedChatPromptOwnsText(t *testing.T) {
	for _, part := range []string{`Olá 文`, `\t\\\"\r\n\/\b\f`} {
		raw := []byte(`{"prompt":"` + strings.Repeat(part, 2048) + `","token_count":4096}`)
		var ref llamaServerApplyTemplateResponse
		if err := json.Unmarshal(raw, &ref); err != nil {
			t.Fatal(err)
		}
		got, n, ok := countedChatPrompt(raw, false)
		clear(raw) // released response buffers are cleared and reused
		if !ok || got != *ref.Prompt || n != *ref.TokenCount {
			t.Errorf("counted prompt changed after releasing reply for %q", part)
		}
	}
}

func BenchmarkNativeCountedChat(b *testing.B) {
	for _, tc := range []struct {
		name               string
		size               int
		tool, templateOnly bool
	}{
		{"short", 1, false, false},
		{"long", 5000, false, false},
		{"tool", 2400, true, false},
		{"template", 5000, false, true},
	} {
		b.Run(tc.name, func(b *testing.B) {
			req := nativeBudgetRequest(tc.size, tc.tool)
			reply := `{"prompt":"` + strings.Repeat(`<user> Olá!\nfunc f() { return \"test\" }\n`, tc.size) + `","token_count":64000}`
			r := countedChatRunner(reply, nil)
			b.ReportAllocs()
			for b.Loop() {
				var err error
				if tc.templateOnly {
					_, _, err = r.ApplyChatTemplateWithTokenCount(b.Context(), req)
				} else {
					err = r.Chat(b.Context(), req, func(ChatResponse) {})
				}
				if err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
