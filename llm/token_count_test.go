package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
)

func TestCompletionTokenCountUsesSubmissionSpecialTokens(t *testing.T) {
	for _, tc := range []struct {
		name, prompt, leadingBOS, want string
		autoBOS                        bool
	}{
		{"plain text", "hello", "", "hello", true},
		{"generic BOS", "<bos>hello", "", "hello", true},
		{"renderer BOS", "<start>hello", "<start>", "hello", true},
		{"manual BOS", "<start>hello", "<start>", "<start>hello", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				var body struct {
					Content    string `json:"content"`
					CountOnly  bool   `json:"count_only"`
					AddSpecial bool   `json:"add_special"`
				}
				if err := json.NewDecoder(req.Body).Decode(&body); err != nil || !body.CountOnly || !body.AddSpecial || body.Content != tc.want || req.URL.Path != "/tokenize" {
					t.Errorf("unexpected count request: %+v, %v", body, err)
				}
				_, _ = w.Write([]byte(`{"count":2}`))
			}))
			defer server.Close()
			r := &llamaServerRunner{
				port:     server.Listener.Addr().(*net.TCPAddr).Port,
				metadata: loadTestGGUF(t, gguftest.KV{"general.architecture": "llama", "tokenizer.ggml.add_bos_token": tc.autoBOS}),
			}
			count, err := r.CompletionTokenCount(t.Context(), tc.prompt, tc.leadingBOS)
			if err != nil || count != 2 {
				t.Fatalf("count=%d error=%v", count, err)
			}
		})
	}
}

func TestNativeTokenCount(t *testing.T) {
	for _, tc := range []struct {
		reply string
		count int
	}{
		{`{"count":0}`, 0},
		{`{"count":59392}`, 59392},
		{`{"count":2,"count":4}`, 4},
		{`{"count":2,"tokens":[1,2]}`, 2},
		{`{"count":2,"tokens":[1]}`, -1},
		{`{"count":2,"error":"failed"}`, -1},
		{`{"count":2}{}`, -1},
		{`{"count":02}`, -1},
		{`{"count":9223372036854775808}`, -1},
		{`{"tokens":[7,4,3]}`, 3},
		{`{ "tokens" : [] }`, 0},
		{`{"count":-1}`, -1},
		{`{"tokens":"bad"}`, -1},
		{`{"count":"bad"}`, -1},
		{`{}`, -1},
	} {
		t.Run(tc.reply, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				var data struct {
					Content    string `json:"content"`
					CountOnly  bool   `json:"count_only"`
					AddSpecial bool   `json:"add_special"`
				}
				if err := json.NewDecoder(req.Body).Decode(&data); err != nil || !data.CountOnly || data.AddSpecial || data.Content != "text" || req.URL.Path != "/tokenize" {
					t.Errorf("unexpected count request: %+v, %v", data, err)
				}
				_, _ = w.Write([]byte(tc.reply))
			}))
			defer server.Close()
			r := &llamaServerRunner{port: server.Listener.Addr().(*net.TCPAddr).Port}
			count, err := r.TokenCount(t.Context(), "text")
			if (err != nil) != (tc.count < 0) || (err == nil && count != tc.count) {
				t.Fatalf("count=%d error=%v", count, err)
			}
			ctx, cancel := context.WithCancel(t.Context())
			cancel()
			if _, err := r.TokenCount(ctx, "text"); err != context.Canceled {
				t.Fatalf("canceled count: %v", err)
			}
		})
	}
}

func TestNativeTokenInputEscaping(t *testing.T) {
	const text = "<|user|>\nif a < b && b > 0 {\tprintln(\"Olá!\") }\u2028\x00\xff"
	for _, batch := range []bool{false, true} {
		r := llamaServerRunner{client: &http.Client{Transport: nativeReplyFixture(func(req *http.Request) (*http.Response, error) {
			body, err := io.ReadAll(req.Body)
			if err != nil || req.ContentLength != int64(len(body)) || !bytes.Contains(body, []byte("<|user|>")) {
				t.Fatalf("length=%d, body=%q, error=%v", req.ContentLength, body, err)
			}
			var input struct {
				Content    string
				Contents   []string
				AddSpecial bool `json:"add_special"`
				CountOnly  bool `json:"count_only"`
			}
			if err := json.Unmarshal(body, &input); err != nil {
				t.Fatal(err)
			}
			want := strings.ToValidUTF8(text, "\ufffd")
			reply := `{"count":1}`
			if batch {
				if len(input.Contents) != 2 || input.Contents[0] != want || input.Contents[1] != "" {
					t.Fatalf("changed batch: %+v", input)
				}
				reply = `{"tokens_batch":[[1],[]]}`
			} else if input.Content != want || !input.AddSpecial || !input.CountOnly {
				t.Fatalf("changed count request: %+v", input)
			}
			return &http.Response{StatusCode: 200, ContentLength: int64(len(reply)), Body: io.NopCloser(strings.NewReader(reply))}, nil
		})}}
		if batch {
			if _, err := r.TokenizeBatch(t.Context(), []string{text, ""}); err != nil {
				t.Fatal(err)
			}
		} else if n, err := r.CompletionTokenCount(t.Context(), text, ""); err != nil || n != 1 {
			t.Fatalf("count=%d err=%v", n, err)
		}
	}
}

func BenchmarkNativeTokenCountInput(b *testing.B) {
	for _, tc := range []struct {
		name, text, reply string
	}{
		{"short", "Hello", `{"count":1}`},
		{"prose", strings.Repeat("Review the last set of changes. ", 8192), `{"count":63000}`},
		{"code", strings.Repeat("if i < n && j > 0 {\n    save(\"Olá!\")\n}\n", 6144), `{"count":96000}`},
		{"legacy", "a small prompt", `{"tokens":[` + strings.Repeat("12345,", 511) + "0]}"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			r := llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(tc.reply)}}
			b.ReportAllocs()
			for b.Loop() {
				if n, err := r.CompletionTokenCount(b.Context(), tc.text, ""); err != nil || n <= 0 {
					b.Fatal(n, err)
				}
			}
		})
	}
}
