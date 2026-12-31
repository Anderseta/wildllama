package llm

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"strconv"
	"strings"
	"testing"

	"golang.org/x/sync/semaphore"

	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
)

func completionTokenFixture(tb testing.TB, count int) ([]int, []byte) {
	tb.Helper()
	ids := make([]int, count)
	for i := range ids {
		ids[i] = (i * 73) % 150001
	}
	wire, err := json.Marshal(map[string][]int{"tokens": ids})
	if err != nil {
		tb.Fatal(err)
	}
	return ids, wire
}

func TestStructuredCompletionTokenForwarding(t *testing.T) {
	const count = 8192
	ids, reply := completionTokenFixture(t, count)
	schema := `{"type":"object","description":"` + strings.Repeat("á <&> ", 1024) + `"}`
	for _, tc := range []struct{ format, grammar, schema string }{
		{"", "", ""},
		{`"json"`, grammarJSON, ""},
		{schema, "", schema},
	} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.URL.Path {
			case "/health":
				io.WriteString(w, `{"status":"ok"}`)
			case "/tokenize":
				w.Header().Set("Content-Length", strconv.Itoa(len(reply)))
				w.Write(reply)
			case "/completion":
				body, err := io.ReadAll(r.Body)
				if err != nil || r.ContentLength != int64(len(body)) || len(r.TransferEncoding) != 0 {
					t.Errorf("bad completion framing: length=%d bytes=%d transfer=%v err=%v", r.ContentLength, len(body), r.TransferEncoding, err)
				}
				var got struct {
					Prompt   []int
					NPredict int `json:"n_predict"`
					Grammar  string
					Schema   json.RawMessage `json:"json_schema"`
					Stop     []string
				}
				if err := json.Unmarshal(body, &got); err != nil || !slices.Equal(got.Prompt, ids) || got.NPredict != 37 || !slices.Equal(got.Stop, []string{"<&>"}) {
					t.Errorf("completion prompt or options changed: %v", err)
				}
				if got.Grammar != tc.grammar || string(got.Schema) != tc.schema {
					t.Error("changed grammar or schema")
				}
				io.WriteString(w, "data: {\"stop\":true}\n\n")
			default:
				http.NotFound(w, r)
			}
		}))
		runner := llamaServerRunner{
			port: srv.Listener.Addr().(*net.TCPAddr).Port, client: srv.Client(), sem: semaphore.NewWeighted(1),
			options: api.Options{Runner: api.Runner{NumCtx: count + 37}},
			launch:  llamaServerLaunchConfig{config: LlamaServerConfig{ContextShift: true}},
		}
		opts := api.DefaultOptions()
		opts.NumPredict, opts.Stop = 200, []string{"<&>"}
		req := CompletionRequest{Prompt: "input", Options: &opts, Format: json.RawMessage(tc.format)}
		err := runner.Completion(t.Context(), req, func(CompletionResponse) {})
		srv.Close()
		if err != nil {
			t.Fatal(err)
		}
	}
}

func BenchmarkStructuredCompletionForwarding(b *testing.B) {
	const count = 65536
	_, reply := completionTokenFixture(b, count)
	transport := nativeReplyFixture(func(r *http.Request) (*http.Response, error) {
		var body []byte
		switch r.URL.Path {
		case "/health":
			body = []byte(`{"status":"ok"}`)
		case "/tokenize":
			body = reply
		case "/completion":
			n, err := io.Copy(io.Discard, io.LimitReader(r.Body, r.ContentLength+1))
			if err != nil || n != r.ContentLength || n <= int64(len(reply)) {
				b.Fatalf("length=%d bytes=%d err=%v", r.ContentLength, n, err)
			}
			body = []byte("data: {\"stop\":true}\n\n")
		default:
			b.Fatal(r.URL)
		}
		return &http.Response{StatusCode: 200, ContentLength: int64(len(body)), Body: io.NopCloser(bytes.NewReader(body))}, nil
	})
	runner := llamaServerRunner{
		client: &http.Client{Transport: transport}, sem: semaphore.NewWeighted(1),
		options: api.Options{Runner: api.Runner{NumCtx: count + 37}},
		launch:  llamaServerLaunchConfig{config: LlamaServerConfig{ContextShift: true}},
	}
	for _, tc := range []struct{ name, format string }{
		{"plain", ""},
		{"json", `"json"`},
		{"schema", `{"type":"string","description":"` + strings.Repeat("x", 4096) + `"}`},
	} {
		b.Run(tc.name, func(b *testing.B) {
			opts := api.DefaultOptions()
			req := CompletionRequest{Prompt: strings.Repeat("a ", count), Options: &opts, Format: json.RawMessage(tc.format)}
			b.ReportAllocs()
			for b.Loop() {
				if err := runner.Completion(b.Context(), req, func(CompletionResponse) {}); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestTruncatedCompletionTokenOrder(t *testing.T) {
	const ctxLen = 4096
	ids, wire := completionTokenFixture(t, 8192)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if _, err := io.Copy(io.Discard, r.Body); err != nil {
			t.Error(err)
			return
		}
		w.Header().Set("Content-Length", strconv.Itoa(len(wire)))
		w.Write(wire)
	}))
	defer srv.Close()
	for _, bos := range []bool{false, true} {
		runner := &llamaServerRunner{
			client:   srv.Client(),
			port:     srv.Listener.Addr().(*net.TCPAddr).Port,
			options:  api.Options{Runner: api.Runner{NumCtx: ctxLen}},
			metadata: loadTestGGUF(t, gguftest.KV{"general.architecture": "llama", "tokenizer.ggml.add_bos_token": bos}),
			launch:   llamaServerLaunchConfig{config: LlamaServerConfig{ContextShift: true}},
		}
		for _, keep := range []int{-1, 0, 1, 971, ctxLen - 2, ctxLen - 1, ctxLen + 10} {
			opts := api.DefaultOptions()
			opts.NumKeep = keep
			got, err := runner.completionPromptForRequest(t.Context(), CompletionRequest{Prompt: strings.Repeat("x", ctxLen), Options: &opts, Truncate: true, Shift: true})
			if err != nil {
				t.Fatal(err)
			}
			submission, err := encodeNativeCompletion(llamaServerCompletionRequest{Prompt: got, NPredict: 37})
			if err != nil {
				t.Fatal(err)
			}
			var delivered struct {
				Prompt   []int
				NPredict int `json:"n_predict"`
			}
			if err := json.Unmarshal(submission.Bytes(), &delivered); err != nil {
				t.Fatal(err)
			}
			prefix := keep
			if prefix < 0 || prefix >= ctxLen-1 {
				prefix = ctxLen - 1
			} else if bos {
				prefix++
			}
			n := contextShiftPromptLimit(ctxLen, prefix)
			want := slices.Concat(ids[:prefix], ids[len(ids)-(n-prefix):])
			if delivered.NPredict != 37 || !slices.Equal(delivered.Prompt, want) {
				t.Fatalf("num_keep=%d bos=%t: expected %d exact IDs, got %d", keep, bos, len(want), len(delivered.Prompt))
			}
		}
	}
}

func TestCompactKeepEndsBoundaries(t *testing.T) {
	// Exercise blocks ending on a separator, spanning the middle of a
	// nine-digit ID, and adjacent to the single removed token.
	for _, pattern := range [][]int{{0, 9}, {100000000, 999999999}, {9, 10, 12345, 99, 123456789, 0}} {
		ids := make([]int, 4097)
		for i := range ids {
			ids[i] = pattern[i%len(pattern)]
		}
		wire, err := json.Marshal(map[string][]int{"tokens": ids})
		if err != nil {
			t.Fatal(err)
		}
		for _, keep := range []int{0, 1, 31, 32, 33, 1500, 4064, 4096} {
			for _, tail := range []int{0, 1, 31, 32, 33, 1500, len(ids) - keep - 1} {
				if keep+tail >= len(ids) {
					continue
				}
				got := compactCompletionTokens(bytes.Clone(wire)).keepEnds(keep, tail)
				retained := append(slices.Clone(ids[:keep:keep]), ids[len(ids)-tail:]...)
				want, err := json.Marshal(map[string][]int{"tokens": retained})
				if err != nil || !bytes.Equal(got, want) {
					t.Fatalf("pattern=%v keep=%d tail=%d changed token IDs: %v", pattern, keep, tail, err)
				}
			}
		}
	}
}

func BenchmarkNativeTruncationWire(b *testing.B) {
	_, reply := completionTokenFixture(b, 65536)
	for _, tc := range []struct{ keep, tail int }{{0, 4096}, {1000, 29196}, {59391, 0}} {
		b.Run(fmt.Sprintf("keep%d-tail%d", tc.keep, tc.tail), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				body, err := readNativeReply(bytes.NewReader(reply), int64(len(reply)))
				if err != nil {
					b.Fatal(err)
				}
				parsed, err := parseTokenizeResponse(body, true)
				if err != nil || parsed.count != 65536 || parsed.compact == nil {
					b.Fatal("invalid token reply", err)
				}
				prompt := parsed.compact.keepEnds(tc.keep, tc.tail)
				wire, err := encodeNativeCompletion(llamaServerCompletionRequest{Prompt: prompt, NPredict: 256})
				if err != nil || wire.Len() <= len(prompt) {
					b.Fatal("invalid completion request", err)
				}
			}
		})
	}
}

func BenchmarkTruncatedCompletion(b *testing.B) {
	previous := slog.SetLogLoggerLevel(slog.LevelError)
	b.Cleanup(func() { slog.SetLogLoggerLevel(previous) })
	const count = 65536
	_, reply := completionTokenFixture(b, count)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Length", strconv.Itoa(len(reply)))
		w.Write(reply)
	}))
	b.Cleanup(srv.Close)
	for _, ctxLen := range []int{8192, 59392, count + 1} {
		b.Run(fmt.Sprintf("ctx=%d", ctxLen), func(b *testing.B) {
			runner := &llamaServerRunner{
				port:    srv.Listener.Addr().(*net.TCPAddr).Port,
				options: api.Options{Runner: api.Runner{NumCtx: ctxLen}},
				launch:  llamaServerLaunchConfig{config: LlamaServerConfig{ContextShift: true}},
			}
			opts := api.DefaultOptions()
			opts.NumKeep = 1000
			input := CompletionRequest{Prompt: strings.Repeat("a", ctxLen), Options: &opts, Truncate: true, Shift: true}
			b.ReportAllocs()
			for b.Loop() {
				p, err := runner.completionPromptForRequest(b.Context(), input)
				if err != nil {
					b.Fatal(err)
				}
				wire, err := encodeNativeCompletion(llamaServerCompletionRequest{Prompt: p, NPredict: 37})
				if err != nil || !bytes.Contains(wire.Bytes(), []byte("\"n_predict\":37")) {
					b.Fatal("bad completion", err)
				}
			}
		})
	}
}
