package llm

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
)

func documentRunner(rows int, tokenize bool, inspect func(*http.Request)) *llamaServerRunner {
	r := packedReplyRunner(rows, "")
	wire := packedReplyFixture(rows, 4)
	if tokenize {
		wire = `{"tokens_batch":[` + strings.Repeat("[7],", rows-1) + "[7]]}"
	}
	r.client.Transport = nativeReplyFixture(func(req *http.Request) (*http.Response, error) {
		if req.URL.Path == "/health" {
			return batchReplyTransport(`{"status":"ok"}`, false)(req)
		}
		inspect(req)
		return tokenBatchReply(wire).RoundTrip(req)
	})
	return r
}

func TestNativeDocumentWire(t *testing.T) {
	for _, middle := range []string{"", "ação 🙂", "<&>", "\n", "\t", "\x00", "\x1f", `"`, `\`, "\u2028", "\u2029", "\xff"} {
		text := strings.Repeat("a", 4097) + middle + strings.Repeat("b", 4095)
		inputs := []string{"", "Ação", text, "<&>"}
		for _, mode := range []string{"single", "embed", "tokenize"} {
			for _, raw := range []bool{false, true} {
				var want bytes.Buffer
				enc := json.NewEncoder(&want)
				enc.SetEscapeHTML(mode == "single")
				var input any = newNativeEmbeddingRequest(inputs, raw)
				if mode == "single" {
					input = newNativeEmbeddingRequest(text, raw)
				} else if mode == "tokenize" {
					input = map[string][]string{"contents": inputs}
				}
				if err := enc.Encode(input); err != nil {
					t.Fatal(err)
				}
				want.Truncate(want.Len() - 1)
				rows := len(inputs)
				if mode == "single" {
					rows = 1
				}
				calls := 0
				r := documentRunner(rows, mode == "tokenize", func(req *http.Request) {
					calls++
					if req.GetBody == nil || req.ContentLength != int64(want.Len()) {
						t.Fatalf("%s %q: missing length or replay", mode, middle)
					}
					replay, err := req.GetBody()
					if err != nil {
						t.Fatal(err)
					}
					defer replay.Close()
					for _, source := range []io.Reader{req.Body, replay} {
						body, err := io.ReadAll(source)
						if err != nil || !bytes.Equal(body, want.Bytes()) {
							t.Fatalf("%s %q raw=%v: wire changed: %v", mode, middle, raw, err)
						}
					}
				})
				r.rawEmbeddings = raw
				var err error
				switch mode {
				case "single":
					_, _, err = r.Embedding(t.Context(), text, nil)
				case "embed":
					_, _, err = r.EmbeddingBatch(t.Context(), inputs)
				case "tokenize":
					_, err = r.TokenizeBatch(t.Context(), inputs)
				}
				if err != nil || calls != 1 {
					t.Fatalf("%s %q: calls=%d: %v", mode, middle, calls, err)
				}
			}
		}
	}
}

func BenchmarkNativeDocumentWire(b *testing.B) {
	for _, tc := range []struct {
		name         string
		rows, repeat int
		line         string
	}{
		{"embed", 16, 128, "Em cada etapa revisamos o histórico e a decisão. "},
		{"tokenize", 32, 128, "Here is a sample of source content for indexation. "},
		{"single", 1, 2048, "Em cada etapa revisamos o histórico e a decisão. "},
		{"singleAscii", 1, 2048, "Here is a sample of source content for indexation. "},
		{"code", 16, 128, "func main() { print(\"ação\") }\n"},
		{"small", 8, 1, "Olá"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			inputs := make([]string, tc.rows)
			for i := range inputs {
				inputs[i] = strings.Repeat(tc.line, tc.repeat) + strings.Repeat("a", i)
			}
			r := documentRunner(tc.rows, tc.name == "tokenize", func(req *http.Request) {
				if _, err := io.Copy(io.Discard, req.Body); err != nil {
					b.Fatal(err)
				}
			})
			b.ReportAllocs()
			for b.Loop() {
				var err error
				switch {
				case tc.rows == 1:
					_, _, err = r.Embedding(b.Context(), inputs[0], nil)
				case tc.name == "tokenize":
					_, err = r.TokenizeBatch(b.Context(), inputs)
				default:
					_, _, err = r.EmbeddingBatch(b.Context(), inputs)
				}
				if err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
