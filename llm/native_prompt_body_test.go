package llm

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
)

func TestNativePromptBodyIdentity(t *testing.T) {
	flag := true
	base := strings.Repeat("ação <|assistant|> 🦊 0123456789 ", 350)
	prompts := []string{"", strings.Repeat("x", 8191), strings.Repeat("x", 8192), base, "<user>\n" + base + "\n\"<assistant>\"", "\\\xff\n" + base + "\t\u2028"}
	for _, offset := range []int{254, 255, 256, 257} {
		edge := strings.Repeat("a", offset)
		prompts = append(prompts, edge+"🦊"+base+"🦊"+edge, edge+"\xff"+base+"\x80"+edge)
	}
	for _, marker := range []string{"\n", "\"", "\\", "\u2028", "\u2029", "\xff", "\x00", "\x1f", "☁"} {
		prompts = append(prompts, base+marker+base)
	}
	for _, text := range prompts {
		req := llamaServerCompletionRequest{Prompt: text, BackendSampling: &flag, SpeculativeAdaptive: &flag, JsonSchema: json.RawMessage("{\"prompt\":\"\"}"), Stop: []string{"</s>"}}
		var expected bytes.Buffer
		enc := json.NewEncoder(&expected)
		enc.SetEscapeHTML(false)
		if err := enc.Encode(req); err != nil {
			t.Fatal(err)
		}
		body, err := encodeNativeCompletion(req)
		if err != nil || body.Len() != expected.Len() || !bytes.Equal(body.Bytes(), expected.Bytes()) {
			t.Fatalf("completion changed for %d bytes: %v", len(text), err)
		}
		for range 2 {
			got, err := io.ReadAll(body.reader())
			if err != nil || !bytes.Equal(got, expected.Bytes()) {
				t.Fatalf("completion replay changed for %d bytes: %v", len(text), err)
			}
		}
		for _, special := range []bool{true, false} {
			for _, count := range []bool{true, false} {
				want, err := encodeNativeInput(struct {
					Content string `json:"content"`
					Special bool   `json:"add_special,omitempty"`
					Count   bool   `json:"count_only,omitempty"`
				}{text, special, count})
				if err != nil {
					t.Fatal(err)
				}
				r := llamaServerRunner{client: &http.Client{Transport: nativeReplyFixture(func(req *http.Request) (*http.Response, error) {
					if req.ContentLength != int64(want.Len()) || req.GetBody == nil {
						t.Fatal("token request length or replay lost")
					}
					replay, err := req.GetBody()
					if err != nil {
						t.Fatal(err)
					}
					for _, src := range []io.ReadCloser{req.Body, replay} {
						got, err := io.ReadAll(src)
						src.Close()
						if err != nil || !bytes.Equal(got, want.Bytes()) {
							t.Fatalf("token request changed for %d bytes: %v", len(text), err)
						}
					}
					return &http.Response{StatusCode: 200, Body: http.NoBody}, nil
				})}}
				resp, err := r.requestTokens(t.Context(), text, special, count)
				if err != nil {
					t.Fatal(err)
				}
				resp.Body.Close()
			}
		}
	}
}

func BenchmarkNativePromptBody(b *testing.B) {
	prose := strings.Repeat("The request contains <tags> & ordinary words. ", 5600)
	for _, tc := range []struct{ name, text string }{
		{"short", "Hello"},
		{"8KiB", prose[:8192]},
		{"prose", prose},
		{"template", "<|user|>\n" + prose + "\n<|assistant|>"},
		{"unicode", strings.Repeat("ação 中文 🦊 ", 14000)},
		{"code", strings.Repeat("if x < y {\n  fmt.Println(\"Olá\")\n}\n", 7200)},
	} {
		b.Run("count/"+tc.name, func(b *testing.B) {
			r := llamaServerRunner{client: &http.Client{Transport: nativeReplyFixture(func(req *http.Request) (*http.Response, error) {
				n, err := io.Copy(io.Discard, io.LimitReader(req.Body, req.ContentLength+1))
				req.Body.Close()
				if err != nil || n != req.ContentLength || n <= int64(len(tc.text)) {
					b.Fatalf("body %d: %v", n, err)
				}
				return &http.Response{StatusCode: 200, ContentLength: 11, Body: io.NopCloser(strings.NewReader("{\"count\":1}"))}, nil
			})}}
			b.ReportAllocs()
			for b.Loop() {
				if n, err := r.CompletionTokenCount(b.Context(), tc.text, ""); err != nil || n != 1 {
					b.Fatal(n, err)
				}
			}
		})
		b.Run("generate/"+tc.name, func(b *testing.B) {
			req := llamaServerCompletionRequest{Prompt: tc.text, Stream: true, NPredict: 64}
			b.ReportAllocs()
			for b.Loop() {
				body, err := encodeNativeCompletion(req)
				if err != nil {
					b.Fatal(err)
				}
				n, err := io.Copy(io.Discard, io.LimitReader(body.reader(), int64(body.Len())+1))
				if err != nil || int(n) != body.Len() || int(n) <= len(tc.text) {
					b.Fatalf("body %d: %v", n, err)
				}
			}
		})
	}
}
