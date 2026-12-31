package llm

import (
	"bytes"
	"encoding/json"
	"math"
	"net/http"
	"strings"
	"testing"
)

func TestNativeDetokenizeWire(t *testing.T) {
	many := make([]int, 65537)
	for i := range many {
		many[i] = (i * 7) % 256000
	}
	for _, ids := range [][]int{nil, {}, {1}, {-1, 0, 1, 300000000, math.MaxInt, math.MinInt}, many} {
		expected, err := json.Marshal(map[string][]int{"tokens": ids})
		if err != nil {
			t.Fatal(err)
		}
		if got := encodeNativeDetokenize(ids); !bytes.Equal(got, expected) {
			t.Fatalf("%d ids changed on wire", len(ids))
		}
	}
}

func TestNativeDetokenizeDecimalBoundaries(t *testing.T) {
	// Exercise the leading and zero-padded groups independently, including
	// transitions to values that require the general integer formatter.
	ids := []int{math.MinInt, -9, 0, 9, 10, 99, 100, 999, 1000, 999999, 1000000, math.MaxInt}
	for i := range 1000 {
		ids = append(ids, i, i*1000, i*1000+7, i*1000+99, i*1000+999, 1000+i, 99000+i, 999000+i)
	}
	want, err := json.Marshal(map[string][]int{"tokens": ids})
	if err != nil {
		t.Fatal(err)
	}
	if got := encodeNativeDetokenize(ids); !bytes.Equal(got, want) {
		t.Fatal("changed token IDs in /detokenize request")
	}
}

func BenchmarkNativeDetokenizeWire(b *testing.B) {
	for _, tc := range []struct {
		name         string
		count, vocab int
	}{
		{"short", 16, 256},
		{"32k-vocab", 8192, 32000},
		{"256k-vocab", 32768, 256000},
	} {
		b.Run(tc.name, func(b *testing.B) {
			ids := make([]int, tc.count)
			for i := range ids {
				ids[i] = i * 7919 % tc.vocab
			}
			b.ReportAllocs()
			for b.Loop() {
				if len(encodeNativeDetokenize(ids)) == 0 {
					b.Fatal("empty request")
				}
			}
		})
	}
}

func TestNativeDetokenizeText(t *testing.T) {
	for _, body := range []string{
		`{"content":""}`, `{"content":"x\t\\\n\"Olá\""}`, `{"content":"\u1234\uD800"}`, `{"content":"a","content":"b"}`,
		`{"content":"\n\b\f\/\\\"\r\t"}`, `{"content":"\nend\u00a9"}`, `{"content":"\n","content":"other"}`,
		`{"content":"` + string([]byte{255}) + `"}`, `{"content":"` + strings.Repeat("a\\n", 64000) + `"}`,
	} {
		var expected struct{ Content string }
		if err := json.Unmarshal([]byte(body), &expected); err != nil {
			t.Fatal(err)
		}
		r := &llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(body)}}
		got, err := r.Detokenize(t.Context(), nil)
		if err != nil || got != expected.Content {
			t.Fatalf("len=%d got %d, %v", len(expected.Content), len(got), err)
		}
	}
	for _, body := range []string{`{"content":"\x"}`, `{"content":"bad"}{}`, `{"content":"a\n","error":"failed"}`, `{"content":""}` + "oops",
		`{"content":"\n\"}`, `{"content":"a` + "\n" + `b"}`, `{"content":"\n\0"}`} {
		r := &llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(body)}}
		if _, err := r.Detokenize(t.Context(), nil); err == nil {
			t.Errorf("accepted %q", body)
		}
	}
}

func TestNativeReplyLongTextValidation(t *testing.T) {
	for _, n := range []int{4095, 4096, 4103} {
		raw := []byte(strings.Repeat(" ", n))
		copy(raw[16:], "Português 日本語 👋")
		for i := range 16 {
			for _, pos := range []int{i, n - 1 - i} {
				for c := range 128 {
					raw[pos] = byte(c)
					text, ok := nativeReplyText(raw)
					want := c >= ' ' && c != '"' && c != '\\'
					if ok != want || ok && text != string(raw) {
						t.Fatalf("n=%d offset=%d byte=%#x accepted=%t", n, pos, c, ok)
					}
				}
				raw[pos] = ' '
			}
		}
	}
}

func TestNativeTemplateAndTextOutliveReply(t *testing.T) {
	text := strings.Repeat("Olá\\n", 8192)
	r := &llamaServerRunner{port: 21434, client: &http.Client{Transport: tokenBatchReply(`{"prompt":"` + text + `"}`)}}
	prompt, err := r.ApplyChatTemplate(t.Context(), ChatRequest{})
	if err != nil {
		t.Fatal(err)
	}
	r.client.Transport = tokenBatchReply(`{"content":"` + strings.Repeat("b", 8192) + `"}`)
	got, err := r.Detokenize(t.Context(), []int{3})
	if err != nil {
		t.Fatal(err)
	}
	r.client.Transport = tokenBatchReply(`{"content":"` + strings.Repeat("z", 8192) + `","error":"fail"}`)
	if _, err := r.Detokenize(t.Context(), nil); err == nil {
		t.Fatal("lost trailing error")
	}
	if prompt != strings.Repeat("Olá\n", 8192) || got != strings.Repeat("b", 8192) {
		t.Fatal("runner reused a published string")
	}
	r.client.Transport = tokenBatchReply(`{"prompt":"a\n","error":"fail"}`)
	if _, err := r.ApplyChatTemplate(t.Context(), ChatRequest{}); err == nil {
		t.Fatal("lost trailing template error")
	}
}

func BenchmarkNativeRenderedTemplate(b *testing.B) {
	text := strings.Repeat("Olá\\n", 8192)
	r := &llamaServerRunner{port: 21434, client: &http.Client{Transport: tokenBatchReply(`{"prompt":"` + text + `"}`)}}
	b.ReportAllocs()
	for b.Loop() {
		if prompt, err := r.ApplyChatTemplate(b.Context(), ChatRequest{}); err != nil || len(prompt) != 40960 {
			b.Fatal(len(prompt), err)
		}
	}
}

// Keep the request small to isolate decoding large /apply-template replies
// from the cost of encoding the history in BenchmarkNativeCountedChat.
func BenchmarkNativeCountedReply(b *testing.B) {
	for _, tc := range []struct{ name, chunk string }{
		{"prose", "A long history of questions and answers. "},
		{"code", "func f() string { return \"Olá\" }\n"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			text := strings.Repeat(tc.chunk, 4096)
			quoted, err := json.Marshal(text)
			if err != nil {
				b.Fatal(err)
			}
			r := countedChatRunner(`{"prompt":`+string(quoted)+`,"token_count":32768}`, nil)
			b.SetBytes(int64(len(quoted)))
			b.ReportAllocs()
			for b.Loop() {
				prompt, n, err := r.ApplyChatTemplateWithTokenCount(b.Context(), ChatRequest{})
				if err != nil || n != 32768 || len(prompt) != len(text) {
					b.Fatal(len(prompt), n, err)
				}
			}
		})
	}
}

func BenchmarkNativeDetokenize(b *testing.B) {
	for _, tc := range []struct {
		name  string
		count int
		unit  string
	}{{"short", 8, "abc "}, {"rag", 8192, "Olá "}, {"code", 32000, "a\\n "}} {
		b.Run(tc.name, func(b *testing.B) {
			ids := make([]int, tc.count)
			for i := range ids {
				ids[i] = (i * 7919) % 160000
			}
			r := &llamaServerRunner{port: 21434, client: &http.Client{Transport: tokenBatchReply(`{"content":"` + strings.Repeat(tc.unit, tc.count) + `"}`)}}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := r.Detokenize(b.Context(), ids); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
