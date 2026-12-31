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

func TestNativeDetokenizeText(t *testing.T) {
	for _, body := range []string{
		`{"content":""}`, `{"content":"x\t\\\n\"Olá\""}`, `{"content":"\u1234\uD800"}`, `{"content":"a","content":"b"}`,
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
	for _, body := range []string{`{"content":"\x"}`, `{"content":"bad"}{}`, `{"content":"a\n","error":"failed"}`, `{"content":""}` + "oops"} {
		r := &llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(body)}}
		if _, err := r.Detokenize(t.Context(), nil); err == nil {
			t.Errorf("accepted %q", body)
		}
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
			r := &llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(`{"content":"` + strings.Repeat(tc.unit, tc.count) + `"}`)}}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := r.Detokenize(b.Context(), ids); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
