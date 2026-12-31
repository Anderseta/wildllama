package llm

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestNativeTokenizeOwnedIDs(t *testing.T) {
	// Subsequent calls can overwrite the entire reply buffer.
	ids, wire := completionTokenFixture(t, 8192)
	r := llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(wire)}}
	got, err := r.Tokenize(t.Context(), "first")
	if err != nil || !slices.Equal(got, ids) {
		t.Fatal("first token list", err)
	}
	other := slices.Clone(ids)
	slices.Reverse(other)
	second, err := json.Marshal(map[string][]int{"tokens": other})
	if err != nil {
		t.Fatal(err)
	}
	r.client.Transport = tokenBatchReply(second)
	if count, err := r.TokenCount(t.Context(), "legacy"); count != len(other) || err != nil {
		t.Fatal("count", count, err)
	}
	next, err := r.Tokenize(t.Context(), "second")
	if err != nil || !slices.Equal(next, other) || !slices.Equal(got, ids) {
		t.Fatal("token list changed after buffer reuse", err)
	}
}

func TestNativeTokenizeRejectsLateError(t *testing.T) {
	wire := `{"tokens":[` + strings.Repeat("17,", 2048) + `42],"error":{"code":422,"message":"bad input"}}`
	r := llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(wire)}}
	ids, tokenErr := r.Tokenize(t.Context(), "input")
	n, countErr := r.TokenCount(t.Context(), "input")
	if ids != nil || n != 0 {
		t.Fatal("published partial token results")
	}
	for _, err := range []error{tokenErr, countErr} {
		var status api.StatusError
		if !errors.As(err, &status) || status.StatusCode != 422 || status.ErrorMessage != "bad input" {
			t.Fatalf("lost tokenization error: %v", err)
		}
	}
}

func BenchmarkNativeTokenizeReply(b *testing.B) {
	for _, size := range []int{16, 32768} {
		ids, wire := completionTokenFixture(b, size)
		r := llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(wire)}}
		b.Run(fmt.Sprintf("ids/%d", size), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				got, err := r.Tokenize(b.Context(), "input")
				if err != nil || len(got) != size || got[size-1] != ids[size-1] {
					b.Fatal(len(got), err)
				}
			}
		})
		b.Run(fmt.Sprintf("legacy-count/%d", size), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				got, err := r.TokenCount(b.Context(), "input")
				if err != nil || got != size {
					b.Fatal(got, err)
				}
			}
		})
	}
}
