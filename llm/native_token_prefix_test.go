package llm

import (
	"encoding/json"
	"fmt"
	"net/http"
	"reflect"
	"strings"
	"testing"
)

func TestNativeBatchTokenPrefixes(t *testing.T) {
	// Vary where the block boundary lands inside a multi-digit ID.
	for n := 15; n <= 80; n++ {
		prefix := "[" + strings.Repeat("123456,", n)
		wire := []byte(`{"tokens_batch":[` + prefix + "987654321,0]," + prefix + "987654320]," +
			prefix + "987654320]," + prefix + "9876,1],[]," + prefix + "0]]}")
		var want struct {
			Rows [][]int `json:"tokens_batch"`
		}
		if err := json.Unmarshal(wire, &want); err != nil {
			t.Fatal(err)
		}
		got, ok := compactTokenBatch(wire, len(want.Rows))
		clear(wire)
		if !ok || !reflect.DeepEqual(got, want.Rows) {
			t.Fatalf("wrong IDs after %d shared tokens", n)
		}
		got[1][0] = -1
		if got[0][0] != 123456 || got[2][0] != 123456 || len(got[1]) != cap(got[1]) {
			t.Fatalf("rows share writable prefix storage at %d tokens", n)
		}
	}
}

func TestNativeBatchTokenPrefixTail(t *testing.T) {
	// The last shared comma is exactly at the end of the second block.
	prefix := "[" + strings.Repeat("1234,", 51)
	for _, tail := range []string{"", "01", "1,", "null", "1 2", "1.5", ",2", "3],["} {
		wire := `{"tokens_batch":[` + prefix + "1]," + prefix + tail + "]]}"
		r := llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(wire)}}
		if rows, err := r.TokenizeBatch(t.Context(), []string{"a", "b"}); err == nil || rows != nil {
			t.Fatalf("accepted invalid suffix %q", tail)
		}
	}
	for _, tail := range []string{"-2", " 4", "1500000000"} {
		wire := `{"tokens_batch":[` + prefix + "1]," + prefix + tail + "]]}"
		r := llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(wire)}}
		var want struct {
			Rows [][]int `json:"tokens_batch"`
		}
		if err := json.Unmarshal([]byte(wire), &want); err != nil {
			t.Fatal(err)
		}
		if rows, err := r.TokenizeBatch(t.Context(), []string{"a", "b"}); err != nil || !reflect.DeepEqual(rows, want.Rows) {
			t.Fatalf("incorrect fallback for suffix %q: %v", tail, err)
		}
	}
}

func BenchmarkNativeBatchTokenPrefixes(b *testing.B) {
	const rows, tokens = 8, 1024
	for _, shared := range []int{0, 256, 768, 1023} {
		inputs := make([]string, rows)
		batch := make([][]int, rows)
		for i := range batch {
			inputs[i] = fmt.Sprintf("document %d", i)
			batch[i] = make([]int, tokens)
			for j := range batch[i] {
				id := (j * 7919) % 151000
				if j >= shared {
					id = (id + i*389) % 151000
				}
				batch[i][j] = id
			}
		}
		wire, err := json.Marshal(map[string][][]int{"tokens_batch": batch})
		if err != nil {
			b.Fatal(err)
		}
		r := llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(wire)}}
		b.Run(fmt.Sprintf("shared=%d", shared), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				got, err := r.TokenizeBatch(b.Context(), inputs)
				if err != nil || len(got) != rows || got[rows-1][tokens-1] != batch[rows-1][tokens-1] {
					b.Fatalf("incorrect final token: %v", err)
				}
			}
		})
	}
}
