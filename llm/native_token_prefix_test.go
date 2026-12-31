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

func TestNativeInterleavedTokenPrefixes(t *testing.T) {
	// A row can match the next block of another group even when its first
	// IDs differ. Include such decoys, short rows and several window wraps.
	rows := make([][]int, 40)
	for i := range rows {
		switch i % 5 {
		case 0:
			rows[i] = []int{}
		case 1:
			rows[i] = []int{i}
		default:
			row := make([]int, 600)
			for j := range row {
				row[j] = 123456
			}
			if i%5 == 2 {
				row[0] = 100000
			}
			if i%5 == 3 {
				row[25] = 200000
			}
			row[len(row)-1] = i
			rows[i] = row
		}
	}
	wire, err := json.Marshal(map[string][][]int{"tokens_batch": rows})
	if err != nil {
		t.Fatal(err)
	}
	got, ok := compactTokenBatch(wire, len(rows))
	clear(wire)
	if !ok || !reflect.DeepEqual(got, rows) {
		t.Fatal("interleaved prefixes changed token IDs or row order")
	}
	got[9][0] = -1
	if got[4][0] != 123456 || got[14][0] != 123456 || cap(got[9]) != len(got[9]) {
		t.Fatal("matching rows share writable storage")
	}

	prefix := "[" + strings.Repeat("123456,", 127)
	for _, invalid := range []string{prefix + "01]", prefix + "]", prefix + "1,]", prefix + "1x]"} {
		data := []byte(`{"tokens_batch":[` + prefix + "1],[],[3]," + invalid + "]}")
		if _, ok := compactTokenBatch(data, 4); ok {
			t.Fatalf("accepted invalid tail %q", invalid[len(prefix):])
		}
	}
}

func BenchmarkNativeInterleavedTokenPrefixes(b *testing.B) {
	const rows, tokens = 8, 2048
	for _, groups := range []int{1, 2, 4, rows} {
		b.Run(fmt.Sprintf("groups=%d", groups), func(b *testing.B) {
			batch := make([][]int, rows)
			for i := range batch {
				batch[i] = make([]int, tokens)
				for j := range batch[i] {
					// Common header, group instructions, unique document.
					group := 0
					if j >= 64 {
						group = i % groups
					}
					if j >= 1536 {
						group = i
					}
					batch[i][j] = (j*7919 + group*389) % 151000
				}
			}
			wire, err := json.Marshal(map[string][][]int{"tokens_batch": batch})
			if err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				got, ok := compactTokenBatch(wire, rows)
				if !ok || got[rows-1][1024] != batch[rows-1][1024] {
					b.Fatal("wrong document prefix")
				}
			}
		})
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
