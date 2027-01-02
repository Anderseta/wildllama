package middleware

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"testing"
)

func wireRows(count, width, distinct int, sparse bool) [][]float32 {
	rows := make([][]float32, count)
	for i := range rows {
		row := make([]float32, width)
		for j := range row {
			if !sparse || j%16 == 0 {
				row[j] = float32(math.Sin(float64(j+i%distinct))) * .01
			}
		}
		rows[i] = row
	}
	return rows
}

func TestEmbeddingReuseAcrossFlush(t *testing.T) {
	type item struct {
		Object    string    `json:"object"`
		Embedding []float32 `json:"embedding"`
		Index     int       `json:"index"`
	}
	for _, width := range []int{16, 384, 768, 1536, 2048, 4096, 16384} {
		rows := wireRows(25, width, 2, false)
		rows[2][0] = math.Float32frombits(1 << 31)
		rows[4][width-1] = math.Nextafter32(rows[4][width-1], 0)
		rows[9] = nil
		rows[11] = []float32{}
		rows = append(rows, wireRows(9, width, 1, true)...)
		for _, compat := range []bool{false, true} {
			var expected any = rows
			if compat {
				items := make([]item, len(rows))
				for i, row := range rows {
					items[i] = item{"embedding", row, i}
				}
				expected = items
			}
			want, err := json.Marshal(expected)
			if err != nil {
				t.Fatal(err)
			}
			if compat {
				want = append(want, '\n')
			}
			var got bytes.Buffer
			if err := writeEmbeddingRows(t.Context(), &got, nil, nil, rows, compat, false); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(want, got.Bytes()) {
				t.Fatalf("output changed at width %d compat=%v", width, compat)
			}
		}
	}
}

func BenchmarkEmbeddingReuse(b *testing.B) {
	for _, tc := range []struct {
		distinct, width int
		sparse          bool
	}{{32, 768, false}, {1, 768, false}, {2, 768, false}, {32, 2048, false}, {1, 2048, false}, {32, 768, true}} {
		b.Run(fmt.Sprintf("%dx%d/sparse=%v", tc.distinct, tc.width, tc.sparse), func(b *testing.B) {
			rows := wireRows(32, tc.width, tc.distinct, tc.sparse)
			b.ReportAllocs()
			for b.Loop() {
				if err := writeEmbeddingRows(b.Context(), io.Discard, nil, nil, rows, true, false); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
