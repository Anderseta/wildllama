package llm

import (
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"testing"
)

func TestNativeTokenBatchIndependentRows(t *testing.T) {
	for _, length := range []int{0, 1, 7, 1024, 65536} {
		rows := [][]int{{}, {1}, make([]int, length), {12, 34}, {}, {0, 123456789}}
		for i := range rows[2] {
			rows[2][i] = (7919 * i) % 151000
		}
		wire, err := json.Marshal(map[string][][]int{"tokens_batch": rows})
		if err != nil {
			t.Fatal(err)
		}
		got, ok := compactTokenBatch(wire, len(rows))
		clear(wire)
		if !ok || !reflect.DeepEqual(got, rows) {
			t.Fatalf("decoded rows changed for length %d", length)
		}
		for i, row := range got {
			if len(row) != cap(row) {
				t.Fatalf("row %d exposes spare storage", i)
			}
			extended := append(row, -1)
			if extended[len(row)] != -1 || !reflect.DeepEqual(got, rows) {
				t.Fatalf("extending row %d changed another row", i)
			}
		}
	}
}

func TestNativeLogprobRows(t *testing.T) {
	zero, prob, score := 0.0, 0.5, -0.25
	in := []llamaServerTokenProb{
		{Token: "a", Bytes: []int{97}, Prob: &prob, TopProbs: []llamaServerTokenProb{{Token: "a", Prob: &prob}}},
		{Token: "b", Logprob: &score, Prob: &zero},
		{Token: "c", Prob: &zero, TopLogprobs: []llamaServerTokenProb{{Token: "c", Logprob: &score, Bytes: []int{99}}, {Token: "d", Prob: &zero}}, TopProbs: []llamaServerTokenProb{{Token: "ignored"}}},
		{Token: "e", TopLogprobs: []llamaServerTokenProb{}, TopProbs: []llamaServerTokenProb{{Token: "e"}}},
	}
	want := []Logprob{
		{TokenLogprob: TokenLogprob{Token: "a", Bytes: []int{97}, Logprob: math.Log(prob)}, TopLogprobs: []TokenLogprob{{Token: "a", Logprob: math.Log(prob)}}},
		{TokenLogprob: TokenLogprob{Token: "b", Logprob: score}},
		{TokenLogprob: TokenLogprob{Token: "c", Logprob: -math.MaxFloat32}, TopLogprobs: []TokenLogprob{{Token: "c", Logprob: score, Bytes: []int{99}}, {Token: "d", Logprob: -math.MaxFloat32}}},
		{TokenLogprob: TokenLogprob{Token: "e"}, TopLogprobs: []TokenLogprob{{Token: "e"}}},
	}
	got := convertLogprobs(in, true)
	if !reflect.DeepEqual(got, want) || convertLogprobs(nil, true) != nil {
		t.Fatalf("unexpected scores: %#v", got)
	}
	for i, row := range got {
		top := row.TopLogprobs
		extended := append(top, TokenLogprob{Token: "extra"})
		if cap(top) != len(top) || extended[len(top)].Token != "extra" || !reflect.DeepEqual(got, want) {
			t.Fatalf("alternative row %d aliases its neighbor", i)
		}
	}
	for i := range want {
		want[i].TopLogprobs = nil
	}
	if plain := convertLogprobs(in, false); !reflect.DeepEqual(plain, want) {
		t.Fatal("alternatives leaked when disabled")
	}
}

func BenchmarkNativeLogprobRows(b *testing.B) {
	score := -0.25
	for _, shape := range []struct{ rows, top int }{{1, 5}, {8, 5}, {32, 20}} {
		b.Run(fmt.Sprintf("%dx%d", shape.rows, shape.top), func(b *testing.B) {
			input := make([]llamaServerTokenProb, shape.rows)
			for i := range input {
				input[i].Logprob = &score
				input[i].TopLogprobs = make([]llamaServerTokenProb, shape.top)
				for j := range input[i].TopLogprobs {
					input[i].TopLogprobs[j] = llamaServerTokenProb{Token: "word", Logprob: &score}
				}
			}
			b.ReportAllocs()
			for b.Loop() {
				out := convertLogprobs(input, true)
				if len(out) != shape.rows || len(out[shape.rows-1].TopLogprobs) != shape.top {
					b.Fatal("missing alternatives")
				}
			}
		})
	}
}
