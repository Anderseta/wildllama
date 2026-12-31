package server

import (
	"reflect"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

func TestLogprobByteOwnership(t *testing.T) {
	a := llm.TokenLogprob{Token: "ação", Logprob: -0.5}
	b := llm.TokenLogprob{Token: "\ufffd", Bytes: []int{240, 159}, Logprob: -2}
	c := llm.TokenLogprob{Token: "end", Bytes: []int{}, Logprob: -3}
	rows := []llm.Logprob{
		{TokenLogprob: a, TopLogprobs: []llm.TokenLogprob{b, a, c}},
		{TokenLogprob: b, TopLogprobs: []llm.TokenLogprob{a}},
		{TokenLogprob: c},
		{},
	}
	got := toAPILogprobs(rows)
	for i := range rows {
		one := toAPILogprobs(rows[i : i+1])
		if !reflect.DeepEqual(one[0], got[i]) {
			t.Fatalf("single/batch mismatch: %+v %+v", one, got[i])
		}
	}
	want := []int{97, 195, 167, 195, 163, 111}
	if !reflect.DeepEqual(got[0].Bytes, want) || !reflect.DeepEqual(got[0].TopLogprobs[0].Bytes, b.Bytes) ||
		got[2].Bytes == nil || got[3].Bytes != nil || got[2].TopLogprobs != nil {
		t.Fatalf("incorrect token bytes: %+v", got)
	}
	got[0].Bytes = append(got[0].Bytes, 0)
	got[0].TopLogprobs[1].Bytes = append(got[0].TopLogprobs[1].Bytes, 0)
	got[0].TopLogprobs = append(got[0].TopLogprobs, api.TokenLogprob{})
	if !reflect.DeepEqual(got[1].TopLogprobs[0].Bytes, want) || got[0].TopLogprobs[1].Bytes[0] != 97 {
		t.Fatal("append overwrote a neighboring token")
	}
}

func BenchmarkModelLogprobFrames(b *testing.B) {
	for _, tc := range []struct {
		name      string
		rows, top int
		native    bool
	}{
		{"solo", 1, 0, false}, {"sample", 1, 20, false}, {"batch", 128, 10, false}, {"native", 1, 20, true},
	} {
		b.Run(tc.name, func(b *testing.B) {
			token := llm.TokenLogprob{Token: "ação", Logprob: -0.25}
			if tc.native {
				token.Bytes = stringToByteInts(token.Token)
			}
			rows := make([]llm.Logprob, tc.rows)
			for i := range rows {
				rows[i].TokenLogprob = token
				rows[i].TopLogprobs = make([]llm.TokenLogprob, tc.top)
				for j := range rows[i].TopLogprobs {
					rows[i].TopLogprobs[j] = token
				}
			}
			b.ReportAllocs()
			for b.Loop() {
				if result := toAPILogprobs(rows); len(result) != tc.rows || len(result[0].Bytes) != 6 {
					b.Fatal("invalid frame")
				}
			}
		})
	}
}
