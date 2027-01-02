package llm

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"
)

// Follow completion_token_output::probs_vector_to_json. A split UTF-8
// sequence has a printable token label but no visible content yet.
func nativeScoreFixture(chat bool, top int) string {
	frame := compactCompletionFixture
	if chat {
		frame = compactChatFixture
	}
	if top == 0 {
		return frame
	}
	alts := make([]string, top)
	for i := range alts {
		alts[i] = fmt.Sprintf(`{"id":%d,"token":" %c","bytes":[32,%d],"logprob":-%d.125}`, 10+i, 'a'+i, 'a'+i, i+1)
	}
	row := `[{"id":56,"token":"\\xF0\\x9F","bytes":[240,159],"logprob":-2.5e-3,"top_logprobs":[` + strings.Join(alts, ",") + `]}]`
	frame = strings.Replace(frame, "olá 文", "", 1)
	if chat {
		return strings.Replace(frame, `}}],"created"`, `},"logprobs":{"content":`+row+`}}],"created"`, 1)
	}
	return frame[:len(frame)-1] + `,"completion_probabilities":` + row + `}`
}

func TestNativeStreamLogprobs(t *testing.T) {
	for _, chat := range []bool{false, true} {
		check := func(wire string, compact bool) {
			t.Helper()
			var decode func([]byte) bool
			var got, want any
			if chat {
				var event nativeChatEvent
				decode = event.DecodeCompactEvent
				got, want = &event.llamaServerChatResponse, &llamaServerChatResponse{}
			} else {
				var event nativeCompletionEvent
				decode = event.DecodeCompactEvent
				got, want = &event.llamaServerCompletionResponse, &llamaServerCompletionResponse{}
			}
			raw := []byte(wire)
			if decode(raw) != compact {
				t.Fatalf("expected compact=%v for %s", compact, wire)
			}
			if compact {
				if err := json.Unmarshal(raw, want); err != nil {
					t.Fatal(err)
				}
			}
			clear(raw)
			if !reflect.DeepEqual(got, want) {
				t.Fatalf("decoded wrong data or published before fallback for %s: %+v", wire, got)
			}
		}
		for _, top := range []int{1, 5, 20, 21} {
			check(nativeScoreFixture(chat, top), top <= 20)
		}
		wire := nativeScoreFixture(chat, 2)
		check(strings.Replace(wire, `""`, `"\n\""`, 1), true)
		check(strings.Replace(wire, `" a"`, `"文"`, 1), true)
		for _, invalid := range []string{"01", "0x1p2", "NaN", "+1", "1_2", "1e999", "1.", "null", "", "0,0"} {
			check(strings.Replace(wire, "-2.5e-3", invalid, 1), false)
			check(strings.Replace(wire, "-2.125", invalid, 1), false)
		}
		for _, change := range [][2]string{
			{`"id":56`, `"id":01`}, {`"token":" a"`, `"token":"\q"`},
			{"[240,159]", "[240,]"}, {"[32,98]", "[32,null]"},
			{`"logprob"`, `"prob"`}, {`"top_logprobs"`, `"top_probs"`},
			{"-2.125", `-2.125,"unexpected":1`}, {`}]}]`, `}]}`},
		} {
			check(strings.Replace(wire, change[0], change[1], 1), false)
		}
		check(wire[:len(wire)-1]+`,"error":"failed"}`, false)
		check(wire+"{}", false)
	}
}

func TestNativeScoreStorageAcrossEvents(t *testing.T) {
	var event nativeCompletionEvent
	var old []Logprob
	for _, top := range []int{20, 1, 3, 20} {
		raw := []byte(nativeScoreFixture(false, top))
		if top == 1 {
			raw = []byte(strings.ReplaceAll(string(raw), "[32,97]", "[1,2,3,4,5,6,7,8,9,10,11,12]"))
		}
		if !event.DecodeCompactEvent(raw) {
			t.Fatalf("failed to read %d alternatives", top)
		}
		clear(raw)
		got := convertLogprobs(event.CompletionProbabilities, true)
		if len(got) != 1 || len(got[0].TopLogprobs) != top {
			t.Fatal("incorrect row size")
		}
		if old == nil {
			old = got
			continue
		}
		for _, item := range append(got[0].TopLogprobs, got[0].TokenLogprob) {
			if len(item.Bytes) != cap(item.Bytes) {
				t.Fatal("overlapping byte capacity")
			}
			clear(item.Bytes)
		}
		if !reflect.DeepEqual(old[0].TopLogprobs[0], TokenLogprob{Token: " a", Bytes: []int{32, 97}, Logprob: -1.125}) ||
			old[0].Logprob != -0.0025 || old[0].Bytes[0] != 240 {
			t.Fatal("later event changed published probabilities")
		}
	}
}

func BenchmarkNativeStreamLogprobs(b *testing.B) {
	const count = 256
	for _, tc := range []struct {
		name string
		chat bool
		top  int
	}{
		{"chatPlain", true, 0},
		{"chatTop5", true, 5},
		{"completionTop20", false, 20},
	} {
		b.Run(tc.name, func(b *testing.B) {
			end := `{"stop":true}`
			if tc.chat {
				end = `{"choices":[{"finish_reason":"stop"}]}`
			}
			r := nativeChunkRunner(strings.Repeat("data: "+nativeScoreFixture(tc.chat, tc.top)+"\n\n", count) + "data: " + end + "\n\n")
			b.ReportAllocs()
			for b.Loop() {
				seen := 0
				observe := func(probs []Logprob) {
					if tc.top > 0 && (len(probs) != 1 || len(probs[0].TopLogprobs) != tc.top || probs[0].Bytes[0] != 240) {
						b.Fatal("incorrect probabilities")
					}
					seen++
				}
				var err error
				if tc.chat {
					err = r.Chat(b.Context(), ChatRequest{Logprobs: tc.top > 0, TopLogprobs: tc.top}, func(resp ChatResponse) {
						if !resp.Done {
							observe(resp.Logprobs)
						}
					})
				} else {
					err = r.Completion(b.Context(), CompletionRequest{Prompt: "hi", Logprobs: true, TopLogprobs: tc.top}, func(resp CompletionResponse) {
						if !resp.Done {
							observe(resp.Logprobs)
						}
					})
				}
				if err != nil || seen != count {
					b.Fatal(seen, err)
				}
			}
		})
	}
}
