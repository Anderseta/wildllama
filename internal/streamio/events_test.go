package streamio

import (
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

type rejectEvent struct{ calls int }

func (e *rejectEvent) UnmarshalJSON(data []byte) error {
	e.calls++
	return errors.New("rejected event")
}

func TestEventDecoderDoesNotRepeatSemanticErrors(t *testing.T) {
	var decoder EventDecoder
	var rejected rejectEvent
	if err := decoder.Decode([]byte(`{"value":"bad"}`), &rejected); err == nil || rejected.calls != 1 {
		t.Fatalf("custom decoder called %d times, err=%v", rejected.calls, err)
	}
	var next struct{ Value string }
	if err := decoder.Decode([]byte(`{"value":"good"}`), &next); err != nil || next.Value != "good" {
		t.Fatal(next, err)
	}
}

func TestEventDecoderJoinedSizeAndBoundaries(t *testing.T) {
	const body = "data: {\n: still running\ndata: \"value\":1\ndata: }\n\ndata: [DONE]\n"
	const size = len("{\n\"value\":1\n}")
	for _, limit := range []int{size - 1, size} {
		scanner := NewLineScanner(strings.NewReader(body), 4, 64)
		var decoder EventDecoder
		var dst map[string]int
		if !scanner.Scan() {
			t.Fatal(scanner.Err())
		}
		got, failed, err := decoder.Read(t.Context(), scanner, &dst, limit)
		if limit < size {
			if err == nil {
				t.Fatal("accepted oversized multi-line event")
			}
			continue
		}
		if err != nil || failed || dst["value"] != 1 || !json.Valid(got) {
			t.Fatalf("event %q failed=%v, err=%v", got, failed, err)
		}
		if !scanner.Scan() {
			t.Fatal("lost next event", scanner.Err())
		}
		got, failed, err = decoder.Read(t.Context(), scanner, &dst, limit)
		if err != nil || failed || string(got) != "[DONE]" {
			t.Fatal(string(got), failed, err)
		}
	}
}
