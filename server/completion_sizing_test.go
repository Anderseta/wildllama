package server

import (
	"context"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

type sizingCompletionRunner struct {
	mockRunner
	prepares, counts int
}

func (s *sizingCompletionRunner) PrepareCompletionPrompt(_ context.Context, _ string, _ string, _ bool) (int, *llm.PreparedCompletionPrompt, error) {
	s.prepares++
	return 25, new(llm.PreparedCompletionPrompt), nil
}

func (s *sizingCompletionRunner) CompletionTokenCount(context.Context, string, string) (int, error) {
	s.counts++
	return 11, nil
}

func TestCompletionSizingOnlyPreparesFullText(t *testing.T) {
	for _, tc := range []struct {
		allowed, media, prepared bool
	}{{true, false, true}, {true, true, false}, {false, false, false}} {
		r := new(sizingCompletionRunner)
		messages := []api.Message{{Role: "user", Content: "first"}, {Role: "user", Content: "last"}}
		if tc.media {
			messages[0].Images = []api.ImageData{{1, 2}}
		}
		var sizing completionSizing
		count := sizing.counter(r, "", messages, true, tc.allowed)
		n, err := count(t.Context(), "full")
		if err != nil || (sizing.prepared != nil) != tc.prepared || (n == 25) != tc.prepared {
			t.Fatalf("case=%+v count=%d err=%v", tc, n, err)
		}
		for range 2 {
			if n, err := count(t.Context(), "short"); n != 11 || err != nil || sizing.prepared != nil {
				t.Fatalf("incorrect shortened prompt replay count=%d err=%v", n, err)
			}
		}
		if r.prepares+r.counts != 3 || r.prepares > 1 {
			t.Fatalf("duplicate sizing: %+v", tc)
		}
	}
}
