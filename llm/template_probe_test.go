package llm

import (
	"context"
	"errors"
	"strings"
	"testing"
)

func TestReadTemplateProbeRequiresOneResultPerAttempt(t *testing.T) {
	const valid = "{\"prompt\":\"\"}\n{\"rejected\":true}\n{\"prompt\":\"hi\"}\n"
	last := 0
	result, err := readTemplateProbe(t.Context(), strings.NewReader(valid), 3, func(n int) { last = n })
	if err != nil || last != 3 || len(result) != 3 || result[0].Rejected || !result[1].Rejected || result[2].Prompt != "hi" {
		t.Fatalf("results %v, progress %d, error %v", result, last, err)
	}
	for _, input := range []string{"", "null", "{}", "{\"prompt\":null}", "{\"rejected\":false}", "{\"prompt\":\"test\",\"rejected\":true}", "{\"prompt\":3}", valid} {
		result, err := readTemplateProbe(t.Context(), strings.NewReader(input), 1, nil)
		if err == nil || len(result) > 0 {
			t.Fatalf("accepted %q: %v", input, result)
		}
	}
}

func TestTemplateProbeStopsOnCancel(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	last := 0
	got, err := readTemplateProbe(ctx, strings.NewReader(strings.Repeat("{\"prompt\":\"test\"}\n", 3)), 3, func(n int) { last = n; cancel() })
	if !errors.Is(err, context.Canceled) || got != nil || last != 1 {
		t.Fatalf("got %v, last %d: %v", got, last, err)
	}
	if _, err := ProbeChatTemplate(ctx, "", nil, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled before helper lookup: %v", err)
	}
}
