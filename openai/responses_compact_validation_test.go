package openai

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestSummaryRejectsAmbiguousSelection(t *testing.T) {
	plan, err := PrepareStandaloneCompaction([]byte(`{"model":"test","input":[{"role":"user","content":"keep"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	for _, args := range []string{
		`{"summary":"ok","retain_item_ids":["item_000001"],"retain_item_ids":[]}`,
		`{"summary":"ok","retain_item_id":["item_000001"]}`,
		`{"summary":"ok","retain_item_ids":[],"retain_items":["item_000001"]}`,
		`{"summary":"ok","retain_item_ids":[null]}`,
		`{"summary":"ok","summary":"other","retain_item_ids":[]}`,
	} {
		body, err := json.Marshal(map[string]any{"output": []any{map[string]any{"type": "function_call", "name": CreateSummaryToolName, "arguments": args}}})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := plan.Complete(body); err == nil {
			t.Errorf("accepted ambiguous summary: %s", args)
		}
	}
	valid := compactionResponseBody(t, map[string]any{"summary": "ok", "retain_item_ids": []string{}})
	mixed := strings.Replace(string(valid), `"output":[`, `"output":[{"type":"function_call","name":"other","arguments":"{}"},`, 1)
	if _, err := plan.Complete([]byte(mixed)); err == nil {
		t.Error("accepted a second tool call")
	}
	if _, err := plan.Complete(valid); err != nil {
		t.Fatalf("repair failed: %v", err)
	}
}

func BenchmarkSummaryTranscript(b *testing.B) {
	block := `{"role":"user","content":"` + strings.Repeat("x", 256) + `"}`
	image := `{"role":"user","content":[{"type":"input_image","image_url":"` + compactionTestPNG + `"}]}`
	plan, err := PrepareStandaloneCompaction([]byte(`{"model":"test","input":[` + strings.Repeat(block+",", 512) + image + `]}`))
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := plan.SummaryRequest(""); err != nil {
			b.Fatal(err)
		}
	}
}
