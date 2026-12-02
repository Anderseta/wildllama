package openai

import (
	"strings"
	"testing"
)

func BenchmarkChatRequestTextParts(b *testing.B) {
	text := func(s string) any { return map[string]any{"type": "text", "text": s} }
	media := map[string]any{"type": "image_url", "image_url": "data:image/png;base64,AQIDBA=="}
	paragraphs := make([]any, 128)
	for i := range paragraphs {
		paragraphs[i] = text(strings.Repeat("f(x)\n", 205))
	}
	for _, tc := range []struct {
		name  string
		parts []any
	}{
		{"single", []any{text("hello")}},
		{"two-short", []any{text("hello"), text(" world")}},
		{"image-and-text", []any{media, text(strings.Repeat("prompt\n", 8192))}},
		{"paragraphs", paragraphs},
	} {
		b.Run(tc.name, func(b *testing.B) {
			req := ChatCompletionRequest{Messages: []Message{{Role: "user", Content: tc.parts}}}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := FromChatRequest(req); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
