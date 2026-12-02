package harmony

import (
	"strings"
	"testing"
)

func BenchmarkHarmonyMessageStream(b *testing.B) {
	const header = "<|start|>assistant<|channel|>analysis<|message|>"
	const body = " model output"
	const end = "<|end|>"
	b.Run("1024Chunks", func(b *testing.B) {
		b.ReportAllocs()
		b.SetBytes(int64(len(header) + 1024*len(body) + len(end)))
		for b.Loop() {
			h := NewHarmonyMessageHandler()
			h.AddContent(header, nil)
			for range 1024 {
				h.AddContent(body, nil)
			}
			h.AddContent(end, nil)
		}
	})
	b.Run("64MessagesOneChunk", func(b *testing.B) {
		input := strings.Repeat(header+body+end, 64)
		b.ReportAllocs()
		b.SetBytes(int64(len(input)))
		for b.Loop() {
			h := NewHarmonyMessageHandler()
			h.AddContent(input, nil)
		}
	})
}
