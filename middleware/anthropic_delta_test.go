package middleware

import (
	"net/http/httptest"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/anthropic"
	"github.com/ollama/ollama/api"
)

func BenchmarkMessagesWire(b *testing.B) {
	for _, kind := range []string{"text", "thinking", "switch"} {
		b.Run(kind, func(b *testing.B) {
			rec := httptest.NewRecorder()
			rec.Body = nil
			ctx, _ := gin.CreateTestContext(rec)
			b.ReportAllocs()
			for b.Loop() {
				w := AnthropicWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, stream: true, converter: anthropic.NewStreamConverter("id", "model", 8)}
				for i := range 512 {
					msg := api.Message{Role: "assistant"}
					if kind == "thinking" || kind == "switch" && i%2 == 0 {
						msg.Thinking = " raciocínio"
					} else {
						msg.Content = " ação"
					}
					if err := w.WriteModelResponse(api.ChatResponse{Message: msg}); err != nil {
						b.Fatal(err)
					}
				}
				if err := w.WriteModelResponse(api.ChatResponse{Done: true, DoneReason: "stop"}); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
