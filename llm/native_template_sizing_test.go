package llm

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func BenchmarkNativeTemplateSizing(b *testing.B) {
	for _, tc := range []struct{ name, line string }{
		{"text", `user: What are the available data sources? `},
		{"code", `<user> Olá!\nfunc f() { return \"test\" }\n`},
	} {
		b.Run(tc.name, func(b *testing.B) {
			req := ChatRequest{Logprobs: true, Tools: api.Tools{{Type: "function", Function: api.ToolFunction{Name: "write"}}}}
			r := countedChatRunner(`{"prompt":"`+strings.Repeat(tc.line, 5000)+`","token_count":64000}`, nil)
			b.ReportAllocs()
			for b.Loop() {
				n, prepared, err := r.PrepareChatSnapshot(b.Context(), req, "k", 65536)
				if n != 64000 || prepared != nil || err != nil {
					b.Fatal(n, err)
				}
			}
		})
	}
}
