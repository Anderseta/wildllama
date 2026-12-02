package thinking

import (
	"os"
	"testing"
)

func BenchmarkPublishedTemplateControls(b *testing.B) {
	for _, tc := range []struct{ name, path string }{
		{"qwen35", "../server/testdata/qwen35_chat_template.jinja"},
		{"qwen38", "../model/renderers/testdata/qwen38_chat_template.jinja"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			data, err := os.ReadFile(tc.path)
			if err != nil {
				b.Fatal(err)
			}
			source := string(data)
			b.ReportAllocs()
			for b.Loop() {
				if !TemplateControls(source).Valid() {
					b.Fatal("missing controls")
				}
			}
		})
	}
}
