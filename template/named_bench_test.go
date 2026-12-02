package template

import (
	"os"
	"strings"
	"testing"
)

func BenchmarkNamedCatalogMatch(b *testing.B) {
	all, err := templatesOnce()
	if err != nil {
		b.Fatal(err)
	}
	qwen, err := os.ReadFile("../server/testdata/qwen35_chat_template.jinja")
	if err != nil {
		b.Fatal(err)
	}
	text := strings.Clone(all[len(all)-1].Template)
	for _, tc := range []struct {
		name, text string
		matched    bool
	}{
		{"exact", text, true}, {"close", strings.Replace(text, " ", "  ", 1), true}, {"custom-qwen", string(qwen), false},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				m, err := Named(tc.text)
				if (err == nil) != tc.matched || tc.matched && m.Name != all[len(all)-1].Name {
					b.Fatalf("unexpected match %v, %v", m, err)
				}
			}
		})
	}
}
