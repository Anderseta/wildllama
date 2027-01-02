package llm

import (
	"bytes"
	"encoding/json"
	"math/rand/v2"
	"strings"
	"testing"
)

func TestNativeTextBlockMatchesEncoder(t *testing.T) {
	check := func(text string) {
		t.Helper()
		var expected bytes.Buffer
		expected.WriteString("prefix")
		enc := json.NewEncoder(&expected)
		enc.SetEscapeHTML(false)
		if err := enc.Encode(text); err != nil {
			t.Fatal(err)
		}
		got := appendNativeText([]byte("prefix"), text)
		if !bytes.Equal(got, expected.Bytes()[:expected.Len()-1]) {
			t.Fatalf("changed text %q: got %q expected %q", text, got, expected.Bytes())
		}
	}
	rng := rand.New(rand.NewPCG(345, 871))
	for _, n := range []int{127, 128, 129, 256} {
		for align := 0; align < 8; align++ {
			for b := 0; b < 256; b++ {
				check(strings.Repeat("a", align) + string([]byte{byte(b)}) + strings.Repeat(" !\"🦊", 24) + strings.Repeat("z", n))
			}
		}
	}
	for range 500 {
		b := bytes.Repeat([]byte("abc_"), rng.IntN(500)+32)
		for i := rng.IntN(24); i < len(b); i += rng.IntN(24) + 1 {
			b[i] = byte(rng.IntN(128))
		}
		check(string(b))
	}
}

func BenchmarkNativeHistoryText(b *testing.B) {
	for _, tc := range []struct{ name, text string }{
		{"code", "if x < y {\n  fmt.Println(\"Olá\")\n}\n"},
		{"prose", "Review the last set of changes. "},
		{"utf8", "ação 中文 🦊 "},
		{"patch", "\t\t\"file\": \"C:\\\\Users\\\\example\\\\file.go\",\r\n"},
		{"prompt", "Faça a revisão completa da função. Explique as alterações.\n"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			text := strings.Repeat(tc.text, (256<<10)/len(tc.text))
			dst := make([]byte, 0, 2*len(text)+2)
			b.ReportAllocs()
			for b.Loop() {
				dst = appendNativeText(dst[:0], text)
				if len(dst) <= len(text) {
					b.Fatal("short output")
				}
			}
		})
	}
}
