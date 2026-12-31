package llm

import (
	"fmt"
	"strings"
	"testing"
)

func TestThinkingGrammarVariants(t *testing.T) {
	// A separator-based key would collide for these different marker sets.
	split := []string{"x", "y"}
	joined := []string{"x\x00y"}
	const splitRules = "root ::= ollama-thinking-0\n" +
		"ollama-thinking-0 ::= | [^xy] ollama-thinking-0 | [xy] ollama-format\n"
	const joinedRules = "root ::= ollama-thinking-0\n" +
		"ollama-thinking-0 ::= | [^x] ollama-thinking-0 | [x] ollama-thinking-1\n" +
		"ollama-thinking-1 ::= | [^\\U00000000x] ollama-thinking-0 | [x] ollama-thinking-1 | [\\U00000000] ollama-thinking-2\n" +
		"ollama-thinking-2 ::= | [^xy] ollama-thinking-0 | [x] ollama-thinking-1 | [y] ollama-format\n"
	for range 3 {
		for _, tc := range []struct {
			closing      []string
			format, want string
		}{
			{split, "root ::= \"a\"\n", splitRules + "ollama-format ::= \"a\"\n"},
			{joined, "root ::= \"b\"\n", joinedRules + "ollama-format ::= \"b\"\n"},
			{split, "root ::= ollama-item\nollama-item ::= \"root\"\n",
				strings.ReplaceAll(splitRules, "ollama-", "ollama-ollama-") +
					"ollama-ollama-format ::= ollama-item\nollama-item ::= \"root\"\n"},
			{split, "root ::= \"ollama-x\"\n", splitRules + "ollama-format ::= \"ollama-x\"\n"},
		} {
			if got := thinkingGrammar(tc.closing, tc.format); got != tc.want {
				t.Fatalf("markers %q format %q: got %q, want %q", tc.closing, tc.format, got, tc.want)
			}
		}
	}
}

func BenchmarkNativeThinkingGrammar(b *testing.B) {
	one := []string{"</think>"}
	many := []string{"<|end|>", "<|return|>", "<|channel|>final"}
	var large strings.Builder
	large.WriteString("root ::= item-0\n")
	for i := 0; i < 256; i++ {
		fmt.Fprintf(&large, "item-%d ::= \"value-%d\" | item-%d\n", i, i, (i+1)%256)
	}
	for _, tc := range []struct {
		name    string
		markers []string
		format  string
	}{
		{"json", one, grammarJSON},
		{"multiple", many, grammarJSON},
		{"schema", one, large.String()},
	} {
		b.Run(tc.name, func(b *testing.B) {
			want := thinkingGrammar(tc.markers, tc.format)
			b.ReportAllocs()
			for b.Loop() {
				if got := thinkingGrammar(tc.markers, tc.format); got != want {
					b.Fatal("grammar changed")
				}
			}
		})
	}
	b.Run("rotating", func(b *testing.B) {
		markers := make([][]string, 128)
		for i := range markers {
			markers[i] = []string{fmt.Sprintf("<end%03d>", i)}
		}
		b.ReportAllocs()
		i := 0
		for b.Loop() {
			if got := thinkingGrammar(markers[i%len(markers)], grammarJSON); len(got) == 0 {
				b.Fatal("missing grammar")
			}
			i++
		}
	})
	b.Run("completionWire", func(b *testing.B) {
		req := llamaServerCompletionRequest{Prompt: "List the keys.", Stream: true}
		b.ReportAllocs()
		for b.Loop() {
			req.Grammar = thinkingGrammar(one, grammarJSON)
			wire, err := encodeNativeCompletion(req)
			if err != nil || wire.Len() <= len(req.Grammar) {
				b.Fatal("missing request", err)
			}
		}
	})
}
