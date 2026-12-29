package parser

import (
	"errors"
	"strings"
	"testing"
)

func TestParserErrorLineAfterWindowsNewlines(t *testing.T) {
	for _, lineBreak := range []string{"\r", "\n", "\r\n"} {
		for _, invalid := range []string{"BAD value", "BAD" + lineBreak, "MESSAGE invalid content"} {
			input := strings.Join([]string{"FROM sample", "SYSTEM \"\"\"one", "two\"\"\"", invalid}, lineBreak)
			_, err := ParseFile(strings.NewReader(input))
			var pe *ParserError
			if !errors.As(err, &pe) || pe.LineNumber != 4 {
				t.Errorf("expected line 4 for %q, got %v", input, err)
			}
		}
	}
}

func TestPreserveUnicodeValues(t *testing.T) {
	for _, value := range []string{"prefix\u00a0suffix", "a\u200bb", "emoji 👩‍💻", "中\ufeff文", "line 1\n\tline 2   \r\nline 3\n", "\"a\"\nb\n", "\t\t", "\u2003heading\u2003", "hello\x00world"} {
		f := Modelfile{Commands: []Command{{Name: "model", Args: "sample"}, {Name: "system", Args: value}, {Name: "message", Args: "user: " + value}, {Name: "stop", Args: value}}}
		parsed, err := ParseFile(strings.NewReader(f.String()))
		if err != nil || len(parsed.Commands) != len(f.Commands) {
			t.Fatalf("failed to read %q: %v", value, err)
		}
		for i, c := range parsed.Commands {
			if c != f.Commands[i] {
				t.Errorf("got %q, want %q", c.Args, f.Commands[i].Args)
			}
		}
	}
}

func TestModelfileSourceAndParameterWhitespace(t *testing.T) {
	for _, src := range []string{"FROM  \n", "FROM \"\"", "FROM base\nDRAFT \t", "FROM base\nADAPTER \"\"",
		"PARAMETER model actual", "FROM base\nPARAMETER MODEL other", "FROM base\nPARAMETER draft other", "FROM base\nPARAMETER system ignored"} {
		if _, err := ParseFile(strings.NewReader(src)); err == nil {
			t.Errorf("unexpectedly accepted %q", src)
		}
	}
	mf, err := ParseFile(strings.NewReader("FROM \"  leading spaces\"\r\nMESSAGE  \tuser olá\r\nPARAMETER \t num_ctx 8192"))
	if err != nil {
		t.Fatal(err)
	}
	if mf.Commands[1].Args != "user: olá" || mf.Commands[2].Name != "num_ctx" {
		t.Fatalf("unexpected commands %v", mf.Commands)
	}
	again, err := ParseFile(strings.NewReader(mf.String()))
	if err != nil || again.Commands[0].Args != mf.Commands[0].Args {
		t.Fatalf("source changed in round trip: %q (%v)", mf.String(), err)
	}
}

func BenchmarkParseLongMultilinePrompt(b *testing.B) {
	prompt := strings.Repeat("Describe a small tree, the sky and its reflection.\n", 256)
	source := "FROM sample\nSYSTEM \"\"\"" + prompt + "\"\"\"\n"
	b.ReportAllocs()
	b.SetBytes(int64(len(source)))
	for b.Loop() {
		f, err := ParseFile(strings.NewReader(source))
		if err != nil || len(f.Commands) != 2 || f.Commands[1].Args != prompt {
			b.Fatal("prompt changed", err)
		}
	}
}
