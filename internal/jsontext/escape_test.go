package jsontext

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestAppendEscaped(t *testing.T) {
	check := func(text string) {
		t.Helper()
		want, err := json.Marshal(text)
		if err != nil {
			t.Fatal(err)
		}
		buf := make([]byte, 0, 32)
		got := append(AppendEscaped(append(buf, 'x', '"'), text), '"')
		if string(got) != "x"+string(want) {
			t.Fatalf("input %q got %q want x%s", text, got, want)
		}
	}
	for i := range 256 {
		check("<&>\n\t" + string([]byte{byte(i)}) + "\r\"\\fim")
	}
	for _, text := range []string{"", "ação 🌐", "中文\n", "\u2029", "x\u2028y", "\ufffd", "\xc0\xaf", "abc\xed\xa0\x80", "\xf0\x9f", strings.Repeat("<", 256) + "\xff"} {
		check(text)
	}
}
