package jsontext

import (
	"encoding/json"
	"testing"
)

func TestPlainMatchesJSON(t *testing.T) {
	check := func(text string) {
		t.Helper()
		got, err := json.Marshal(text)
		if err != nil || Plain(text) != (string(got) == `"`+text+`"`) {
			t.Fatalf("Plain(%q)=%v, encoded=%s, err=%v", text, Plain(text), got, err)
		}
	}
	for i := range 256 {
		check("a" + string([]byte{byte(i)}) + "b")
	}
	for _, text := range []string{"", "ação 🇧🇷", "🌐\u2028", "\u2029", "中文", "\xc0\xaf", "\xed\xa0\x80", "\xf0\x9f"} {
		check(text)
	}
	if Plain("\ufffd") {
		t.Fatal("replacement characters must use the general encoder")
	}
}
