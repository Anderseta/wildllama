package jsontext

import (
	"encoding/json"
	"fmt"
	"strings"
	"testing"
)

func TestHistoryStringMatchesJSON(t *testing.T) {
	for _, size := range []int{0, 1, 505, 510, 511, 512, 513, 8192} {
		for _, fragment := range []string{`\n`, `\"`, `\/`, `\b\t\f\r`, `\\u0026`, `\u0026\u003c\u003E`, `\udc00`, `\ud800\u003C`, `\ud83d\ude00`, `\u0000`, "á雪", "\xff"} {
			raw := []byte(`"` + strings.Repeat("a", size) + fragment + `"`)
			var got, want string
			if err := json.Unmarshal(raw, &want); err != nil {
				t.Fatal(err)
			}
			if err := DecodeString(raw, &got); err != nil {
				t.Fatal(err)
			}
			clear(raw)
			if got != want {
				t.Fatalf("size %d fragment %q", size, fragment)
			}
		}
	}
	for _, raw := range []string{"null", "12", "[]", "true", "{}"} {
		got, want := "untouched", "untouched"
		a, b := DecodeString([]byte(raw), &got), json.Unmarshal([]byte(raw), &want)
		if got != want || fmt.Sprint(a) != fmt.Sprint(b) {
			t.Fatalf("%s: %v, want %v", raw, a, b)
		}
	}
}
