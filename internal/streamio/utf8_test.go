package streamio

import "testing"

func TestCompleteUTF8Prefix(t *testing.T) {
	for _, r := range "aç€🐈" {
		s := string(r)
		for n := range len(s) + 1 {
			want := len("abc")
			if n == len(s) {
				want += n
			}
			if got := CompleteUTF8Prefix("abc" + s[:n]); got != want {
				t.Fatalf("prefix of %q at %d: got %d, want %d", s, n, got, want)
			}
		}
	}
	for _, s := range []string{"", "\xff", "\x80", "\xe2\xff", "ok\xc2a"} {
		if CompleteUTF8Prefix(s) != len(s) {
			t.Fatalf("failed to advance on %q", s)
		}
	}
}
