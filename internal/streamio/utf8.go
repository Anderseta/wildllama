package streamio

import "unicode/utf8"

// CompleteUTF8Prefix returns the length that can be delivered without
// splitting a rune. Retain at most three bytes. Malformed bytes are never
// buffered indefinitely, and the common ASCII case needs just one check.
func CompleteUTF8Prefix(s string) int {
	if len(s) == 0 || s[len(s)-1] < utf8.RuneSelf {
		return len(s)
	}
	for i := len(s) - 1; i >= max(0, len(s)-utf8.UTFMax+1); i-- {
		if utf8.RuneStart(s[i]) {
			if !utf8.FullRuneInString(s[i:]) {
				return i
			}
			break
		}
	}
	return len(s)
}
