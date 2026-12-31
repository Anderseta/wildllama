package jsontext

import "unicode/utf8"

// Plain reports whether s can be inserted verbatim between JSON quotes
// with encoding/json's default HTML escaping. Leave invalid UTF-8 and
// literal replacement characters to the standard encoder.
func Plain(s string) bool {
	for _, r := range s {
		switch r {
		case '"', '\\', '<', '>', '&', '\u2028', '\u2029', utf8.RuneError:
			return false
		}
		if r < ' ' {
			return false
		}
	}
	return true
}
