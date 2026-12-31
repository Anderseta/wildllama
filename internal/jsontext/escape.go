package jsontext

import (
	"encoding/json"
	"unicode/utf8"
)

// AppendEscaped appends the contents of a JSON string without the quotes.
// Short streaming fragments commonly include code, newlines and HTML.
// Let encoding/json handle uncommon controls and invalid UTF-8.
func AppendEscaped(dst []byte, text string) []byte {
	original, start := len(dst), 0
	for i, r := range text {
		if r >= ' ' && r != '"' && r != '\\' && r != '<' && r != '>' && r != '&' &&
			r != '\u2028' && r != '\u2029' && r != utf8.RuneError {
			continue
		}
		dst = append(dst, text[start:i]...)
		switch r {
		case '"', '\\':
			dst = append(dst, '\\', byte(r))
		case '\n':
			dst = append(dst, '\\', 'n')
		case '\t':
			dst = append(dst, '\\', 't')
		case '\r':
			dst = append(dst, '\\', 'r')
		case '<':
			dst = append(dst, `\u003c`...)
		case '>':
			dst = append(dst, `\u003e`...)
		case '&':
			dst = append(dst, `\u0026`...)
		default:
			quoted, _ := json.Marshal(text) // Strings always marshal.
			return append(dst[:original], quoted[1:len(quoted)-1]...)
		}
		start = i + 1
	}
	return append(dst, text[start:]...)
}
