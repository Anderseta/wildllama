// Package jsontext decodes common escapes in prevalidated model histories.
package jsontext

import (
	"bytes"
	"encoding/json"
	"strings"
	"unicode/utf8"

	"github.com/buger/jsonparser"
)

// HTMLByte recognizes the ASCII characters escaped by encoding/json in code.
// Leave other Unicode escapes, including surrogate pairs, to encoding/json.
func HTMLByte(hex []byte) (byte, bool) {
	if len(hex) >= 4 {
		switch string(hex[:4]) {
		case "003c", "003C":
			return '<', true
		case "003e", "003E":
			return '>', true
		case "0026":
			return '&', true
		}
	}
	return 0, false
}

// DecodeString takes one value from a validated JSON document. Leave
// non-string values, invalid UTF-8 and unusual Unicode escapes to encoding/json
// to preserve its replacement rules and error details.
func DecodeString(raw []byte, dst *string) error {
	if len(raw) >= 2 && raw[0] == '"' && raw[len(raw)-1] == '"' && utf8.Valid(raw) {
		if text, err := Unescape(raw[1 : len(raw)-1]); err == nil {
			*dst = text
			return nil
		}
	}
	return json.Unmarshal(raw, dst)
}

// Unescape takes a validated UTF-8 JSON string body without enclosing quotes.
// It rejects non-HTML Unicode escapes so callers can use their regular decoder.
// Decode large patches directly into owned storage instead of allocating
// a full scratch buffer and then copying the whole document into a string.
func Unescape(raw []byte) (string, error) {
	if len(raw) == 0 {
		return "", nil
	}
	if len(raw) <= 512 && !bytes.Contains(raw, []byte(`\u`)) {
		var scratch [512]byte
		text, err := jsonparser.Unescape(raw, scratch[:])
		return string(text), err
	}
	i := bytes.IndexByte(raw, '\\')
	if i < 0 {
		return string(raw), nil
	}
	var out strings.Builder
	out.Grow(len(raw))
	for i >= 0 {
		if i+1 == len(raw) {
			return "", jsonparser.MalformedStringEscapeError
		}
		out.Write(raw[:i])
		switch c := raw[i+1]; c {
		case '"', '/', '\\':
			out.WriteByte(c)
		case 'b':
			out.WriteByte('\b')
		case 'f':
			out.WriteByte('\f')
		case 'n':
			out.WriteByte('\n')
		case 'r':
			out.WriteByte('\r')
		case 't':
			out.WriteByte('\t')
		case 'u':
			b, ok := HTMLByte(raw[i+2:])
			if !ok {
				return "", jsonparser.MalformedStringEscapeError
			}
			out.WriteByte(b)
			i += 4
		default:
			return "", jsonparser.MalformedStringEscapeError
		}
		raw = raw[i+2:]
		i = bytes.IndexByte(raw, '\\')
	}
	out.Write(raw)
	return out.String(), nil
}
