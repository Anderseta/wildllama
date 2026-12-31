package llm

import (
	"encoding/json"
	"strings"

	"github.com/ollama/ollama/api"
)

// Reuse the ordered-map visitor and its scratch across a single history.
type nativeToolEncoder struct {
	visit  func(string, any) bool
	n      int
	fields [8]struct {
		key   string
		value any
		raw   []byte
	}
}

func newNativeToolEncoder() *nativeToolEncoder {
	e := new(nativeToolEncoder)
	e.visit = e.collect
	return e
}

// Check the entire call before serializing any large arguments. Leave
// key escaping and custom marshalers to the original encoder.
func (e *nativeToolEncoder) collect(key string, value any) bool {
	for j := range len(key) {
		c := key[j]
		if !(c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9' || c == '_' || c == '-') {
			return false
		}
	}
	switch value.(type) {
	case nil, string, bool, int, int64, uint64, float64, json.Number:
	default:
		return false
	}
	e.fields[e.n].key, e.fields[e.n].value = key, value
	e.n++
	return true
}

// Native history carries each call's ordered JSON object as a string. The
// ordered map already uses json.Marshal per value. For common flat calls,
// assemble those same bytes once, without re-encoding the entire object.
func (e *nativeToolEncoder) arguments(args *api.ToolCallFunctionArguments) (string, error) {
	if n := args.Len(); n > 0 && n <= len(e.fields) {
		e.n = 0
		args.All()(e.visit)
		if e.n == n {
			if text, ok := e.encode(); ok {
				return text, nil
			}
		}
	}
	raw, err := args.MarshalJSON()
	return string(raw), err
}

func (e *nativeToolEncoder) encode() (string, bool) {
	fields := e.fields[:e.n]
	defer clear(fields)
	// Include the opening brace, then a delimiter per field (the closing
	// brace replaces the final comma). Preserve the caller's insertion order.
	size := 1
	for i := range fields {
		raw, err := json.Marshal(fields[i].value)
		if err != nil {
			return "", false
		}
		fields[i].raw = raw
		size += len(fields[i].key) + len(raw) + 4
	}
	var out strings.Builder
	out.Grow(size)
	out.WriteByte('{')
	for i, field := range fields {
		if i > 0 {
			out.WriteByte(',')
		}
		out.WriteByte('"')
		out.WriteString(field.key)
		out.WriteString(`":`)
		out.Write(field.raw)
	}
	out.WriteByte('}')
	return out.String(), true
}
