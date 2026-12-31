package llm

import (
	"bytes"
	"encoding/json"
	"strconv"

	"github.com/ollama/ollama/api"
)

// Reuse the ordered-map visitor and its scratch across a single history.
type nativeToolEncoder struct {
	remaining []llamaServerChatToolCall
	visit     func(string, any) bool
	out       bytes.Buffer
	encoder   *json.Encoder
	n         int
	fields    [8]struct {
		key   string
		value any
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

// Native history carries each call's ordered JSON object as a string. Encode
// flat calls into request-local scratch, copying only the finished object.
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
	out := &e.out
	out.Reset()
	out.WriteByte('{')
	for i, field := range fields {
		if i > 0 {
			out.WriteByte(',')
		}
		out.WriteByte('"')
		out.WriteString(field.key)
		out.WriteString(`":`)
		switch v := field.value.(type) {
		case string:
			if plainToolString(v) {
				out.WriteByte('"')
				out.WriteString(v)
				out.WriteByte('"')
				continue
			}
		case int:
			out.Write(strconv.AppendInt(out.AvailableBuffer(), int64(v), 10))
			continue
		case int64:
			out.Write(strconv.AppendInt(out.AvailableBuffer(), v, 10))
			continue
		case uint64:
			out.Write(strconv.AppendUint(out.AvailableBuffer(), v, 10))
			continue
		case float64:
			// Replayed counts and offsets arrive as float64. Leave signed
			// zero, fractions and larger magnitudes to encoding/json.
			if v != 0 && v > -1<<53 && v < 1<<53 && float64(int64(v)) == v {
				out.Write(strconv.AppendInt(out.AvailableBuffer(), int64(v), 10))
				continue
			}
		case bool:
			out.Write(strconv.AppendBool(out.AvailableBuffer(), v))
			continue
		case nil:
			out.WriteString("null")
			continue
		}
		// Preserve the ordered map's exact number and escape conventions.
		if e.encoder == nil {
			e.encoder = json.NewEncoder(out)
		}
		if err := e.encoder.Encode(field.value); err != nil {
			return "", false
		}
		out.Truncate(out.Len() - 1) // remove Encode's newline
	}
	out.WriteByte('}')
	return out.String(), true
}

func plainToolString(s string) bool {
	for i := range len(s) {
		c := s[i]
		if c < ' ' || c >= 0x80 || c == '"' || c == '\\' || c == '<' || c == '>' || c == '&' {
			return false
		}
	}
	return true
}
