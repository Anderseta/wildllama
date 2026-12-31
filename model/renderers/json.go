package renderers

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
)

// Feed the compact JSON encoder directly into the prompt. Only separator
// whitespace changes. Keep quote and escape state even across short writes.
type spacedPromptWriter struct {
	dst             *promptBuilder
	quoted, escaped bool
}

func (w *spacedPromptWriter) Write(data []byte) (int, error) {
	start := 0
	w.dst.Grow(len(data) + len(data)/8)
	for i := 0; i < len(data); i++ {
		if data[i] == '"' || w.quoted {
			if !w.quoted || w.escaped {
				i++
			}
			w.quoted, w.escaped = true, false
			for ; i < len(data); i++ {
				if data[i] == '"' {
					w.quoted = false
					break
				}
				if data[i] == '\\' {
					i++
					if i == len(data) {
						w.escaped = true
					}
				}
			}
			continue
		}
		switch data[i] {
		case ':', ',':
			w.dst.Write(data[start : i+1])
			w.dst.WriteByte(' ')
			start = i + 1
		case '\n': // Encoder.Encode appends a newline.
			w.dst.Write(data[start:i])
			start = i + 1
		}
	}
	w.dst.Write(data[start:])
	return len(data), nil
}

// newToJSONEncoder reproduces the Transformers 5.x tojson filter used by
// Glimmer and LFM2. Qwen schemas keep the default HTML escaping.
func newToJSONEncoder(sb *promptBuilder) *json.Encoder {
	encoder := json.NewEncoder(&spacedPromptWriter{dst: sb})
	encoder.SetEscapeHTML(false)
	return encoder
}

// Write one schema per line. GLM preserves a blank line when encoding
// fails, while Laguna omits that schema and its trailing newline.
func writeToolSchemaLines(sb *promptBuilder, tools []api.Tool, keepBlank bool) {
	enc := json.NewEncoder(&spacedPromptWriter{dst: sb})
	for i := range tools {
		if err := enc.Encode(&tools[i]); err == nil || keepBlank {
			sb.WriteByte('\n')
		}
	}
}

func writeQwenToolSchemas(sb *promptBuilder, tools []api.Tool) {
	enc := json.NewEncoder(&spacedPromptWriter{dst: sb})
	for i := range tools {
		sb.WriteByte('\n')
		// As with the previous marshal path, omit unencodable schemas.
		_ = enc.Encode(&tools[i])
	}
}

// marshalWithSpaces marshals v to JSON and adds a space after each ':' and ','
// that appears outside of string values. This matches the formatting expected
// by certain model architectures.
func marshalWithSpaces(v any) ([]byte, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return nil, err
	}
	return AddJSONSpaces(b), nil
}

// AddJSONSpaces adds Python-style separator spaces to compact JSON without
// changing string values or escaping.
func AddJSONSpaces(b []byte) []byte {
	out := make([]byte, 0, len(b)+len(b)/8)
	start := 0
	for i := 0; i < len(b); i++ {
		switch b[i] {
		case '"':
			for i++; i < len(b); i++ {
				if b[i] == '"' {
					break
				}
				if b[i] == '\\' {
					i++
				}
			}
		case ':', ',':
			out = append(out, b[start:i+1]...)
			out = append(out, ' ')
			start = i + 1
		}
	}
	return append(out, b[start:]...)
}

const maxPythonJSONDepth = 64

// PythonJSON renders v like Python's json.dumps(v, ensure_ascii=False),
// indented by indent spaces if indent > 0.
func PythonJSON(v any, indent int) (string, error) {
	sep := ", "
	if indent > 0 {
		sep = ","
	}
	return pythonJSON(v, indent, sep, ": ")
}

// PythonJSONCompact renders v like json.dumps(v, ensure_ascii=False, separators=(",", ":")).
func PythonJSONCompact(v any) (string, error) {
	return pythonJSON(v, 0, ",", ":")
}

func pythonJSON(v any, indent int, sep, colon string) (string, error) {
	b, err := json.Marshal(v)
	if err != nil {
		return "", err
	}
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	var out strings.Builder
	out.Grow(len(b))
	var padding string
	newline := func(depth int) {
		if indent > 0 {
			out.WriteByte('\n')
			if depth > 0 && padding == "" {
				padding = strings.Repeat(" ", indent)
			}
			for range depth {
				out.WriteString(padding)
			}
		}
	}
	var render func(int) error
	render = func(depth int) error {
		if depth > maxPythonJSONDepth {
			return fmt.Errorf("JSON nesting exceeds %d levels", maxPythonJSONDepth)
		}
		token, err := dec.Token()
		if err != nil {
			return err
		}
		delim, ok := token.(json.Delim)
		if !ok {
			if str, ok := token.(string); ok {
				writePythonString(&out, str)
				return nil
			}
			scalar, err := pythonScalar(token)
			out.WriteString(scalar)
			return err
		}
		out.WriteByte(byte(delim))
		empty := true
		for dec.More() {
			if !empty {
				out.WriteString(sep)
			}
			empty = false
			newline(depth + 1)
			if delim == '{' {
				key, err := dec.Token()
				if err != nil {
					return err
				}
				writePythonString(&out, key.(string))
				out.WriteString(colon)
			}
			if err := render(depth + 1); err != nil {
				return err
			}
		}
		end, err := dec.Token()
		if err != nil {
			return err
		}
		if !empty {
			newline(depth)
		}
		out.WriteByte(byte(end.(json.Delim)))
		return nil
	}
	if err := render(0); err != nil {
		return "", err
	}
	return out.String(), nil
}

// The decoder has already normalized UTF-8. Copy runs of text verbatim and
// escape only the ASCII bytes that Python's ensure_ascii=False escapes.
func writePythonString(b *strings.Builder, value string) {
	const hex = "0123456789abcdef"
	b.WriteByte('"')
	start := 0
	for i := 0; i < len(value); i++ {
		c := value[i]
		if c >= 0x20 && c != '"' && c != '\\' {
			continue
		}
		b.WriteString(value[start:i])
		b.WriteByte('\\')
		switch c {
		case '"', '\\':
			b.WriteByte(c)
		case '\b':
			b.WriteByte('b')
		case '\f':
			b.WriteByte('f')
		case '\n':
			b.WriteByte('n')
		case '\r':
			b.WriteByte('r')
		case '\t':
			b.WriteByte('t')
		default:
			b.WriteString("u00")
			b.WriteByte(hex[c>>4])
			b.WriteByte(hex[c&15])
		}
		start = i + 1
	}
	b.WriteString(value[start:])
	b.WriteByte('"')
}

func pythonScalar(token json.Token) (string, error) {
	switch v := token.(type) {
	case nil:
		return "null", nil
	case bool:
		return strconv.FormatBool(v), nil
	case json.Number:
		if !strings.ContainsAny(string(v), ".eE") {
			if v == "-0" {
				return "0", nil
			}
			return string(v), nil
		}
		n, err := v.Float64()
		if math.IsInf(n, 0) {
			if n < 0 {
				return "-Infinity", nil
			}
			return "Infinity", nil
		}
		if err != nil {
			return "", err
		}
		if a := math.Abs(n); a >= 1e16 || (a != 0 && a < 1e-4) {
			return strconv.FormatFloat(n, 'e', -1, 64), nil
		}
		s := strconv.FormatFloat(n, 'f', -1, 64)
		if !strings.ContainsRune(s, '.') {
			s += ".0"
		}
		return s, nil
	default:
		return "", fmt.Errorf("unsupported JSON value %T", token)
	}
}
