package llm

import (
	"bytes"
	"encoding/json"
	"errors"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
)

// Long text-only histories can be emitted straight from the input messages.
// The slice is only borrowed during encoding. Prepared chats retain wire bytes.
type nativeTextHistory []api.Message

func (h nativeTextHistory) MarshalJSON() ([]byte, error) {
	return h.appendMessages(nil), nil
}

func (h nativeTextHistory) withOptions(options []byte) (*bytes.Buffer, error) {
	// Before messages the only user strings are escaped template kwargs.
	// Schemas (which can contain arbitrary JSON keys) always come later.
	const key = `,"messages":`
	head, tail, ok := bytes.Cut(options, []byte(key+`null,`))
	if !ok {
		return nil, errors.New("missing native chat messages field")
	}
	size := len(h) * len(`{"content":"","role":""},`)
	for i := range h {
		m := &h[i]
		size += len(m.Content) + len(m.Role)
		if m.Role == "assistant" && m.Thinking != "" {
			size += len(`,"reasoning_content":""`) + len(m.Thinking)
		}
		if m.ToolName != "" {
			size += len(`,"name":""`) + len(m.ToolName)
		}
		if m.ToolCallID != "" {
			size += len(`,"tool_call_id":""`) + len(m.ToolCallID)
		}
	}
	// Allow for line breaks and escaped quotes in source code.
	wire := make([]byte, 0, len(options)+size+size/8)
	wire = append(wire, head...)
	wire = append(wire, key...)
	wire = h.appendMessages(wire)
	wire = append(wire, ',')
	return bytes.NewBuffer(append(wire, tail...)), nil
}

func (h nativeTextHistory) appendMessages(dst []byte) []byte {
	dst = append(dst, '[')
	for i := range h {
		m := &h[i]
		if i != 0 {
			dst = append(dst, ',')
		}
		dst = appendNativeText(append(dst, `{"content":`...), m.Content)
		if m.ToolName != "" {
			dst = appendNativeText(append(dst, `,"name":`...), m.ToolName)
		}
		if m.Role == "assistant" && m.Thinking != "" {
			dst = appendNativeText(append(dst, `,"reasoning_content":`...), m.Thinking)
		}
		dst = appendNativeText(append(dst, `,"role":`...), m.Role)
		if m.ToolCallID != "" {
			dst = appendNativeText(append(dst, `,"tool_call_id":`...), m.ToolCallID)
		}
		dst = append(dst, '}')
	}
	return append(dst, ']')
}

// Match encoding/json with HTML escaping disabled. Leave uncommon controls,
// invalid UTF-8 and JavaScript line separators to the standard encoder.
func appendNativeText(dst []byte, s string) []byte {
	original := len(dst)
	dst = append(dst, '"')
	start := 0
	for i, r := range s {
		if r >= ' ' && r != '"' && r != '\\' && r != utf8.RuneError && r != '\u2028' && r != '\u2029' {
			continue
		}
		dst = append(dst, s[start:i]...)
		switch r {
		case '"', '\\':
			dst = append(dst, '\\', byte(r))
		case '\n':
			dst = append(dst, '\\', 'n')
		case '\r':
			dst = append(dst, '\\', 'r')
		case '\t':
			dst = append(dst, '\\', 't')
		default:
			b := bytes.NewBuffer(dst[:original])
			enc := json.NewEncoder(b)
			enc.SetEscapeHTML(false)
			_ = enc.Encode(s) // a string and an in-memory buffer cannot fail
			return b.Bytes()[:b.Len()-1]
		}
		start = i + 1
	}
	dst = append(dst, s[start:]...)
	return append(dst, '"')
}
