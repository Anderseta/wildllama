package llm

import (
	"bytes"
	"encoding/json"
	"errors"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
)

// Borrow messages during encoding. Only the ordered argument objects need
// conversion. Prepared chats retain wire bytes, not the input slices.
type nativeTextHistory struct {
	messages  []api.Message
	arguments []string
	callBytes int
}

func newNativeTextHistory(messages []api.Message, callCount int) (any, error) {
	h := nativeTextHistory{messages: messages}
	if callCount == 0 {
		return h, nil
	}
	e := newNativeToolEncoder()
	h.arguments = make([]string, 0, callCount)
	for i := range messages {
		calls := messages[i].ToolCalls
		if len(calls) == 0 {
			continue
		}
		h.callBytes += len(`,"tool_calls":[]`)
		for j := range calls {
			tc := &calls[j]
			args, err := e.callArguments(&tc.Function)
			if err != nil {
				return nil, err
			}
			h.arguments = append(h.arguments, args)
			// Even a single file edit can dominate a request. Account for
			// the second escaping of quotes and backslashes in its JSON.
			h.callBytes += len(`{"id":"","index":0,"type":"function","function":{"name":"","arguments":""}},`) +
				len(tc.ID) + len(tc.Function.Name) + len(args) + strings.Count(args, `"`) + strings.Count(args, `\`)
		}
	}
	return h, nil
}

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
	size := len(h.messages) * len(`{"content":"","role":""},`)
	for i := range h.messages {
		m := &h.messages[i]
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
	wire := make([]byte, 0, len(options)+size+size/8+h.callBytes)
	wire = append(wire, head...)
	wire = append(wire, key...)
	wire = h.appendMessages(wire)
	wire = append(wire, ',')
	return bytes.NewBuffer(append(wire, tail...)), nil
}

func (h nativeTextHistory) appendMessages(dst []byte) []byte {
	dst = append(dst, '[')
	args := h.arguments
	for i := range h.messages {
		m := &h.messages[i]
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
		if n := len(m.ToolCalls); n != 0 {
			dst = appendNativeCalls(dst, m.ToolCalls, args[:n])
			args = args[n:]
		}
		dst = append(dst, '}')
	}
	return append(dst, ']')
}

// Match llamaServerChatToolCall, including its optional ID, index zero,
// and arguments encoded as a string rather than an embedded JSON object.
func appendNativeCalls(dst []byte, calls []api.ToolCall, arguments []string) []byte {
	dst = append(dst, `,"tool_calls":[`...)
	for i := range calls {
		if i != 0 {
			dst = append(dst, ',')
		}
		tc := &calls[i]
		dst = append(dst, '{')
		if tc.ID != "" {
			dst = appendNativeText(append(dst, `"id":`...), tc.ID)
			dst = append(dst, ',')
		}
		dst = strconv.AppendInt(append(dst, `"index":`...), int64(tc.Function.Index), 10)
		dst = appendNativeText(append(dst, `,"type":"function","function":{"name":`...), tc.Function.Name)
		dst = appendNativeText(append(dst, `,"arguments":`...), arguments[i])
		dst = append(dst, '}', '}')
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
