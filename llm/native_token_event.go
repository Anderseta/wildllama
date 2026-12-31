package llm

import (
	"bytes"
	"strings"
	"unicode/utf8"
)

type nativeChatEvent struct {
	llamaServerChatResponse
	text nativeTokenText
}

type nativeCompletionEvent struct {
	llamaServerCompletionResponse
	text nativeTokenText
}

// Callbacks can outlive both the scanner's buffer and this request. Store
// small tokens in bounded, append-only blocks; never recycle published bytes.
type nativeTokenText struct{ strings.Builder }

func (t *nativeTokenText) copyToken(text []byte) string {
	const block = 1024
	if len(text) <= 1 || len(text) > block/2 {
		return string(text)
	}
	if t.Cap()-t.Len() < len(text) {
		t.Reset()
		t.Grow(block)
	}
	start := t.Len()
	t.Write(text)
	return t.String()[start:]
}

// The native server repeats the same envelope for every ordinary text token.
// Match the entire compact form emitted by server_task_result_cmpl_partial.
// Leave escapes, additional fields (including errors and logprobs), tools,
// progress, terminal events and other runner versions to encoding/json.
type nativeTokenFrame []byte

func (f *nativeTokenFrame) take(literal string) bool {
	rest, ok := bytes.CutPrefix(*f, []byte(literal))
	*f = rest
	return ok
}

// Only unsigned decimal integers appear in the unused counters and IDs.
func (f *nativeTokenFrame) number() bool {
	n := compactDigitRun(*f)
	if n == 0 || n > 1 && (*f)[0] == '0' {
		return false
	}
	*f = (*f)[n:]
	return true
}

// A non-nil slice, even when empty, is a complete unescaped JSON string.
func (f *nativeTokenFrame) text() []byte {
	if !f.take(`"`) {
		return nil
	}
	for i, b := range *f {
		if b < ' ' || b == '\\' {
			return nil
		}
		if b == '"' {
			text := (*f)[:i]
			if !utf8.Valid(text) {
				return nil
			}
			*f = (*f)[i+1:]
			return text
		}
	}
	return nil
}

func (r *nativeCompletionEvent) DecodeCompactEvent(event []byte) bool {
	f := nativeTokenFrame(event)
	if len(f) > llamaServerStreamInitialBufferSize || !f.take(`{"index":0,"content":`) {
		return false
	}
	text := f.text()
	if text == nil || !f.take(`,"tokens":[`) || !f.number() ||
		!f.take(`],"stop":false,"id_slot":`) || !f.number() ||
		!f.take(`,"tokens_predicted":`) || !f.number() ||
		!f.take(`,"tokens_evaluated":`) || !f.number() ||
		!f.take("}") || len(f) != 0 {
		return false
	}
	r.Content = r.text.copyToken(text)
	return true
}

func (r *nativeChatEvent) DecodeCompactEvent(event []byte) bool {
	f := nativeTokenFrame(event)
	if len(f) > llamaServerStreamInitialBufferSize || !f.take(`{"choices":[{"finish_reason":null,"index":0,"delta":{`) {
		return false
	}
	thinking := f.take(`"reasoning_content":`)
	if !thinking && !f.take(`"content":`) {
		return false
	}
	text := f.text()
	if text == nil || !f.take(`}}],"created":`) || !f.number() ||
		!f.take(`,"id":`) || f.text() == nil ||
		!f.take(`,"model":`) || f.text() == nil ||
		!f.take(`,"system_fingerprint":`) || f.text() == nil ||
		!f.take(`,"object":"chat.completion.chunk"}`) || len(f) != 0 {
		return false
	}
	r.Choices = append(r.Choices[:0], llamaServerChatChoice{})
	if thinking {
		r.Choices[0].Delta.ReasoningContent = r.text.copyToken(text)
	} else {
		r.Choices[0].Delta.Content = r.text.copyToken(text)
	}
	return true
}
