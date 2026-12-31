package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"unicode/utf8"
)

// Borrow a long JSON-safe span directly from an immutable prompt. Template
// delimiters, quotes and line breaks near either end are encoded separately.
// Leave arbitrary code, malformed UTF-8 and JS line separators to encoding/json.
type nativePromptSpan struct {
	before, raw, after string
}

func borrowNativePrompt(input any) nativePromptSpan {
	text, ok := input.(string)
	if !ok || len(text) < 8192 {
		return nativePromptSpan{}
	}
	const edge = 256
	lo, hi := edge, len(text)-edge
	for lo < edge+utf8.UTFMax && !utf8.RuneStart(text[lo]) {
		lo++
	}
	for hi > len(text)-edge-utf8.UTFMax && !utf8.RuneStart(text[hi]) {
		hi--
	}
	if !utf8.RuneStart(text[lo]) || !utf8.RuneStart(text[hi]) {
		return nativePromptSpan{}
	}
	raw := text[lo:hi]
	if !nativePlainText(raw) {
		return nativePromptSpan{}
	}
	return nativePromptSpan{text[:lo], raw, text[hi:]}
}

// Matches strings that encoding/json writes unchanged with HTML escaping off.
func nativePlainText(raw string) bool {
	return strings.IndexByte(raw, '"') < 0 && strings.IndexByte(raw, '\\') < 0 &&
		!hasJSONControl([]byte(raw)) && utf8.ValidString(raw) &&
		!strings.Contains(raw, "\u2028") && !strings.Contains(raw, "\u2029")
}

func (p nativePromptSpan) frame(options []byte, field string) (nativeCompletionBody, error) {
	// Only sampling flags can precede the typed prompt. Raw schemas
	// follow it, even if they use the same key.
	head, tail, ok := bytes.Cut(options, []byte(field))
	if !ok {
		return nativeCompletionBody{}, fmt.Errorf("missing native prompt field %s", field)
	}
	start := make([]byte, 0, len(head)+len(field)+len(p.before)+32)
	start = append(start, head...)
	start = append(start, field[:len(field)-2]...)
	start = appendNativeText(start, p.before)
	end := appendNativeText(make([]byte, 0, len(tail)+len(p.after)+32), p.after)
	return nativeCompletionBody{head: start[:len(start)-1], text: p.raw, tail: append(end[1:], tail...)}, nil
}

// TokenCount uses the same tokenizer and special-token policy as Tokenize.
func (s *llamaServerRunner) TokenCount(ctx context.Context, text string) (int, error) {
	return s.tokenCount(ctx, text, false)
}

// CompletionTokenCount mirrors completionPromptForRequest. A rendered template
// can supply a BOS that /completion will strip before adding special tokens.
func (s *llamaServerRunner) CompletionTokenCount(ctx context.Context, prompt, leadingBOS string) (int, error) {
	return s.tokenCount(ctx, s.completionPrompt(prompt, leadingBOS), true)
}

func (s *llamaServerRunner) tokenCount(ctx context.Context, text string, addSpecial bool) (int, error) {
	reply, err := s.transientTokenReply(ctx, text, addSpecial, true)
	if err != nil {
		return 0, err
	}
	defer reply.release()
	return decodeTokenCount(reply.body)
}

func decodeTokenCount(body []byte) (int, error) {
	// Only the exact count-only reply can bypass validation of ID lists,
	// legacy fields and errors returned with a successful HTTP status.
	frame := nativeTokenFrame(body)
	var count int
	if frame.take(`{"count":`) && frame.readCount(&count) && frame.take("}") && len(frame) == 0 {
		return count, nil
	}
	reply, err := decodeNativeTokens(body, true, true)
	return reply.count, err
}

// Like generation, tokenization and batch requests are private JSON, never
// HTML. Keep template delimiters and source operators as single characters.
func encodeNativeInput(input any) (*bytes.Buffer, error) {
	var body bytes.Buffer
	enc := json.NewEncoder(&body)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(input); err != nil {
		return nil, err
	}
	body.Truncate(body.Len() - 1) // drop the encoder's trailing newline
	return &body, nil
}
