package llm

import (
	"bytes"
	"context"
	"encoding/json"
)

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
