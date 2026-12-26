package llm

import "context"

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
	body, err := s.tokenizeReply(ctx, text, addSpecial, true)
	if err != nil {
		return 0, err
	}
	return decodeTokenCount(body)
}

func decodeTokenCount(body []byte) (int, error) {
	reply, err := decodeNativeTokens(body, true, true)
	return reply.count, err
}
