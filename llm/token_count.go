package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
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
	body, err := s.tokenizeReply(ctx, text, addSpecial, true)
	if err != nil {
		return 0, err
	}
	return decodeTokenCount(body)
}

func decodeTokenCount(body []byte) (int, error) {
	// Older runners ignore count_only and return the usual token array.
	if bytes.HasPrefix(bytes.TrimSpace(body), []byte(nativeTokensPrefix)) {
		reply, err := parseTokenizeResponse(body, true)
		return reply.count, err
	}
	var response struct {
		Error  *nativeReplyError `json:"error"`
		Count  *int              `json:"count"`
		Tokens json.RawMessage   `json:"tokens"`
	}
	if err := json.Unmarshal(body, &response); err != nil {
		return 0, err
	}
	if response.Count != nil && *response.Count >= 0 {
		return *response.Count, nil
	}
	if response.Count == nil && len(response.Tokens) > 0 {
		var ids nativeTokenIDs
		if err := json.Unmarshal(response.Tokens, &ids); err != nil {
			return 0, err
		}
		return len(ids), nil
	}
	return 0, errors.New("invalid token count from llama-server")
}
