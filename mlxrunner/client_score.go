package mlxrunner

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"

	"github.com/ollama/ollama/llm"
)

var _ llm.Scorer = (*Client)(nil)

func (c *Client) Score(ctx context.Context, input llm.ScoreRequest) (llm.ScoreResponse, error) {
	var result llm.ScoreResponse
	data, err := json.Marshal(input)
	if err != nil {
		return result, err
	}
	err = mlxReply(ctx, c, "/v1/score", "application/json", bytes.NewReader(data), 64<<20, &result)
	if err != nil {
		return llm.ScoreResponse{}, err
	}
	if len(result.Logits) == 0 || result.InputTokens < 0 || result.OutputTokens < 0 || result.CachedTokens != nil && (*result.CachedTokens < 0 || *result.CachedTokens > result.InputTokens) {
		return llm.ScoreResponse{}, errors.New("invalid MLX score response")
	}
	return result, nil
}
