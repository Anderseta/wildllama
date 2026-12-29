package mlxrunner

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"

	"github.com/ollama/ollama/internal/streamio"
	"github.com/ollama/ollama/llm"
)

var _ llm.Speaker = (*Client)(nil)

func (c *Client) Speech(ctx context.Context, input llm.SpeechRequest, fn func([]byte) error) error {
	data, err := json.Marshal(input)
	if err != nil {
		return err
	}
	return c.request(ctx, "/v1/audio/speech", "application/json", bytes.NewReader(data), func(ctx context.Context, source io.Reader) error {
		buf := make([]byte, 32<<10)
		for {
			n, err := streamio.ReadSome(source, buf)
			if e := ctx.Err(); e != nil {
				return e
			}
			if n > 0 {
				if err := fn(buf[:n]); err != nil {
					return err
				}
			}
			if errors.Is(err, io.EOF) {
				return nil
			} else if err != nil {
				return err
			}
		}
	})
}
