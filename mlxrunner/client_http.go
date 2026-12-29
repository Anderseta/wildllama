package mlxrunner

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/streamio"
)

var errClientClosed = errors.New("mlx runner client is closed")

// The runner is another process of this binary on a fixed loopback endpoint.
// Use its canonical routes directly and never replay large prompts elsewhere.
var runnerHTTPClient = &http.Client{
	CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
}

// Caller holds mu. A client belongs to one child for its entire lifetime.
func (c *Client) lifetimeLocked() context.Context {
	if c.lifetime == nil {
		c.lifetime, c.stop = context.WithCancel(context.Background())
	}
	return c.lifetime
}

func (c *Client) lastError() string {
	c.mu.Lock()
	status := c.status
	c.mu.Unlock()
	return status.LastError()
}

// Tie all MLX calls, including background memory probes, to the live child.
// Closing the client must interrupt reads even if the caller is still active.
func (c *Client) request(ctx context.Context, path, contentType string, body io.Reader, consume func(context.Context, io.Reader) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	c.mu.Lock()
	if c.closed || c.HasExited() || c.port == 0 {
		c.mu.Unlock()
		return errClientClosed
	}
	port, life := c.port, c.lifetimeLocked()
	c.mu.Unlock()
	if life.Err() != nil {
		return errClientClosed
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	stop := context.AfterFunc(life, cancel)
	defer stop()
	method := http.MethodPost
	if body == nil {
		method = http.MethodGet
	}
	req, err := http.NewRequestWithContext(ctx, method, fmt.Sprintf("http://127.0.0.1:%d%s", port, path), body)
	if err != nil {
		return err
	}
	if contentType != "" {
		req.Header.Set("Content-Type", contentType)
	}
	resp, err := c.client.Do(req)
	if err != nil {
		return c.transportError(ctx, err)
	}
	closeBody := sync.OnceValue(resp.Body.Close)
	defer closeBody()
	stopClose := context.AfterFunc(ctx, func() { _ = closeBody() })
	defer stopClose()
	if resp.StatusCode != http.StatusOK {
		const maxError = 64 << 10
		timer := time.AfterFunc(2*time.Second, func() { _ = closeBody() })
		defer timer.Stop()
		data, err := io.ReadAll(io.LimitReader(resp.Body, maxError+1))
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if err != nil && len(data) == 0 {
			return c.transportError(ctx, err)
		}
		message := strings.TrimSpace(string(data[:min(len(data), maxError)]))
		if len(data) > maxError {
			message += "…"
		}
		return api.StatusError{StatusCode: resp.StatusCode, ErrorMessage: message}
	}
	if len(resp.Header.Values("Content-Range")) != 0 {
		return errors.New("unexpected partial MLX response")
	}
	if err := consume(ctx, resp.Body); err != nil {
		return err
	}
	if life.Err() != nil || c.HasExited() {
		return errClientClosed
	}
	return ctx.Err()
}

// Non-streaming replies are one complete document. Decode into a private
// value so a truncated reply cannot publish partial tokens or memory data.
func mlxReply[T any](ctx context.Context, c *Client, path, contentType string, body io.Reader, limit int64, dst *T) error {
	var value *T
	err := c.request(ctx, path, contentType, body, func(ctx context.Context, r io.Reader) error {
		wire := &io.LimitedReader{R: r, N: limit + 1}
		if err := streamio.NewDecoder(wire).DecodeOne(ctx, &value, "MLX response"); err != nil {
			return err
		}
		if value == nil {
			return errors.New("empty MLX response")
		}
		if wire.N == 0 {
			return fmt.Errorf("MLX response exceeds %d bytes", limit)
		}
		return nil
	})
	if err != nil {
		return err
	}
	*dst = *value
	return nil
}
