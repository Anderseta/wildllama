package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/ollama/ollama/api"
)

// Auxiliary calls such as tokenization may run outside an inference slot.
// Check the child again after encoding and snapshot its port under the same
// lock as shutdown. Keep already dispatched streams free to report errors.
func (s *llamaServerRunner) newNativePost(ctx context.Context, route string, body io.Reader) (*http.Request, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s.processMu.RLock()
	port := s.port
	stopped := s.closed || s.pending != nil && s.pending.Err() != nil
	s.processMu.RUnlock()
	if stopped {
		return nil, errRunnerClosed
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d%s", port, route), body)
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if id := api.RequestID(ctx); id != "" {
		req.Header.Set("X-Request-ID", id)
	}
	return req, nil
}

// Read one complete HTTP frame, including any late transport error.
func decodeNativeReply(reader io.Reader, dst any, kind string) error {
	decoder := json.NewDecoder(reader)
	if err := decoder.Decode(dst); err != nil {
		return err
	}
	if _, err := decoder.Token(); err != io.EOF {
		if err != nil {
			return err
		}
		return fmt.Errorf("unexpected data after %s", kind)
	}
	return nil
}

// Counts and slot acknowledgements have a 64 KiB limit. Read one extra
// byte to distinguish the end of the HTTP frame from a truncated prefix.
func decodeNativeAcknowledgement(reader io.Reader, dst any, kind string) error {
	const limit = 64 << 10
	body, err := io.ReadAll(io.LimitReader(reader, limit+1))
	if err != nil {
		return err
	}
	if len(body) > limit {
		return fmt.Errorf("%s response exceeds 64 KiB", kind)
	}
	return json.Unmarshal(body, dst)
}

// A non-null native error invalidates the entire result, even over HTTP 200.
type nativeReplyError struct{}

func (*nativeReplyError) UnmarshalJSON(raw []byte) error {
	return nativeErrorStatus(raw, "native request failed")
}

func nativeErrorStatus(raw []byte, fallback string) api.StatusError {
	var detail struct {
		Code    int    `json:"code"`
		Message string `json:"message"`
	}
	if raw[0] == '"' {
		_ = json.Unmarshal(raw, &detail.Message)
	} else {
		_ = json.Unmarshal(raw, &detail)
	}
	if detail.Code < 400 || detail.Code > 599 {
		detail.Code = http.StatusInternalServerError
	}
	message := strings.TrimSpace(detail.Message)
	if message == "" {
		message = fallback
	}
	return api.StatusError{StatusCode: detail.Code, ErrorMessage: message}
}

type requestIDTransport struct{ base http.RoundTripper }

func (t requestIDTransport) RoundTrip(request *http.Request) (*http.Response, error) {
	if id := api.RequestID(request.Context()); id != "" && request.Header.Get("X-Request-ID") == "" {
		request = request.Clone(request.Context())
		request.Header.Set("X-Request-ID", id)
	}
	return t.base.RoundTrip(request)
}
