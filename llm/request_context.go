package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/streamio"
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

// Private runner routes return HTTP 200 for both JSON and SSE. A partial
// reply can itself contain valid JSON or even a terminal SSE event. Never
// treat those bytes as a completed operation. Leave error responses to the
// route-specific handlers (including older runners' feature fallbacks).
func (s *llamaServerRunner) doNative(req *http.Request) (*http.Response, error) {
	res, err := s.httpClient().Do(req)
	if err != nil {
		return nil, err
	}
	if res.StatusCode < 400 && (res.StatusCode != http.StatusOK || len(res.Header.Values("Content-Range")) != 0) {
		res.Body.Close()
		return nil, fmt.Errorf("incomplete llama-server response to %s (HTTP %d)", req.URL.Path, res.StatusCode)
	}
	ctx := req.Context()
	closeBody := sync.OnceValue(res.Body.Close)
	// Legacy and in-process transports can omit the length (zero or -1).
	// Only enforce a positive length. Error details are best-effort.
	remaining := int64(-1)
	if res.StatusCode == http.StatusOK && res.ContentLength > 0 {
		remaining = res.ContentLength
	}
	res.Body = &nativeResponseBody{
		ctx: ctx, body: res.Body, closeBody: closeBody, remaining: remaining,
		stop: context.AfterFunc(ctx, func() { _ = closeBody() }),
	}
	return res, nil
}

// Even HTTP 200 replies can stall mid-frame. Share a single close among
// cancellation, terminal cleanup, diagnostic timeouts and normal exit.
type nativeResponseBody struct {
	ctx       context.Context
	body      io.Reader
	remaining int64
	closeBody func() error
	stop      func() bool
}

func (b *nativeResponseBody) Read(p []byte) (int, error) {
	n, err := streamio.ReadSome(b.body, p)
	// A transport may report EOF or a closed connection after cancellation.
	// Do not let it complete a partial reply or obscure the reason for exit.
	if cause := b.ctx.Err(); cause != nil {
		return 0, cause
	}
	if b.remaining >= 0 {
		if int64(n) > b.remaining {
			return 0, streamio.ErrExcessLength
		}
		b.remaining -= int64(n)
		if err == io.EOF && b.remaining != 0 {
			return n, io.ErrUnexpectedEOF
		}
	}
	return n, err
}

func (b *nativeResponseBody) Close() error {
	b.stop()
	return b.closeBody()
}

// Read and close a buffered reply. Successful payloads can contain an entire
// prompt or token list. A failed request only needs a bounded diagnostic,
// even if the runner truncates it or holds the connection open.
func readNativeResponse(ctx context.Context, res *http.Response) ([]byte, error) {
	defer res.Body.Close()
	if res.StatusCode < 400 {
		return readNativeReply(res.Body, res.ContentLength)
	}
	const maxDetails = 64 << 10
	timer := time.AfterFunc(2*time.Second, func() { _ = res.Body.Close() })
	defer timer.Stop()
	body, err := io.ReadAll(io.LimitReader(res.Body, maxDetails+1))
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	if len(body) > maxDetails {
		body = append(body[:maxDetails], "\n[runner error details truncated]"...)
	}
	if len(body) == 0 {
		message := http.StatusText(res.StatusCode)
		if err != nil {
			message += ": " + err.Error()
		}
		body = []byte(message)
	}
	return body, nil
}

// Read one complete HTTP frame, including any late transport error.
func decodeNativeReply(reader io.Reader, dst any, kind string) error {
	return streamio.NewDecoder(reader).DecodeOne(context.Background(), dst, kind)
}

// Counts and slot acknowledgements have a 64 KiB limit. Read one extra
// byte to distinguish the end of the HTTP frame from a truncated prefix.
func decodeNativeAcknowledgement(reader io.Reader, dst any, kind string) error {
	const limit = 64 << 10
	body, err := streamio.ReadPrefix(reader, limit+1)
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

// Runners return both integer and quoted HTTP codes. Symbolic provider
// codes and success statuses must not override an outer error status.
func nativeErrorCode(raw json.RawMessage) int {
	if len(raw) == 5 && raw[0] == '"' && raw[4] == '"' {
		raw = raw[1:4]
	}
	if len(raw) == 3 {
		if code, err := strconv.Atoi(string(raw)); err == nil && code >= 400 && code <= 599 {
			return code
		}
	}
	return 0
}

func nativeErrorStatus(raw []byte, fallback string) api.StatusError {
	var detail struct {
		Code    json.RawMessage `json:"code"`
		Message string          `json:"message"`
	}
	if raw[0] == '"' {
		_ = json.Unmarshal(raw, &detail.Message)
	} else {
		_ = json.Unmarshal(raw, &detail)
	}
	code := nativeErrorCode(detail.Code)
	if code == 0 {
		code = http.StatusInternalServerError
	}
	message := strings.TrimSpace(detail.Message)
	if message == "" {
		message = fallback
	}
	return api.StatusError{StatusCode: code, ErrorMessage: message}
}

type requestIDTransport struct{ base http.RoundTripper }

func (t requestIDTransport) RoundTrip(request *http.Request) (*http.Response, error) {
	if id := api.RequestID(request.Context()); id != "" && request.Header.Get("X-Request-ID") == "" {
		request = request.Clone(request.Context())
		request.Header.Set("X-Request-ID", id)
	}
	return t.base.RoundTrip(request)
}
