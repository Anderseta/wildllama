package llm

import (
	"context"
	"io"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Cancellation must break a pending Read even on transports that do not
// interrupt it themselves. The timer and normal exit share the same Close.
func streamBodyCloser(ctx context.Context, body io.Closer) func() error {
	closeBody := sync.OnceValue(body.Close)
	stop := context.AfterFunc(ctx, func() { _ = closeBody() })
	return func() error {
		stop()
		return closeBody()
	}
}

// Allow normal backend cleanup (callbacks may immediately tokenize), without
// letting a completed SSE response hold its slot until the caller times out.
func closeTerminalStream(ctx context.Context, closeBody func() error, body io.Reader) error {
	var expired atomic.Bool
	timer := time.AfterFunc(250*time.Millisecond, func() { expired.Store(true); _ = closeBody() })
	defer timer.Stop()
	// Bytes already in the SSE scanner are consumed from the transport. Bound
	// the remainder before reading, including empty lines and unterminated data.
	if ctx.Err() == nil {
		_, _ = io.CopyN(io.Discard, body, 64<<10)
	}
	timer.Stop()
	err := closeBody()
	if ctx.Err() != nil {
		return ctx.Err()
	}
	// The terminal frame already supplied the result. A stalled/truncated tail
	// cannot revoke it; its only remaining purpose was closing the transport.
	if expired.Load() {
		return nil
	}
	return err
}

// A failed HTTP request is already terminal. Bound diagnostic size and time
// even if the local runner leaves the connection open or truncates the body.
func (s *llamaServerRunner) streamHTTPError(ctx context.Context, res *http.Response, closeBody func() error, memoryVersion uint64) error {
	const maxDetails = 64 << 10
	timer := time.AfterFunc(2*time.Second, func() { _ = closeBody() })
	defer timer.Stop()
	body, err := io.ReadAll(io.LimitReader(res.Body, maxDetails+1))
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if len(body) > maxDetails {
		body = append(body[:maxDetails], "\n[runner error details truncated]"...)
	}
	if len(body) == 0 {
		message := http.StatusText(res.StatusCode)
		if err != nil {
			message += ": " + err.Error()
		}
		return s.runtimeStreamError(message, memoryVersion, res.StatusCode)
	}
	return s.runtimeStreamBodyError(body, memoryVersion, res.StatusCode)
}

// Only a recognized finish can publish Done, tools, metrics or a checkpoint.
// An interrupted generation can still carry a syntactically complete tool call.
func (s *llamaServerRunner) terminalReason(reason string, memoryVersion uint64, chat bool) (DoneReason, error) {
	switch strings.ToLower(strings.TrimSpace(reason)) {
	case "stop":
		return DoneReasonStop, nil
	case "tool_calls":
		if chat {
			return DoneReasonStop, nil
		}
	case "", "none", "word", "eos":
		// /completion has an explicit stop flag. Older runners can omit
		// stop_type and native empty prompts return "none".
		if !chat {
			return DoneReasonStop, nil
		}
	case "limit", "length", "max_tokens":
		// Native and OpenAI-compatible routes use different names for the
		// same limit. Never synthesize missing tool arguments at this point.
		return DoneReasonLength, nil
	}
	return 0, s.runtimeStreamError("llama-server interrupted generation: "+reason, memoryVersion, http.StatusInternalServerError)
}
