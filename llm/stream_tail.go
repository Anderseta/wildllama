package llm

import (
	"context"
	"io"
	"net/http"
	"strings"
	"sync/atomic"
	"time"
)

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

func (s *llamaServerRunner) streamHTTPError(ctx context.Context, res *http.Response, memoryVersion uint64) error {
	body, err := readNativeResponse(ctx, res)
	if err != nil {
		return err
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
