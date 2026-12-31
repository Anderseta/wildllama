package server

import (
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/jsontext"
)

// The native chat and generate producers lend the HTTP consumer a pointer
// for each token. Keep one bounded buffer per stream for short text and
// code fragments. Leave diagnostics and full responses to encoding/json.
type streamTextEncoder struct {
	// Retain just the encoded header through the opening timestamp quote.
	// It owns the model bytes without borrowing the request or response.
	buf []byte
}

func (e *streamTextEncoder) encode(frame any) []byte {
	var model, content, thinking string
	var at time.Time
	var chat bool
	switch r := frame.(type) {
	case *api.ChatResponse:
		m := &r.Message
		if r.Done || r.DoneReason != "" || r.ToolCallsTruncated || r.DebugInfo != nil ||
			r.PromptProgress != nil || r.GenerationProgress != nil || len(r.Logprobs) != 0 ||
			r.RemoteModel != "" || r.RemoteHost != "" || !emptyStreamMetrics(&r.Metrics) ||
			m.Role != "assistant" || len(m.Images) != 0 || len(m.ToolCalls) != 0 ||
			m.ToolName != "" || m.ToolCallID != "" {
			return nil
		}
		chat = true
		model, at, content, thinking = r.Model, r.CreatedAt, m.Content, m.Thinking
	case *api.GenerateResponse:
		if r.Done || r.DoneReason != "" || r.ToolCallsTruncated || r.DebugInfo != nil ||
			r.PromptProgress != nil || len(r.Logprobs) != 0 || len(r.Context) != 0 ||
			r.RemoteModel != "" || r.RemoteHost != "" || !emptyStreamMetrics(&r.Metrics) ||
			len(r.ToolCalls) != 0 {
			return nil
		}
		model, at, content, thinking = r.Model, r.CreatedAt, r.Response, r.Thinking
	default:
		return nil
	}

	n := len(model) + len(content) + len(thinking)
	if n > 2048 {
		return nil
	}
	// Even a six-byte JSON escape for every input byte must fit the
	// existing 2048-byte payload budget. Long plain text still fits.
	plain := jsontext.Plain(content) && jsontext.Plain(thinking)
	if !plain && len(model)+6*(len(content)+len(thinking)) > 2048 {
		return nil
	}
	const prefix = `{"model":"`
	const date = `","created_at":"`
	end := len(prefix) + len(model)
	if cap(e.buf) < n+160 {
		e.buf = make([]byte, 0, max(256, n+160))
	}
	if len(e.buf) != end+len(date) || string(e.buf[len(prefix):end]) != model {
		if !jsontext.Plain(model) {
			return nil
		}
		e.buf = append(e.buf[:0], prefix...)
		e.buf = append(e.buf, model...)
		e.buf = append(e.buf, date...)
	}
	b, err := at.AppendText(e.buf)
	if err != nil {
		return nil
	}
	if chat {
		b = append(b, `","message":{"role":"assistant","content":"`...)
	} else {
		b = append(b, `","response":"`...)
	}
	if plain {
		b = append(b, content...)
	} else {
		b = jsontext.AppendEscaped(b, content)
	}
	if thinking != "" {
		b = append(b, `","thinking":"`...)
		if plain {
			b = append(b, thinking...)
		} else {
			b = jsontext.AppendEscaped(b, thinking)
		}
	}
	b = append(b, '"')
	if chat {
		b = append(b, '}')
	}
	b = append(b, ",\"done\":false}\n"...)
	if cap(b) <= 2048+160 {
		e.buf = b[:end+len(date)]
	}
	return b
}

func emptyStreamMetrics(m *api.Metrics) bool {
	return len(m.GPUFirst) == 0 && m.SpeculativeDraftTokens == nil && m.SpeculativeAcceptedTokens == nil &&
		m.TotalDuration == 0 && m.LoadDuration == 0 && m.PromptEvalCount == 0 && m.PromptEvalCachedCount == nil &&
		m.PromptCacheReuse == nil && m.PromptEvalDuration == 0 && m.EvalCount == 0 && m.EvalDuration == 0
}
