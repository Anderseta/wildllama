package server

import (
	"time"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
)

// The native chat and generate producers lend the HTTP consumer a pointer
// for each token. Keep one bounded buffer per stream for plain text deltas.
// Return nil to leave escaping, diagnostics and full responses to encoding/json.
type streamTextEncoder struct {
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
	if n > 2048 || !plainStreamString(model) || !plainStreamString(content) || !plainStreamString(thinking) {
		return nil
	}
	if cap(e.buf) < n+160 {
		e.buf = make([]byte, 0, max(256, n+160))
	}
	b := append(e.buf[:0], `{"model":"`...)
	b = append(b, model...)
	b = append(b, `","created_at":"`...)
	b, err := at.AppendText(b)
	if err != nil {
		return nil
	}
	if chat {
		b = append(b, `","message":{"role":"assistant","content":"`...)
	} else {
		b = append(b, `","response":"`...)
	}
	b = append(b, content...)
	if thinking != "" {
		b = append(b, `","thinking":"`...)
		b = append(b, thinking...)
	}
	b = append(b, '"')
	if chat {
		b = append(b, '}')
	}
	return append(b, ",\"done\":false}\n"...)
}

func emptyStreamMetrics(m *api.Metrics) bool {
	return len(m.GPUFirst) == 0 && m.SpeculativeDraftTokens == nil && m.SpeculativeAcceptedTokens == nil &&
		m.TotalDuration == 0 && m.LoadDuration == 0 && m.PromptEvalCount == 0 && m.PromptEvalCachedCount == nil &&
		m.PromptCacheReuse == nil && m.PromptEvalDuration == 0 && m.EvalCount == 0 && m.EvalDuration == 0
}

// Reject anything encoding/json might escape, including malformed UTF-8.
func plainStreamString(s string) bool {
	for _, r := range s {
		switch r {
		case '"', '\\', '<', '>', '&', '\u2028', '\u2029', utf8.RuneError:
			return false
		}
		if r < ' ' {
			return false
		}
	}
	return true
}
