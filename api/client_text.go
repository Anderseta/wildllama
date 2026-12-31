package api

import (
	"bytes"
	"time"
	"unicode/utf8"

	"github.com/ollama/ollama/internal/jsontext"
)

// Local text streams normally use the same model name for thousands of
// consecutive frames. Keep one owned string per operation, never a slice
// into the reader's mutable buffer.
type streamTextDecoder struct {
	model string
}

// Accept only the complete, compact nonterminal layout of the native
// server. Extensions, progress, tool calls, errors and final counters still
// use encoding/json. Do not modify dst until the whole record is valid.
func (d *streamTextDecoder) decode(frame []byte, dst any) bool {
	if len(frame) > 2048+160 {
		return false
	}
	// Reject tool, progress and terminal frames before parsing the date.
	chat, isChat := dst.(*ChatResponse)
	var ok bool
	if isChat {
		frame, ok = bytes.CutSuffix(frame, []byte(`"},"done":false}`))
	} else if _, isGenerate := dst.(*GenerateResponse); isGenerate {
		frame, ok = bytes.CutSuffix(frame, []byte(`","done":false}`))
	}
	if !ok {
		return false
	}
	data, ok := bytes.CutPrefix(frame, []byte(`{"model":"`))
	if !ok {
		return false
	}
	end := plainTextEnd(data)
	name := data[:end]
	data, ok = bytes.CutPrefix(data[end:], []byte(`","created_at":"`))
	if !ok || !utf8.Valid(name) {
		return false
	}
	end = plainTextEnd(data)
	var at time.Time
	if end < 20 || end > 35 || at.UnmarshalText(data[:end]) != nil {
		return false
	}
	if isChat {
		data, ok = bytes.CutPrefix(data[end:], []byte(`","message":{"role":"assistant","content":"`))
	} else {
		data, ok = bytes.CutPrefix(data[end:], []byte(`","response":"`))
	}
	if !ok {
		return false
	}
	end = replayStringEnd(data, 0)
	if end < 0 {
		return false
	}
	var thinking string
	if end != len(data) {
		tail, ok := bytes.CutPrefix(data[end:], []byte(`","thinking":"`))
		if !ok || replayStringEnd(tail, 0) != len(tail) {
			return false
		}
		var err error
		if thinking, err = jsontext.Unescape(tail); err != nil {
			return false
		}
	}
	text, err := jsontext.Unescape(data[:end])
	if err != nil {
		return false
	}
	if d.model != string(name) {
		d.model = string(name)
	}
	if isChat {
		chat.Model, chat.CreatedAt = d.model, at
		chat.Message = Message{Role: "assistant", Content: text, Thinking: thinking}
	} else {
		gen := dst.(*GenerateResponse)
		gen.Model, gen.CreatedAt, gen.Response, gen.Thinking = d.model, at, text, thinking
	}
	return true
}
