package llm

import (
	"bytes"
	"context"
	"slices"

	"github.com/ollama/ollama/api"
)

// ChatSnapshotPreparer returns an immutable submission for accepted histories.
type ChatSnapshotPreparer interface {
	PrepareChatSnapshot(context.Context, ChatRequest, string, int) (int, PreparedChat, error)
}

// ChatSnapshotProbes shares encoded text between successive cuts of one
// immutable request. Template rendering and token counting still run on
// every candidate. Keep this state local to the history search.
type ChatSnapshotProbes struct {
	Runner  ChatSnapshotPreparer
	Key     string
	Budget  int
	history nativeWindowIndex
}

// Prepare starts with the complete request (start zero). Subsequent probes
// retain the sorted pinned instructions preceding start and the suffix.
func (p *ChatSnapshotProbes) Prepare(ctx context.Context, req ChatRequest, start int, pinned []int) (int, PreparedChat, error) {
	if err := ctx.Err(); err != nil {
		return 0, nil, err
	}
	s, native := p.Runner.(*llamaServerRunner)
	if start == 0 {
		p.history = nativeWindowIndex{}
		if native && p.Key != "" && p.Budget > 0 && len(req.Messages) >= 32 && !(req.Logprobs && len(req.Tools) > 0) {
			reply, err := s.applyChatTemplate(ctx, req, countTemplateOnly, p.Key, p.Budget)
			if err != nil {
				return 0, nil, err
			}
			if reply.rejectedBody != nil && !slices.ContainsFunc(req.Messages, func(m api.Message) bool { return len(m.Images) != 0 }) {
				p.history = indexNativeWindows(reply.rejectedBody, len(req.Messages))
			}
			return s.finishChatSnapshot(ctx, req, p.Key, reply)
		}
	} else if native && p.Key != "" && p.Budget > 0 {
		if body := p.history.cut(start, pinned, len(req.Messages)); !body.empty() {
			window := 0
			if s.requestDisablesShift(req.Shift) {
				window = s.options.NumCtx
			}
			flags := nativeChatRequest{CountTokens: true, Stream: true}
			reply, err := s.postNativeTemplate(ctx, &flags, body, p.Key, p.Budget, true, window)
			if err != nil {
				return 0, nil, err
			}
			return s.finishChatSnapshot(ctx, req, p.Key, reply)
		}
	}
	return p.Runner.PrepareChatSnapshot(ctx, req, p.Key, p.Budget)
}

// Only index the runner's own compact text wire, after an actual overflow.
// Tool arguments, role names, content and reasoning are all escaped strings.
// None can contain an unescaped field delimiter. Arbitrary JSON schemas
// follow min_p. New layouts, media and large histories use the full encoder.
type nativeWindowIndex struct {
	wire   []byte
	starts []uint32
}

func indexNativeWindows(wire []byte, count int) nativeWindowIndex {
	const header = `,"messages":[`
	const first = `{"content":"`
	if count <= 0 || count > 16384 || len(wire) < 4096 || cap(wire) > 1<<20 {
		return nativeWindowIndex{}
	}
	pos := bytes.Index(wire, []byte(header))
	if pos < 0 {
		return nativeWindowIndex{}
	}
	pos += len(header)
	end := bytes.Index(wire[pos:], []byte(`],"min_p":`))
	if end <= 0 {
		return nativeWindowIndex{}
	}
	end += pos
	starts := make([]uint32, count)
	for i := range starts {
		if !bytes.HasPrefix(wire[pos:end], []byte(first)) {
			return nativeWindowIndex{}
		}
		starts[i] = uint32(pos)
		next := bytes.Index(wire[pos:end], []byte("},"+first))
		if next < 0 {
			if i+1 != count || wire[end-1] != '}' {
				return nativeWindowIndex{}
			}
			break
		}
		if i+1 == count {
			return nativeWindowIndex{}
		}
		pos += next + 2
	}
	return nativeWindowIndex{wire: wire, starts: starts}
}

// Keep a leading run of system/developer turns with the exact suffix. Fall
// back for interleaved pinned turns rather than rebuilding individual spans.
func (h nativeWindowIndex) cut(start int, pinned []int, selected int) nativeChatWire {
	if start <= 0 || start >= len(h.starts) {
		return nativeChatWire{}
	}
	keep := 0
	for _, index := range pinned {
		if index >= start {
			break
		}
		if index != keep {
			return nativeChatWire{}
		}
		keep++
	}
	if keep+len(h.starts)-start != selected {
		return nativeChatWire{}
	}
	return nativeChatWire{h.wire[:h.starts[keep]], h.wire[h.starts[start]:]}
}
