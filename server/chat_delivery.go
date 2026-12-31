package server

import (
	"context"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

// Older backends can rely on indices alone. Assign IDs only once the
// entire batch is confirmed, without changing any runner-owned slices.
func ensureToolCallIDs(calls []api.ToolCall, history []api.Message) []api.ToolCall {
	if len(calls) == 0 {
		return calls
	}
	// A single call is the common interactive case. Check its one ID
	// directly instead of indexing the entire conversation at every turn.
	if len(calls) == 1 {
		id := calls[0].ID
		if strings.TrimSpace(id) != "" && !historyContainsCallID(history, id) {
			return calls
		}
		for {
			id = toolCallId()
			if !historyContainsCallID(history, id) {
				calls = slices.Clone(calls)
				calls[0].ID = id
				return calls
			}
		}
	}
	// Reserve even the IDs later in the batch before generating any.
	// A reused ID makes a result ambiguous and prevents compaction.
	used := make(map[string]bool, len(calls))
	for _, call := range calls {
		used[call.ID] = false
	}
	cloned := false
	replace := func(i int) {
		if !cloned {
			calls = slices.Clone(calls)
			cloned = true
		}
		for {
			id := toolCallId()
			if _, reserved := used[id]; !reserved {
				calls[i].ID = id
				used[id] = true
				return
			}
		}
	}
	for i := range calls {
		id := calls[i].ID
		if strings.TrimSpace(id) == "" || used[id] {
			replace(i)
		} else {
			used[id] = true
		}
	}
	// Index only this batch. A long agent conversation can have thousands
	// of unrelated IDs. Recheck replacements only after a real collision.
	for markHistoryConflicts(used, history) {
		for i := range calls {
			if !used[calls[i].ID] {
				replace(i)
			}
		}
	}
	return calls
}

func markHistoryConflicts(used map[string]bool, history []api.Message) bool {
	conflict := false
	for i := range history {
		if id := history[i].ToolCallID; id != "" && used[id] {
			used[id] = false
			conflict = true
		}
		for j := range history[i].ToolCalls {
			if id := history[i].ToolCalls[j].ID; used[id] {
				used[id] = false
				conflict = true
			}
		}
	}
	return conflict
}

func historyContainsCallID(history []api.Message, id string) bool {
	for i := range history {
		if history[i].ToolCallID == id {
			return true
		}
		for j := range history[i].ToolCalls {
			if history[i].ToolCalls[j].ID == id {
				return true
			}
		}
	}
	return false
}

// A non-streaming client only observes the confirmed terminal frame. Join
// deltas in the runner callback rather than boxing and synchronizing each
// token with the HTTP goroutine. Only the producer touches these builders.
type responseParts struct {
	content, thinking strings.Builder
	logprobs          []api.Logprob
}

func collectResponse(stream *bool) *responseParts {
	if stream != nil && !*stream {
		return &responseParts{}
	}
	return nil
}

func (p *responseParts) append(text, thinking string, probs []api.Logprob) {
	p.content.WriteString(text)
	p.thinking.WriteString(thinking)
	p.logprobs = append(p.logprobs, probs...)
}

func (p *responseParts) finish(text, thinking *string, probs *[]api.Logprob) {
	if p.content.Len() != 0 {
		p.content.WriteString(*text)
		*text = p.content.String()
	}
	if p.thinking.Len() != 0 {
		p.thinking.WriteString(*thinking)
		*thinking = p.thinking.String()
	}
	if len(p.logprobs) != 0 {
		*probs = append(p.logprobs, (*probs)...)
	}
}

// Both chat paths may parse calls before the last argument or the final
// transport status arrives. Stream text immediately, keep just the calls and
// one terminal frame until the runner has returned successfully.
type chatDelivery struct {
	frames    streamFrames[api.ChatResponse]
	history   []api.Message
	parts     *responseParts
	progress  llm.GenerationProgressEmitter
	pending   []api.ToolCall
	truncated bool
	final     api.ChatResponse
}

func (d *chatDelivery) emit(ctx context.Context, ch chan<- any, r *api.ChatResponse) {
	if d.final.Done {
		return
	}
	d.truncated = d.truncated || r.ToolCallsTruncated
	if d.truncated {
		d.pending, r.Message.ToolCalls = nil, nil
		r.ToolCallsTruncated = r.Done
	} else if !r.Done && len(r.Message.ToolCalls) > 0 {
		d.pending = append(d.pending, r.Message.ToolCalls...)
		r.Message.ToolCalls = nil
		if r.Message.Content == "" && r.Message.Thinking == "" && len(r.Logprobs) == 0 && r.PromptProgress == nil && r.GenerationProgress == nil {
			if d.parts != nil {
				return
			}
			r.GenerationProgress = d.progress.Next("tool_call")
			if r.GenerationProgress == nil {
				return
			}
		}
	} else if r.Done && len(d.pending) > 0 {
		r.Message.ToolCalls = append(d.pending, r.Message.ToolCalls...)
	}
	if r.Done {
		d.final = *r
		return
	}
	if d.parts != nil {
		if ctx.Err() == nil {
			d.parts.append(r.Message.Content, r.Message.Thinking, r.Logprobs)
		}
		return
	}
	d.frames.send(ctx, ch, r)
}

// A stream has one producer and one synchronous HTTP consumer. On an
// unbuffered channel, receiving the next frame guarantees that writing
// the previous frame is done. Alternate between two request-local slots
// instead of boxing a full response for every generated token. Consumers
// must finish reading a borrowed frame before receiving the next one.
type streamFrames[T api.ChatResponse | api.GenerateResponse] struct {
	slots *[2]T
	next  int
}

func (f *streamFrames[T]) send(ctx context.Context, ch chan<- any, frame *T) {
	if cap(ch) != 0 {
		sendResponse(ctx, ch, *frame)
		return
	}
	if f.slots == nil {
		f.slots = new([2]T)
	}
	slot := &f.slots[f.next]
	*slot = *frame
	if sendResponse(ctx, ch, slot) {
		f.next ^= 1
	}
	// Only the delivered frame can still be in use. Do not pin earlier
	// payloads (or a cancelled send) across a long wait for the next token.
	var zero T
	f.slots[f.next] = zero
}

func (d *chatDelivery) finish(ctx context.Context, ch chan<- any, success bool) {
	if !d.final.Done {
		return
	}
	if success && d.final.DoneReason != "" {
		if d.parts != nil {
			d.parts.finish(&d.final.Message.Content, &d.final.Message.Thinking, &d.final.Logprobs)
		}
		d.final.Message.ToolCalls = ensureToolCallIDs(d.final.Message.ToolCalls, d.history)
		sendResponse(ctx, ch, d.final)
	} else if d.parts == nil && (d.final.Message.Content != "" || d.final.Message.Thinking != "") {
		// Preserve the final piece of visible output on a late failure.
		// The caller reports the error or closes the incomplete stream.
		r := api.ChatResponse{Model: d.final.Model, CreatedAt: d.final.CreatedAt, Message: d.final.Message}
		r.Message.ToolCalls = nil
		sendResponse(ctx, ch, r)
	}
}
