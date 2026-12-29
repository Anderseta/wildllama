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
	// Reserve even the IDs later in the batch before generating any.
	// A reused ID makes a result ambiguous and prevents compaction.
	used := make(map[string]bool, len(calls))
	for _, call := range calls {
		used[call.ID] = false
	}
	for i := range history {
		if id := history[i].ToolCallID; id != "" {
			used[id] = true
		}
		for _, call := range history[i].ToolCalls {
			used[call.ID] = true
		}
	}
	cloned := false
	for i := range calls {
		id := calls[i].ID
		if strings.TrimSpace(id) == "" || used[id] {
			if !cloned {
				calls = slices.Clone(calls)
				cloned = true
			}
			for {
				id = toolCallId()
				if _, reserved := used[id]; !reserved {
					break
				}
			}
			calls[i].ID = id
		}
		used[id] = true
	}
	return calls
}

// Both chat paths may parse calls before the last argument or the final
// transport status arrives. Stream text immediately, keep just the calls and
// one terminal frame until the runner has returned successfully.
type chatDelivery struct {
	history   []api.Message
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
	sendResponse(ctx, ch, *r)
}

func (d *chatDelivery) finish(ctx context.Context, ch chan<- any, success bool) {
	if !d.final.Done {
		return
	}
	if success && d.final.DoneReason != "" {
		d.final.Message.ToolCalls = ensureToolCallIDs(d.final.Message.ToolCalls, d.history)
		sendResponse(ctx, ch, d.final)
	} else if d.final.Message.Content != "" || d.final.Message.Thinking != "" {
		// Preserve the final piece of visible output on a late failure.
		// The caller reports the error or closes the incomplete stream.
		r := api.ChatResponse{Model: d.final.Model, CreatedAt: d.final.CreatedAt, Message: d.final.Message}
		r.Message.ToolCalls = nil
		sendResponse(ctx, ch, r)
	}
}
