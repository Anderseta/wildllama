package server

import (
	"context"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

// Both chat paths may parse calls before the last argument or the final
// transport status arrives. Stream text immediately, keep just the calls and
// one terminal frame until the runner has returned successfully.
type chatDelivery struct {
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
		sendResponse(ctx, ch, d.final)
	} else if d.final.Message.Content != "" || d.final.Message.Thinking != "" {
		// Preserve the final piece of visible output on a late failure.
		// The caller reports the error or closes the incomplete stream.
		r := api.ChatResponse{Model: d.final.Model, CreatedAt: d.final.CreatedAt, Message: d.final.Message}
		r.Message.ToolCalls = nil
		sendResponse(ctx, ch, r)
	}
}
