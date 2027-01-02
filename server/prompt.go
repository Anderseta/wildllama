package server

import (
	"context"
	"errors"
	"log/slog"
	"math"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/template"
)

type tokenCountFunc func(context.Context, string) (int, error)

type completionSizing struct {
	prepared *llm.PreparedCompletionPrompt
}

// The first candidate is always the complete history. Once it doesn't fit,
// discard its IDs and keep the cheaper count-only path for all shorter probes.
func (p *completionSizing) counter(r llm.LlamaServer, leadingBOS string, messages []api.Message, shift, prepare bool) tokenCountFunc {
	count := completionTokenCounter(r, leadingBOS)
	preparer, ok := r.(interface {
		PrepareCompletionPrompt(context.Context, string, string, bool) (int, *llm.PreparedCompletionPrompt, error)
	})
	if !ok || !prepare || countChatImages(messages) != 0 {
		return count
	}
	first := true
	return func(ctx context.Context, prompt string) (int, error) {
		if !first {
			p.prepared = nil
			return count(ctx, prompt)
		}
		first = false
		n, prepared, err := preparer.PrepareCompletionPrompt(ctx, prompt, leadingBOS, shift)
		p.prepared = prepared
		return n, err
	}
}

func completionTokenCounter(r llm.LlamaServer, leadingBOS string) tokenCountFunc {
	if counter, ok := r.(interface {
		CompletionTokenCount(context.Context, string, string) (int, error)
	}); ok {
		return func(ctx context.Context, prompt string) (int, error) {
			return counter.CompletionTokenCount(ctx, prompt, leadingBOS)
		}
	}
	return promptTokenCounter(r)
}

func promptTokenCounter(r llm.LlamaServer) tokenCountFunc {
	if counter, ok := r.(interface {
		TokenCount(context.Context, string) (int, error)
	}); ok {
		return counter.TokenCount
	}
	return func(ctx context.Context, text string) (int, error) {
		tokens, err := r.Tokenize(ctx, text)
		return len(tokens), err
	}
}

// chatPrompt accepts a list of messages and returns the prompt and media that should be used for the next chat turn.
// chatPrompt truncates any messages that exceed the context window of the model, making sure to always include 1) the
// latest message and 2) system and developer instructions
func chatPrompt(ctx context.Context, m *Model, countTokens tokenCountFunc, opts *api.Options, msgs []api.Message, tools []api.Tool, think *api.ThinkValue, truncate bool) (prompt string, media []llm.MediaData, _ error) {
	currMsgIdx := 0
	countedStart := -1
	var countedPrompt string
	var textOnly bool
	history := promptHistory{messages: msgs}

	if truncate {
		textOnly = !slices.ContainsFunc(msgs, func(message api.Message) bool { return len(message.Images) > 0 })
		var budget chatMediaBudget
		var err error
		if !textOnly {
			budget, err = estimateChatMedia(ctx, m, msgs, true, opts)
			if err != nil {
				return "", nil, err
			}
		}
		var scratch []api.Message
		var keepFit bool
		sizer := promptSizer{allowMediaWindows: true, media: budget}
		currMsgIdx, err = sizer.fittingStart(ctx, msgs, opts.NumCtx, func(valid []bool) int {
			return sizer.monotonicLimit(m, msgs, false, valid)
		}, func(i int) (int, error) {
			// A failed probe can be the last step of a binary search.
			// Keep one fitting render across probes, bounded so large
			// requests don't hold two huge prompt strings simultaneously.
			if !keepFit {
				countedPrompt, countedStart = "", -1
			}
			candidate := msgs
			// Isolate custom renderers and number media on the selected copy.
			if i > 0 || !textOnly || m.Config.Renderer != "" {
				scratch = history.selectInto(scratch, i)
				candidate = scratch
			}
			if !textOnly && m.Config.Renderer == "" {
				numberPromptImages(candidate)
			}
			p, err := renderPrompt(m, candidate, tools, think)
			if err != nil {
				return 0, err
			}
			textTokens, err := countTokens(ctx, p)
			if err != nil {
				return 0, err
			}
			if textTokens < 0 {
				return 0, errors.New("runner returned a negative chat token count")
			}
			mediaTokens := budget.at(i)
			total := math.MaxInt
			if mediaTokens <= math.MaxInt-textTokens {
				total = textTokens + mediaTokens
			}
			if !keepFit || total <= opts.NumCtx {
				countedPrompt, countedStart = p, i
				keepFit = total <= opts.NumCtx && len(p) <= 1<<20
			}
			return total, nil
		})
		if err != nil {
			return "", nil, err
		}
	}

	if currMsgIdx > 0 {
		slog.Debug("truncating input messages which exceed context length", "start", currMsgIdx)
	}
	if countedStart == currMsgIdx && textOnly {
		return countedPrompt, nil, nil
	}

	selected := msgs
	if currMsgIdx > 0 {
		selected = history.selectInto(nil, currMsgIdx)
	}
	if countedStart == currMsgIdx {
		// Classify attachments only for the winning history. The counted
		// prompt already has the corresponding IDs, including pinned media.
		media, err := promptMedia(m, selected)
		if err != nil {
			return "", nil, err
		}
		return countedPrompt, media, nil
	}
	renderMsgs, media, err := imageTaggedMessages(m, selected, false)
	if err != nil {
		return "", nil, err
	}

	p, err := renderPrompt(m, renderMsgs, tools, think)
	if err != nil {
		return "", nil, err
	}

	return p, media, nil
}

const promptLinearToolLimit = 8

// A tool response must retain the assistant call that produced it.
func promptTruncationStarts(messages []api.Message) []bool {
	// In ordinary histories each result immediately follows its assistant
	// or another result in the same group. Only such results are illegal
	// cut points. Defer the ownership index until an ambiguous boundary.
	result := make([]bool, len(messages))
	var group []api.ToolCall
	var parallel promptToolGroup
	for i := range messages {
		msg := &messages[i]
		if msg.Role == "tool" {
			if len(group) > promptLinearToolLimit {
				if msg.ToolCallID == "" || parallel.contains(group, i, msg.ToolCallID) {
					continue
				}
			} else if adjacentToolResult(group, msg.ToolCallID) {
				continue
			}
			return indexedPromptStarts(messages, result)
		}
		result[i] = true
		group = nil
		if msg.Role == "assistant" {
			group = msg.ToolCalls
			if len(group) > promptLinearToolLimit {
				parallel.start = i + 1
				clear(parallel.ids)
			}
		}
	}
	return result
}

func adjacentToolResult(group []api.ToolCall, id string) bool {
	if id == "" {
		return len(group) > 0
	}
	for i := range group {
		if group[i].ID == id {
			return true
		}
	}
	return false
}

type promptToolGroup struct {
	start int
	ids   map[string]struct{}
}

func (g *promptToolGroup) contains(group []api.ToolCall, index int, id string) bool {
	// Parallel results often arrive in call order. On a mismatch, index
	// only this assistant's calls. Cap the reusable map so clearing it
	// stays cheap even after one unusually wide batch.
	if offset := index - g.start; offset < len(group) && group[offset].ID == id {
		return true
	}
	if len(group) > 128 {
		return false
	}
	if len(g.ids) == 0 {
		if g.ids == nil {
			g.ids = make(map[string]struct{}, len(group))
		}
		for i := range group {
			g.ids[group[i].ID] = struct{}{}
		}
	}
	_, found := g.ids[id]
	return found
}

func indexedPromptStarts(messages []api.Message, result []bool) []bool {
	var changes []int
	owners := make(map[string]int)
	lastOwner := -1
	for index := range messages {
		message := &messages[index]
		if message.Role == "user" {
			lastOwner = -1
		}
		if message.Role == "assistant" && len(message.ToolCalls) > 0 {
			lastOwner = index
			for _, call := range message.ToolCalls {
				if call.ID != "" {
					owners[call.ID] = index
				}
			}
		}
		if message.Role == "tool" {
			owner := lastOwner
			if message.ToolCallID != "" {
				if found, exists := owners[message.ToolCallID]; exists {
					owner = found
				}
			}
			if owner >= 0 && owner < index {
				if changes == nil {
					changes = make([]int, len(messages)+1)
				}
				changes[owner+1]++
				changes[index+1]--
			}
		}
	}
	if changes == nil {
		for i := range result {
			result[i] = true
		}
		return result
	}
	active := 0
	for index := range messages {
		active += changes[index]
		result[index] = active == 0
	}
	return result
}

// Number placeholders on a private copy. Each cut restarts the attachment IDs.
func numberPromptImages(msgs []api.Message) {
	next := 0
	for i, msg := range msgs {
		if len(msg.Images) > 0 {
			msgs[i].Content = renderers.NumberImagePlaceholders(msg.Content, next, len(msg.Images), false)
			next += len(msg.Images)
		}
	}
}

func promptMedia(m *Model, msgs []api.Message) ([]llm.MediaData, error) {
	var media []llm.MediaData
	singleImage := m.hasFamily("mllama")
	for _, msg := range msgs {
		if singleImage && len(msg.Images) > 1 {
			return nil, errors.New("this model only supports one image while more than one image requested")
		}
		for _, data := range msg.Images {
			media = append(media, llm.NewMediaData(len(media), data))
		}
	}
	return media, nil
}

func imageTaggedMessages(m *Model, msgs []api.Message, clearImages bool) ([]api.Message, []llm.MediaData, error) {
	media, err := promptMedia(m, msgs)
	if err != nil {
		return nil, nil, err
	}
	renderMsgs := slices.Clone(msgs)
	if m.Config.Renderer == "" {
		numberPromptImages(renderMsgs)
	}
	if clearImages {
		for i := range renderMsgs {
			renderMsgs[i].Images = nil
		}
	}

	return renderMsgs, media, nil
}

// Some native Qwen templates reject even a second leading instruction. Other
// templates may implement developer roles or accept interleaved instructions.
func nativeInstructionMessages(m *Model, messages []api.Message) ([]api.Message, error) {
	if m == nil || !strings.HasPrefix(m.metadata.String("general.architecture"), "qwen") {
		return messages, nil
	}
	for i := range messages {
		message := &messages[i]
		if message.Role == "developer" || (i > 0 && message.Role == "system") {
			source := m.metadata.String("tokenizer.chat_template")
			if strings.Contains(source, "raise_exception('System message must be at the beginning.')") && !strings.Contains(source, "developer") {
				normalized, err := renderers.NormalizeQwenInstructionMessages(messages)
				if err != nil {
					return nil, api.StatusError{StatusCode: 400, ErrorMessage: err.Error()}
				}
				return normalized, nil
			}
			break
		}
	}
	return messages, nil
}

// Go templates issue many small writes for alternating turns. Reserve room
// before appending and return the builder's final string without copying it.
type promptWriter struct{ strings.Builder }

func (w *promptWriter) Write(p []byte) (int, error) {
	w.Grow(len(p))
	return w.Builder.Write(p)
}

func renderPrompt(m *Model, msgs []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	if m.Config.Renderer != "" {
		rendererName := resolveRendererName(m)
		rendered, err := renderers.RenderWithRenderer(rendererName, msgs, tools, think)
		if err != nil {
			return "", err
		}
		return rendered, nil
	}

	var b promptWriter
	thinkVal := false
	thinkLevel := ""
	if think != nil {
		thinkVal = think.Bool()
		thinkLevel = think.String()
	}
	if err := m.Template.Execute(&b, template.Values{Messages: msgs, Tools: tools, Think: thinkVal, ThinkLevel: thinkLevel, IsThinkSet: think != nil}); err != nil {
		return "", err
	}
	return b.String(), nil
}
