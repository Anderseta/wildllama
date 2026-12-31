package parsers

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/logutil"
)

// TODO: call the init function
const (
	CollectingThinkingContent qwenParserState = iota
	CollectingContent
	CollectingToolContent
	ThinkingDoneEatingWhitespace
	ToolCallDoneEatingWhitespace
)

const (
	thinkingCloseTag = "</think>"
)

type Qwen3VLParser struct {
	state              qwenParserState
	buffer             strings.Builder
	utf8Tail           streamUTF8Tail
	toolScan           qwenJSONToolScan
	tools              []api.Tool
	callIndex          int
	hasThinkingSupport bool
}

func (p *Qwen3VLParser) HasToolSupport() bool {
	return true
}

func (p *Qwen3VLParser) HasThinkingSupport() bool {
	return p.hasThinkingSupport
}

func (p *Qwen3VLParser) ThinkingClose() []string {
	if p.state == CollectingThinkingContent {
		return []string{thinkingCloseTag}
	}
	return nil
}

func (p *Qwen3VLParser) PreservedTokens() []string {
	return []string{
		thinkingCloseTag,
		toolOpenTag,
		toolCloseTag,
	}
}

func (p *Qwen3VLParser) setInitialState(lastMessage *api.Message) {
	prefill := lastMessage != nil && lastMessage.Role == "assistant"
	if !p.HasThinkingSupport() {
		p.state = CollectingContent
		return
	}

	if prefill && lastMessage.Content != "" {
		p.state = CollectingContent
		return
	}

	p.state = CollectingThinkingContent
}

func (p *Qwen3VLParser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.buffer.Reset()
	p.utf8Tail = ""
	p.toolScan = qwenJSONToolScan{}
	p.tools = tools
	p.callIndex = 0
	p.setInitialState(lastMessage)
	return tools
}

type qwenEventThinkingContent struct {
	content string
}

func (qwenEventThinkingContent) isQwenEvent() {}

func (p *Qwen3VLParser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	s = p.utf8Tail.complete(s, done)
	if p.state == CollectingContent || p.state == CollectingThinkingContent {
		if text, ok := splitQwenMessageDelta(&p.buffer, s, done, p.state == CollectingThinkingContent); ok {
			if p.state == CollectingContent {
				return text, "", nil, nil
			}
			return "", text, nil, nil
		}
	}
	if appendToolDelta(&p.buffer, s, !done && p.state == CollectingToolContent, toolCloseTag) {
		return "", "", nil, nil
	}
	events := p.parseEvents()
	if done && p.state == CollectingToolContent {
		return "", "", nil, errQwenUnclosedJSONTool
	}
	if done && p.buffer.Len() > 0 {
		switch p.state {
		case CollectingContent:
			events = append(events, qwenEventContent{content: p.buffer.String()})
		case CollectingThinkingContent:
			events = append(events, qwenEventThinkingContent{content: p.buffer.String()})
		}
		p.buffer.Reset()
		p.toolScan = qwenJSONToolScan{}
	}

	var contentSb strings.Builder
	var thinkingSb strings.Builder
	for _, event := range events {
		switch event := event.(type) {
		case qwenEventRawToolCall:
			toolCall, err := parseJSONToolCall(event, p.tools)
			if err != nil {
				slog.Warn("qwen tool call parsing failed", "error", err)
				return "", "", nil, err
			}
			calls = append(calls, toolCall)
		case qwenEventThinkingContent:
			thinkingSb.WriteString(event.content)
		case qwenEventContent:
			// TODO(drifkin): if the same turn contains multiple interleaved content
			// events, we naively append them together here.
			contentSb.WriteString(event.content)
		}
	}

	for i := range calls {
		calls[i].Function.Index = p.callIndex
		p.callIndex++
	}

	return contentSb.String(), thinkingSb.String(), calls, nil
}

func (p *Qwen3VLParser) parseEvents() []qwenEvent {
	var all []qwenEvent
	remaining := p.buffer.String()
parse:
	for remaining != "" {
		switch p.state {
		case CollectingContent, CollectingThinkingContent:
			thinking := p.state == CollectingThinkingContent
			text, tag, after := splitQwenSection(remaining, thinking)
			if text != "" {
				if thinking {
					all = append(all, qwenEventThinkingContent{content: text})
				} else {
					all = append(all, qwenEventContent{content: text})
				}
			}
			remaining = after
			switch tag {
			case toolOpenTag:
				// Unlike Qwen3, VL preserves the raw JSON's surrounding spaces.
				p.state = CollectingToolContent
			case thinkingCloseTag:
				p.state = ThinkingDoneEatingWhitespace
			default:
				break parse
			}
		case CollectingToolContent:
			index := p.toolScan.closeIndex(remaining)
			if index < 0 {
				break parse
			}
			if index == 0 {
				slog.Warn("qwen tool call closing tag found but no content before it")
			}
			all = append(all, qwenEventRawToolCall{raw: remaining[:index]})
			remaining = remaining[index+len(toolCloseTag):]
			p.state = ToolCallDoneEatingWhitespace
		case ThinkingDoneEatingWhitespace, ToolCallDoneEatingWhitespace:
			remaining = strings.TrimLeftFunc(remaining, unicode.IsSpace)
			if remaining == "" {
				break parse
			}
			p.state = CollectingContent
		default:
			panic("unreachable")
		}
	}
	keepParserSuffix(&p.buffer, remaining)
	if len(all) > 0 {
		slog.Log(context.TODO(), logutil.LevelTrace, "qwen events parsed", "events", all, "state", p.state, "buffer", p.buffer.String())
	}
	return all
}

func parseJSONToolCall(raw qwenEventRawToolCall, tools []api.Tool) (api.ToolCall, error) {
	var toolCallFunction api.ToolCallFunction
	if err := json.Unmarshal([]byte(raw.raw), &toolCallFunction); err != nil {
		return api.ToolCall{}, err
	}
	if strings.TrimSpace(toolCallFunction.Name) == "" {
		return api.ToolCall{}, errors.New("empty function name")
	}

	toolCall := api.ToolCall{}
	toolCall.Function = toolCallFunction

	return toolCall, nil
}
