package parsers

import (
	"encoding/json"
	"errors"
	"log/slog"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
)

type DeepSeek3ParserState int

const (
	DeepSeekCollectingThinking DeepSeek3ParserState = iota
	DeepSeekCollectingContent
	DeepSeekCollectingToolCalls
	DeepSeekCollectingToolOutput
)

// Both DeepSeek and Cogito delimit nested tool blocks with this suffix.
const nestedToolEndSuffix = "▁end｜>"

const (
	deepseekThinkingCloseTag   = "</think>"
	deepseekToolCallsBeginTag  = "<｜tool▁calls▁begin｜>"
	deepseekToolCallsEndTag    = "<｜tool▁calls" + nestedToolEndSuffix
	deepseekToolCallBeginTag   = "<｜tool▁call▁begin｜>"
	deepseekToolCallEndTag     = "<｜tool▁call" + nestedToolEndSuffix
	deepseekToolSepTag         = "<｜tool▁sep｜>"
	deepseekToolOutputBeginTag = "<｜tool▁output▁begin｜>"
	deepseekToolOutputEndTag   = "<｜tool▁output" + nestedToolEndSuffix
)

type DeepSeek3Parser struct {
	utf8Tail           streamUTF8Tail
	state              DeepSeek3ParserState
	buffer             strings.Builder
	callScan           qwenJSONToolScan
	callIndex          int
	hasThinkingSupport bool
}

func (p *DeepSeek3Parser) HasToolSupport() bool {
	return true
}

func (p *DeepSeek3Parser) HasThinkingSupport() bool {
	return p.hasThinkingSupport
}

func (p *DeepSeek3Parser) ThinkingClose() []string {
	if p.state == DeepSeekCollectingThinking {
		return []string{deepseekThinkingCloseTag}
	}
	return nil
}

func (p *DeepSeek3Parser) PreservedTokens() []string {
	return []string{
		deepseekThinkingCloseTag,
		deepseekToolCallsBeginTag,
		deepseekToolCallsEndTag,
		deepseekToolCallBeginTag,
		deepseekToolCallEndTag,
		deepseekToolSepTag,
		deepseekToolOutputBeginTag,
		deepseekToolOutputEndTag,
	}
}

func (p *DeepSeek3Parser) setInitialState(lastMessage *api.Message, tools []api.Tool, thinkValue *api.ThinkValue) {
	prefill := lastMessage != nil && lastMessage.Role == "assistant"

	// Check both model capability AND request preference
	thinkingEnabled := p.HasThinkingSupport() && (thinkValue != nil && thinkValue.Bool())

	if !thinkingEnabled {
		p.state = DeepSeekCollectingContent
		return
	}

	if prefill && lastMessage.Content != "" {
		p.state = DeepSeekCollectingContent
		return
	}

	p.state = DeepSeekCollectingThinking
}

func (p *DeepSeek3Parser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.utf8Tail = ""
	p.callScan = qwenJSONToolScan{}
	p.buffer.Reset()
	p.callIndex = 0
	p.setInitialState(lastMessage, tools, thinkValue)
	return tools
}

type deepseekEvent interface {
	isDeepSeekEvent()
}

type deepseekEventThinkingContent struct {
	content string
}

type deepseekEventContent struct {
	content string
}

type deepseekEventToolCall struct {
	toolCall api.ToolCall
}

func (deepseekEventThinkingContent) isDeepSeekEvent() {}
func (deepseekEventContent) isDeepSeekEvent()         {}
func (deepseekEventToolCall) isDeepSeekEvent()        {}

func (p *DeepSeek3Parser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	s = p.utf8Tail.complete(s, done)
	waiting := !done && (p.state == DeepSeekCollectingToolCalls || p.state == DeepSeekCollectingToolOutput)
	if appendToolDelta(&p.buffer, s, waiting, nestedToolEndSuffix) {
		return "", "", nil, nil
	}
	events := p.parseEvents(done)

	var toolCalls []api.ToolCall
	var contentSb strings.Builder
	var thinkingSb strings.Builder
	for _, event := range events {
		switch event := event.(type) {
		case deepseekEventToolCall:
			toolCalls = append(toolCalls, event.toolCall)
		case deepseekEventThinkingContent:
			thinkingSb.WriteString(event.content)
		case deepseekEventContent:
			contentSb.WriteString(event.content)
		}
	}

	for i := range toolCalls {
		toolCalls[i].Function.Index = p.callIndex
		p.callIndex++
	}

	return contentSb.String(), thinkingSb.String(), toolCalls, nil
}

func (p *DeepSeek3Parser) parseEvents(done bool) []deepseekEvent {
	var all []deepseekEvent

	keepLooping := true
	for keepLooping {
		var events []deepseekEvent
		events, keepLooping = p.eat(done)
		if len(events) > 0 {
			all = append(all, events...)
		}
	}

	return all
}

// DeepSeek and Cogito must enter the first block in the stream. A later
// calls marker may itself be part of the output of an earlier tool.
func takeNestedToolContent(buf *strings.Builder, calls, output string, done bool) (content, tag string) {
	s := buf.String()
	i, tag := strings.Index(s, calls), calls
	if j := strings.Index(s, output); j >= 0 && (i < 0 || j < i) {
		i, tag = j, output
	}
	if i < 0 {
		i, tag = len(s), ""
		// Only a suffix that could still become an opening tag needs to wait.
		if !done {
			i -= longestOverlap(s, calls, output)
			if i == 0 {
				return "", ""
			}
		}
	}
	buf.Reset()
	buf.WriteString(s[i+len(tag):])
	return s[:i], tag
}

// DeepSeek and Cogito use the same nested delimiters. Both end markers
// can occur inside a JSON string, so the first unquoted one decides
// whether we have an item or the end of the entire batch.
func takeNestedCall(buf *strings.Builder, scan *qwenJSONToolScan) (item string, found, closed bool) {
	s := buf.String()
	for {
		idx := scan.closeTagIndex(s, nestedToolEndSuffix)
		if idx < 0 {
			return "", false, false
		}
		end := idx + len(nestedToolEndSuffix)
		if strings.HasSuffix(s[:end], deepseekToolCallsEndTag) {
			closed = true
		} else if block, ok := strings.CutSuffix(s[:end], deepseekToolCallEndTag); ok {
			_, item, found = strings.Cut(block, deepseekToolCallBeginTag)
		}
		if found || closed {
			buf.Reset()
			buf.WriteString(strings.TrimLeftFunc(s[end:], unicode.IsSpace))
			return item, found, closed
		}
		// A different token with the same suffix is not a boundary.
		scan.offset = end
	}
}

func (p *DeepSeek3Parser) eat(done bool) ([]deepseekEvent, bool) {
	var events []deepseekEvent
	bufStr := p.buffer.String()
	if bufStr == "" {
		return events, false
	}

	switch p.state {
	case DeepSeekCollectingThinking:
		if strings.Contains(bufStr, deepseekThinkingCloseTag) { // thinking[</think>] -> content
			split := strings.SplitN(bufStr, deepseekThinkingCloseTag, 2)
			thinking := split[0]
			thinking = strings.TrimRightFunc(thinking, unicode.IsSpace)

			remaining := split[1]
			remaining = strings.TrimLeftFunc(remaining, unicode.IsSpace)

			p.buffer.Reset()
			p.buffer.WriteString(remaining)
			p.state = DeepSeekCollectingContent

			if len(thinking) > 0 {
				events = append(events, deepseekEventThinkingContent{content: thinking})
			}
			return events, true
		} else if overlapLen := overlap(bufStr, deepseekThinkingCloseTag); overlapLen > 0 { // partial </think>
			beforePartialTag := bufStr[:len(bufStr)-overlapLen]
			trailingLen := trailingWhitespaceLen(beforePartialTag)
			ambiguousStart := len(beforePartialTag) - trailingLen

			unambiguous := bufStr[:ambiguousStart]
			ambiguous := bufStr[ambiguousStart:]
			p.buffer.Reset()
			p.buffer.WriteString(ambiguous)
			if len(unambiguous) > 0 {
				events = append(events, deepseekEventThinkingContent{content: unambiguous})
			}
			return events, false
		} else { // otherwise its thinking content
			whitespaceLen := trailingWhitespaceLen(bufStr)
			ambiguousStart := len(bufStr) - whitespaceLen

			unambiguous := bufStr[:ambiguousStart]
			ambiguous := bufStr[ambiguousStart:]
			p.buffer.Reset()
			p.buffer.WriteString(ambiguous)
			if len(unambiguous) > 0 {
				events = append(events, deepseekEventThinkingContent{content: unambiguous})
			}
			return events, false
		}

	case DeepSeekCollectingContent:
		content, tag := takeNestedToolContent(&p.buffer, deepseekToolCallsBeginTag, deepseekToolOutputBeginTag, done)
		switch tag {
		case deepseekToolCallsBeginTag:
			content = strings.TrimRightFunc(content, unicode.IsSpace)
			p.state = DeepSeekCollectingToolCalls
		case deepseekToolOutputBeginTag:
			p.state = DeepSeekCollectingToolOutput
		}
		if content != "" {
			events = append(events, deepseekEventContent{content: content})
		}
		return events, tag != ""

	case DeepSeekCollectingToolCalls:
		item, found, closed := takeNestedCall(&p.buffer, &p.callScan)
		if found {
			toolCall, err := p.parseToolCallContent(item)
			if err != nil {
				slog.Warn("deepseek tool call parsing failed", "error", err)
				return events, true
			}
			events = append(events, deepseekEventToolCall{toolCall: toolCall})
			return events, true
		}

		if closed {
			p.state = DeepSeekCollectingContent
			return events, true
		}

		return events, false

	case DeepSeekCollectingToolOutput:
		if idx := strings.Index(bufStr, deepseekToolOutputEndTag); idx != -1 {
			toolOutputContent := bufStr[:idx]
			remaining := bufStr[idx+len(deepseekToolOutputEndTag):]
			// Don't trim whitespace - preserve spaces after tool output tags

			p.buffer.Reset()
			p.buffer.WriteString(remaining)
			p.state = DeepSeekCollectingContent

			if len(toolOutputContent) > 0 {
				events = append(events, deepseekEventContent{content: toolOutputContent})
			}
			return events, true
		}

		return events, false
	}

	return events, false
}

func (p *DeepSeek3Parser) parseToolCallContent(content string) (api.ToolCall, error) {
	// Expected format: tool_name<｜tool▁sep｜>{args}
	parts := strings.SplitN(content, deepseekToolSepTag, 2)
	if len(parts) < 2 {
		return api.ToolCall{}, errors.New("invalid format")
	}

	toolName := strings.TrimSpace(parts[0])
	argsJSON := strings.TrimSpace(parts[1])

	var args api.ToolCallFunctionArguments
	if err := json.Unmarshal([]byte(argsJSON), &args); err != nil {
		return api.ToolCall{}, err
	}

	return api.ToolCall{
		Function: api.ToolCallFunction{
			Name:      toolName,
			Arguments: args,
		},
	}, nil
}
