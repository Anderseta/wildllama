package parsers

import (
	"encoding/json"
	"errors"
	"log/slog"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
)

type CogitoParserState int

const (
	CogitoCollectingThinking CogitoParserState = iota
	CogitoCollectingContent
	CogitoCollectingToolCalls
	CogitoCollectingToolOutput
)

const (
	cogitoThinkingCloseTag    = "</think>"
	cogitoToolCallsBeginTag   = "<｜tool▁calls▁begin｜>"
	cogitoToolCallsEndTag     = "<｜tool▁calls" + nestedToolEndSuffix
	cogitoToolCallBeginTag    = "<｜tool▁call▁begin｜>"
	cogitoToolCallEndTag      = "<｜tool▁call" + nestedToolEndSuffix
	cogitoToolSepTag          = "<｜tool▁sep｜>"
	cogitoToolOutputBeginTag  = "<｜tool▁output▁begin｜>"
	cogitoToolOutputEndTag    = "<｜tool▁output" + nestedToolEndSuffix
	cogitoToolOutputsBeginTag = "<｜tool▁outputs▁begin｜>"
	cogitoToolOutputsEndTag   = "<｜tool▁outputs" + nestedToolEndSuffix
)

type CogitoParser struct {
	utf8Tail  streamUTF8Tail
	state     CogitoParserState
	buffer    strings.Builder
	callScan  qwenJSONToolScan
	callIndex int
}

func (p *CogitoParser) HasToolSupport() bool {
	return true
}

func (p *CogitoParser) HasThinkingSupport() bool {
	return true
}

func (p *CogitoParser) ThinkingClose() []string {
	if p.state == CogitoCollectingThinking {
		return []string{cogitoThinkingCloseTag}
	}
	return nil
}

func (p *CogitoParser) PreservedTokens() []string {
	return []string{
		cogitoThinkingCloseTag,
		cogitoToolCallsBeginTag,
		cogitoToolCallsEndTag,
		cogitoToolCallBeginTag,
		cogitoToolCallEndTag,
		cogitoToolSepTag,
		cogitoToolOutputBeginTag,
		cogitoToolOutputEndTag,
		cogitoToolOutputsBeginTag,
		cogitoToolOutputsEndTag,
	}
}

func (p *CogitoParser) setInitialState(lastMessage *api.Message, tools []api.Tool, thinkValue *api.ThinkValue) {
	prefill := lastMessage != nil && lastMessage.Role == "assistant"

	// Check both model capability AND request preference
	thinkingEnabled := thinkValue != nil && thinkValue.Bool()
	// thinkingEnabled should be set to false for tools

	if !thinkingEnabled {
		p.state = CogitoCollectingContent
		return
	}

	if prefill && lastMessage.Content != "" {
		p.state = CogitoCollectingContent
		return
	}

	// Note: for cogito, if there are tools, then we don't want to be thinking
	if len(tools) > 0 {
		p.state = CogitoCollectingContent
		return
	}

	p.state = CogitoCollectingThinking
}

func (p *CogitoParser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.utf8Tail = ""
	p.callScan = qwenJSONToolScan{}
	p.buffer.Reset()
	p.callIndex = 0
	p.setInitialState(lastMessage, tools, thinkValue)
	return tools
}

type cogitoEvent interface {
	isCogitoEvent()
}

type cogitoEventThinkingContent struct {
	content string
}

type cogitoEventContent struct {
	content string
}

type cogitoEventToolCall struct {
	toolCall api.ToolCall
}

func (cogitoEventThinkingContent) isCogitoEvent() {}
func (cogitoEventContent) isCogitoEvent()         {}
func (cogitoEventToolCall) isCogitoEvent()        {}

func (p *CogitoParser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	s = p.utf8Tail.complete(s, done)
	waiting := !done && (p.state == CogitoCollectingToolCalls || p.state == CogitoCollectingToolOutput)
	if appendToolDelta(&p.buffer, s, waiting, nestedToolEndSuffix) {
		return "", "", nil, nil
	}
	events := p.parseEvents(done)

	var toolCalls []api.ToolCall
	var contentSb strings.Builder
	var thinkingSb strings.Builder
	for _, event := range events {
		switch event := event.(type) {
		case cogitoEventToolCall:
			toolCalls = append(toolCalls, event.toolCall)
		case cogitoEventThinkingContent:
			thinkingSb.WriteString(event.content)
		case cogitoEventContent:
			contentSb.WriteString(event.content)
		}
	}

	for i := range toolCalls {
		toolCalls[i].Function.Index = p.callIndex
		p.callIndex++
	}

	return contentSb.String(), thinkingSb.String(), toolCalls, nil
}

func (p *CogitoParser) parseEvents(done bool) []cogitoEvent {
	var all []cogitoEvent

	keepLooping := true
	for keepLooping {
		var events []cogitoEvent
		events, keepLooping = p.eat(done)
		if len(events) > 0 {
			all = append(all, events...)
		}
	}

	return all
}

func (p *CogitoParser) eat(done bool) ([]cogitoEvent, bool) {
	var events []cogitoEvent
	bufStr := p.buffer.String()
	if bufStr == "" {
		return events, false
	}

	switch p.state {
	case CogitoCollectingThinking:
		if strings.Contains(bufStr, cogitoThinkingCloseTag) { // thinking[</think>] -> content
			split := strings.SplitN(bufStr, cogitoThinkingCloseTag, 2)
			thinking := split[0]
			thinking = strings.TrimRightFunc(thinking, unicode.IsSpace)

			remaining := split[1]
			remaining = strings.TrimLeftFunc(remaining, unicode.IsSpace)

			p.buffer.Reset()
			p.buffer.WriteString(remaining)
			p.state = CogitoCollectingContent

			if len(thinking) > 0 {
				events = append(events, cogitoEventThinkingContent{content: thinking})
			}
			return events, true
		} else if overlapLen := overlap(bufStr, cogitoThinkingCloseTag); overlapLen > 0 { // partial </think>
			beforePartialTag := bufStr[:len(bufStr)-overlapLen]
			trailingLen := trailingWhitespaceLen(beforePartialTag)
			ambiguousStart := len(beforePartialTag) - trailingLen

			unambiguous := bufStr[:ambiguousStart]
			ambiguous := bufStr[ambiguousStart:]
			p.buffer.Reset()
			p.buffer.WriteString(ambiguous)
			if len(unambiguous) > 0 {
				events = append(events, cogitoEventThinkingContent{content: unambiguous})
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
				events = append(events, cogitoEventThinkingContent{content: unambiguous})
			}
			return events, false
		}

	case CogitoCollectingContent:
		content, tag := takeNestedToolContent(&p.buffer, cogitoToolCallsBeginTag, cogitoToolOutputsBeginTag, done)
		switch tag {
		case cogitoToolCallsBeginTag:
			p.state = CogitoCollectingToolCalls
		case cogitoToolOutputsBeginTag:
			p.state = CogitoCollectingToolOutput
		}
		if tag != "" {
			content = strings.TrimRightFunc(content, unicode.IsSpace)
		}
		if content != "" {
			events = append(events, cogitoEventContent{content: content})
		}
		return events, tag != ""

	case CogitoCollectingToolCalls:
		item, found, closed := takeNestedCall(&p.buffer, &p.callScan)
		if found {
			toolCall, err := p.parseToolCallContent(item)
			if err != nil {
				slog.Warn("cogito tool call parsing failed", "error", err)
				return events, true
			}
			events = append(events, cogitoEventToolCall{toolCall: toolCall})
			return events, true
		}

		if closed {
			p.state = CogitoCollectingContent
			return events, true
		}

		return events, false

	case CogitoCollectingToolOutput:
		// Output items are hidden. Discard complete ones incrementally
		// without crossing the end of this output block.
		block, after, complete := strings.Cut(bufStr, cogitoToolOutputsEndTag)
		if complete {
			p.buffer.Reset()
			p.buffer.WriteString(strings.TrimLeftFunc(after, unicode.IsSpace))
			p.state = CogitoCollectingContent
			return events, true
		}
		if _, body, ok := strings.Cut(block, cogitoToolOutputBeginTag); ok {
			if _, rest, ok := strings.Cut(body, cogitoToolOutputEndTag); ok {
				p.buffer.Reset()
				p.buffer.WriteString(strings.TrimLeftFunc(rest, unicode.IsSpace))
				return events, true
			}
		}

		return events, false
	}

	return events, false
}

func (p *CogitoParser) parseToolCallContent(content string) (api.ToolCall, error) {
	// Expected format: function<｜tool▁sep｜>tool_name\n```json\n{args}\n```
	parts := strings.SplitN(content, cogitoToolSepTag, 2)
	if len(parts) < 2 {
		return api.ToolCall{}, errors.New("invalid format")
	}
	nameAndArgs := parts[1]

	jsonStart := strings.Index(nameAndArgs, "\n```json\n")
	if jsonStart == -1 {
		return api.ToolCall{}, errors.New("invalid format")
	}
	toolName := strings.TrimSpace(nameAndArgs[:jsonStart])
	jsonContent := nameAndArgs[jsonStart+len("\n```json\n"):]

	jsonEnd := strings.Index(jsonContent, "\n```")
	if jsonEnd == -1 {
		return api.ToolCall{}, errors.New("invalid format")
	}
	argsJSON := jsonContent[:jsonEnd]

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
