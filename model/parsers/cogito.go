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

func (p *CogitoParser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	s = p.utf8Tail.complete(s, done)
	if s == "" && !done {
		return "", "", nil, nil
	}
	switch p.state {
	case CogitoCollectingThinking:
		if text, ok := splitQwenTextDelta(&p.buffer, s, false); ok {
			return "", text, nil, nil
		}
	case CogitoCollectingContent:
		if p.buffer.Len() == 0 && strings.IndexByte(s, '<') < 0 {
			return s, "", nil, nil
		}
	}
	waiting := !done && (p.state == CogitoCollectingToolCalls || p.state == CogitoCollectingToolOutput)
	if appendToolDelta(&p.buffer, s, waiting, nestedToolEndSuffix) {
		return "", "", nil, nil
	}

	var text strings.Builder
	remaining := p.buffer.String()
parse:
	for remaining != "" {
		switch p.state {
		case CogitoCollectingThinking:
			var closed bool
			thinking, closed = takeNestedThinking(&remaining, cogitoThinkingCloseTag)
			if !closed {
				break parse
			}
			p.state = CogitoCollectingContent

		case CogitoCollectingContent:
			part, tag := takeNestedToolContent(&remaining, cogitoToolCallsBeginTag, cogitoToolOutputsBeginTag, done)
			switch tag {
			case cogitoToolCallsBeginTag:
				p.state = CogitoCollectingToolCalls
			case cogitoToolOutputsBeginTag:
				p.state = CogitoCollectingToolOutput
			}
			if tag != "" {
				part = strings.TrimRightFunc(part, unicode.IsSpace)
			}
			text.WriteString(part)
			if tag == "" {
				break parse
			}

		case CogitoCollectingToolCalls:
			item, found, closed := takeNestedCall(&remaining, &p.callScan)
			if closed {
				p.state = CogitoCollectingContent
				continue
			}
			if !found {
				break parse
			}
			call, err := p.parseToolCallContent(item)
			if err != nil {
				slog.Warn("cogito tool call parsing failed", "error", err)
				continue
			}
			call.Function.Index = p.callIndex
			p.callIndex++
			calls = append(calls, call)

		case CogitoCollectingToolOutput:
			// Cogito hides outputs. Discard complete items incrementally
			// without crossing the end of the current output block.
			if _, after, ok := strings.Cut(remaining, cogitoToolOutputsEndTag); ok {
				remaining = strings.TrimLeftFunc(after, unicode.IsSpace)
				p.state = CogitoCollectingContent
				continue
			}
			_, body, ok := strings.Cut(remaining, cogitoToolOutputBeginTag)
			if !ok {
				break parse
			}
			_, after, ok := strings.Cut(body, cogitoToolOutputEndTag)
			if !ok {
				break parse
			}
			remaining = strings.TrimLeftFunc(after, unicode.IsSpace)

		default:
			panic("unreachable")
		}
	}
	keepParserSuffix(&p.buffer, remaining)
	return text.String(), thinking, calls, nil
}

func (p *CogitoParser) parseToolCallContent(content string) (api.ToolCall, error) {
	// Expected format: function<｜tool▁sep｜>tool_name\n```json\n{args}\n```
	_, nameAndArgs, ok := strings.Cut(content, cogitoToolSepTag)
	if !ok {
		return api.ToolCall{}, errors.New("invalid format")
	}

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
			Name:      strings.Clone(toolName),
			Arguments: args,
		},
	}, nil
}
