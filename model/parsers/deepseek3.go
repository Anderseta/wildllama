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

func (p *DeepSeek3Parser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	s = p.utf8Tail.complete(s, done)
	if s == "" && !done {
		return "", "", nil, nil
	}
	switch p.state {
	case DeepSeekCollectingThinking:
		if text, ok := splitQwenTextDelta(&p.buffer, s, false); ok {
			return "", text, nil, nil
		}
	case DeepSeekCollectingContent:
		if p.buffer.Len() == 0 && strings.IndexByte(s, '<') < 0 {
			return s, "", nil, nil
		}
	}
	waiting := !done && (p.state == DeepSeekCollectingToolCalls || p.state == DeepSeekCollectingToolOutput)
	if appendToolDelta(&p.buffer, s, waiting, nestedToolEndSuffix) {
		return "", "", nil, nil
	}

	var text strings.Builder
	remaining := p.buffer.String()
parse:
	for remaining != "" {
		switch p.state {
		case DeepSeekCollectingThinking:
			var closed bool
			thinking, closed = takeNestedThinking(&remaining, deepseekThinkingCloseTag)
			if !closed {
				break parse
			}
			p.state = DeepSeekCollectingContent

		case DeepSeekCollectingContent:
			part, tag := takeNestedToolContent(&remaining, deepseekToolCallsBeginTag, deepseekToolOutputBeginTag, done)
			switch tag {
			case deepseekToolCallsBeginTag:
				part = strings.TrimRightFunc(part, unicode.IsSpace)
				p.state = DeepSeekCollectingToolCalls
			case deepseekToolOutputBeginTag:
				p.state = DeepSeekCollectingToolOutput
			}
			text.WriteString(part)
			if tag == "" {
				break parse
			}

		case DeepSeekCollectingToolCalls:
			item, found, closed := takeNestedCall(&remaining, &p.callScan)
			if closed {
				p.state = DeepSeekCollectingContent
				continue
			}
			if !found {
				break parse
			}
			call, err := p.parseToolCallContent(item)
			if err != nil {
				slog.Warn("deepseek tool call parsing failed", "error", err)
				continue
			}
			call.Function.Index = p.callIndex
			p.callIndex++
			calls = append(calls, call)

		case DeepSeekCollectingToolOutput:
			value, after, ok := strings.Cut(remaining, deepseekToolOutputEndTag)
			if !ok {
				break parse
			}
			// DeepSeek exposes output and preserves the following spaces.
			text.WriteString(value)
			remaining = after
			p.state = DeepSeekCollectingContent

		default:
			panic("unreachable")
		}
	}
	keepParserSuffix(&p.buffer, remaining)
	return text.String(), thinking, calls, nil
}

// Both formats hold whitespace before </think> and allow the marker to
// span deltas. Unlike the text channel, an unfinished thought keeps its
// ambiguous tail even on the last Add.
func takeNestedThinking(remaining *string, tag string) (string, bool) {
	s := *remaining
	if before, after, ok := strings.Cut(s, tag); ok {
		*remaining = strings.TrimLeftFunc(after, unicode.IsSpace)
		// A short thought must not keep a whole batch of tool arguments alive.
		return strings.Clone(strings.TrimRightFunc(before, unicode.IsSpace)), true
	}
	end := len(s) - overlap(s, tag)
	end -= trailingWhitespaceLen(s[:end])
	*remaining = s[end:]
	return s[:end], false
}

// DeepSeek and Cogito must enter the first block in the stream. A later
// calls marker may itself be part of the output of an earlier tool.
func takeNestedToolContent(remaining *string, calls, output string, done bool) (content, tag string) {
	s := *remaining
	// Stop at the first opener. Searching the rest of a batch for the
	// other kind of block would rescan it on every transition.
	for start := 0; start < len(s); {
		idx := strings.IndexByte(s[start:], '<')
		if idx < 0 {
			break
		}
		idx += start
		switch {
		case strings.HasPrefix(s[idx:], calls):
			tag = calls
		case strings.HasPrefix(s[idx:], output):
			tag = output
		default:
			start = idx + 1
			continue
		}
		*remaining = s[idx+len(tag):]
		return s[:idx], tag
	}
	i := len(s)
	if !done {
		i -= longestOverlap(s, calls, output)
	}
	*remaining = s[i:]
	return s[:i], ""
}

// DeepSeek and Cogito use the same nested delimiters. Both end markers
// can occur inside a JSON string, so the first unquoted one decides
// whether we have an item or the end of the entire batch.
func takeNestedCall(remaining *string, scan *qwenJSONToolScan) (item string, found, closed bool) {
	s := *remaining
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
			*remaining = strings.TrimLeftFunc(s[end:], unicode.IsSpace)
			return item, found, closed
		}
		// A different token with the same suffix is not a boundary.
		scan.offset = end
	}
}

func (p *DeepSeek3Parser) parseToolCallContent(content string) (api.ToolCall, error) {
	// Expected format: tool_name<｜tool▁sep｜>{args}
	name, argsJSON, ok := strings.Cut(content, deepseekToolSepTag)
	if !ok {
		return api.ToolCall{}, errors.New("invalid format")
	}

	var args api.ToolCallFunctionArguments
	if err := json.Unmarshal([]byte(strings.TrimSpace(argsJSON)), &args); err != nil {
		return api.ToolCall{}, err
	}

	return api.ToolCall{
		Function: api.ToolCallFunction{
			Name:      strings.Clone(strings.TrimSpace(name)),
			Arguments: args,
		},
	}, nil
}
