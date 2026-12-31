package parsers

import (
	"encoding/json"
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
)

type ministralParserState int

const (
	ministralCollectingContent = iota
	ministralCollectingThinkingContent
	ministralCollectingToolName
	ministralCollectingToolArgs
)

// ministralEvent represents an event emitted during parsing
type ministralEvent interface {
	isMinistralEvent()
}

type ministralEventContent struct {
	content string
}

type ministralEventThinking struct {
	thinking string
}

type ministralEventToolCall struct {
	name string
	args string // raw JSON string
}

func (ministralEventContent) isMinistralEvent()  {}
func (ministralEventThinking) isMinistralEvent() {}
func (ministralEventToolCall) isMinistralEvent() {}

type MinistralParser struct {
	utf8Tail           streamUTF8Tail
	state              ministralParserState
	buffer             strings.Builder
	tools              []api.Tool
	callIndex          int
	argsEnd            ministralJSONEnd
	hasThinkingSupport bool
	pendingToolName    string // stores tool name while collecting args
}

func (p *MinistralParser) HasToolSupport() bool {
	return true
}

func (p *MinistralParser) HasThinkingSupport() bool {
	return p.hasThinkingSupport
}

func (p *MinistralParser) ThinkingClose() []string {
	if p.state == ministralCollectingThinkingContent {
		return []string{ministralThinkEndTag}
	}
	return nil
}

func (p *MinistralParser) PreservedTokens() []string {
	return []string{
		ministralToolCallsTag,
		ministralThinkTag,
		ministralThinkEndTag,
		ministralArgsTag,
	}
}

func (p *MinistralParser) setInitialState(lastMessage *api.Message) {
	prefill := lastMessage != nil && lastMessage.Role == "assistant"
	if !p.HasThinkingSupport() {
		p.state = ministralCollectingContent
		return
	}

	if prefill && lastMessage.Content != "" {
		p.state = ministralCollectingContent
		return
	}

	p.state = ministralCollectingThinkingContent
}

func (p *MinistralParser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.utf8Tail = ""
	p.buffer.Reset()
	p.pendingToolName = ""
	p.argsEnd = ministralJSONEnd{}
	p.tools = tools
	p.callIndex = 0
	p.setInitialState(lastMessage)
	return tools
}

func toolByName(tools []api.Tool, n string) (*api.Tool, error) {
	for i := range tools {
		if tools[i].Function.Name == n {
			return &tools[i], nil
		}
	}
	return nil, fmt.Errorf("tool '%s' not found", n)
}

const (
	ministralToolCallsTag = "[TOOL_CALLS]"
	ministralThinkTag     = "[THINK]"
	ministralThinkEndTag  = "[/THINK]"
	ministralArgsTag      = "[ARGS]"
)

// Stop at the first marker. Looking for both tags across the entire batch
// would scan all later arguments for [THINK] at every tool boundary.
func splitMinistralContent(s string) (text, rest, tag string) {
	for start := 0; start < len(s); {
		i := strings.IndexByte(s[start:], '[')
		if i < 0 {
			break
		}
		i += start
		tail := s[i:]
		switch {
		case strings.HasPrefix(tail, ministralToolCallsTag):
			tag = ministralToolCallsTag
		case strings.HasPrefix(tail, ministralThinkTag):
			tag = ministralThinkTag
		case strings.HasPrefix(ministralToolCallsTag, tail), strings.HasPrefix(ministralThinkTag, tail):
			// Keep both the partial marker and any spaces before it.
			end := i - trailingWhitespaceLen(s[:i])
			return s[:end], s[end:], ""
		default:
			start = i + 1
			continue
		}
		return strings.TrimRightFunc(s[:i], unicode.IsSpace), tail[len(tag):], tag
	}
	end := len(s) - trailingWhitespaceLen(s)
	return s[:end], s[end:], ""
}

// Advance through one immutable buffer. Only copy the pending suffix once,
// even when a delta contains several complete calls.
func (p *MinistralParser) parseEvents() []ministralEvent {
	var events []ministralEvent
	remaining := p.buffer.String()
parse:
	for remaining != "" {
		switch p.state {
		case ministralCollectingContent:
			text, rest, tag := splitMinistralContent(remaining)
			if text != "" {
				events = append(events, ministralEventContent{content: text})
			}
			remaining = rest
			switch tag {
			case ministralToolCallsTag:
				p.state = ministralCollectingToolName
			case ministralThinkTag:
				p.state = ministralCollectingThinkingContent
			default:
				break parse
			}
		case ministralCollectingThinkingContent:
			thought, rest, closed := strings.Cut(remaining, ministralThinkEndTag)
			if !closed {
				end := len(remaining) - overlap(remaining, ministralThinkEndTag)
				thought, rest = remaining[:end], remaining[end:]
			}
			if thought != "" {
				events = append(events, ministralEventThinking{thinking: thought})
			}
			if !closed {
				remaining = rest
				break parse
			}
			remaining = strings.TrimLeftFunc(rest, unicode.IsSpace)
			p.state = ministralCollectingContent
		case ministralCollectingToolName:
			name, rest, found := strings.Cut(remaining, ministralArgsTag)
			if !found {
				break parse
			}
			p.pendingToolName = name
			remaining = rest
			p.state = ministralCollectingToolArgs
		case ministralCollectingToolArgs:
			end := p.argsEnd.find(remaining)
			if end < 0 {
				break parse
			}
			events = append(events, ministralEventToolCall{name: p.pendingToolName, args: remaining[:end+1]})
			p.pendingToolName = ""
			remaining = remaining[end+1:]
			p.state = ministralCollectingContent
		default:
			panic("unexpected ministral event")
		}
	}
	if p.state == ministralCollectingToolArgs && len(remaining) != p.buffer.Len() {
		// A short name must not retain a batch of previous calls.
		p.pendingToolName = strings.Clone(p.pendingToolName)
	}
	keepParserSuffix(&p.buffer, remaining)
	return events
}

func (p *MinistralParser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	s = p.utf8Tail.complete(s, done)
	// Content holds only whitespace or a partial marker. If the previous
	// delta ended in whitespace, only a new '[' can start a marker.
	switch p.state {
	case ministralCollectingContent:
		last, _ := utf8.DecodeLastRuneInString(p.buffer.String())
		if (p.buffer.Len() == 0 || unicode.IsSpace(last)) && strings.IndexByte(s, '[') < 0 {
			end := len(s)
			if !done {
				end -= trailingWhitespaceLen(s)
			}
			if end == 0 && !done {
				p.buffer.WriteString(s)
				return "", "", nil, nil
			}
			content = s[:end]
			if p.buffer.Len() != 0 {
				p.buffer.WriteString(content)
				content = p.buffer.String()
				p.buffer.Reset()
			}
			p.buffer.WriteString(s[end:])
			return content, "", nil, nil
		}
	case ministralCollectingThinkingContent:
		if p.buffer.Len() == 0 && strings.IndexByte(s, '[') < 0 {
			return "", s, nil, nil
		}
	}
	if appendToolDelta(&p.buffer, s, !done && p.state == ministralCollectingToolName, ministralArgsTag) {
		return "", "", nil, nil
	}

	events := p.parseEvents()
	if done && p.ToolCallOpen() {
		return "", "", nil, fmt.Errorf("incomplete Ministral tool call")
	}

	var contentBuilder, thinkingBuilder strings.Builder
	var toolCalls []api.ToolCall

	for _, event := range events {
		switch e := event.(type) {
		case ministralEventContent:
			contentBuilder.WriteString(e.content)
		case ministralEventThinking:
			thinkingBuilder.WriteString(e.thinking)
		case ministralEventToolCall:
			// Validate tool exists
			tool, toolErr := toolByName(p.tools, e.name)
			if toolErr != nil {
				return contentBuilder.String(), thinkingBuilder.String(), nil, toolErr
			}
			// Parse JSON arguments
			var args api.ToolCallFunctionArguments
			if jsonErr := json.Unmarshal([]byte(e.args), &args); jsonErr != nil {
				return contentBuilder.String(), thinkingBuilder.String(), nil, jsonErr
			}
			toolCalls = append(toolCalls, api.ToolCall{
				Function: api.ToolCallFunction{
					Name:      tool.Function.Name,
					Arguments: args,
				},
			})
		}
	}

	for i := range toolCalls {
		toolCalls[i].Function.Index = p.callIndex
		p.callIndex++
	}
	if done && p.buffer.Len() != 0 {
		switch p.state {
		case ministralCollectingContent:
			contentBuilder.WriteString(p.buffer.String())
			p.buffer.Reset()
		case ministralCollectingThinkingContent:
			thinkingBuilder.WriteString(p.buffer.String())
			p.buffer.Reset()
		}
	}

	return contentBuilder.String(), thinkingBuilder.String(), toolCalls, nil
}

// Keep a byte cursor across streamed deltas. Re-reading the entire JSON
// object for each token makes long code or file arguments quadratic.
type ministralJSONEnd struct {
	offset, depth   int
	quoted, escaped bool
}

func (j *ministralJSONEnd) find(s string) int {
	for j.offset < len(s) {
		i := j.offset
		c := s[i]
		j.offset++
		if j.quoted {
			switch {
			case j.escaped:
				j.escaped = false
			case c == '\\':
				j.escaped = true
			case c == '"':
				j.quoted = false
			}
			continue
		}
		switch c {
		case '"':
			j.quoted = true
		case '{', '[':
			j.depth++
		case '}', ']':
			j.depth--
			if j.depth == 0 {
				*j = ministralJSONEnd{}
				return i
			}
		}
	}
	return -1
}
