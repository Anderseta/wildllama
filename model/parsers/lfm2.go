package parsers

import (
	"errors"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
)

type LFM2ParserState int

const (
	// LFM2LookingForThinking is the initial state when thinking is enabled.
	// LFM2 models emit an explicit <think> tag only when they reason; a direct
	// answer has no tag at all. This state waits to see which one the output
	// begins with before committing to thinking or content.
	LFM2LookingForThinking LFM2ParserState = iota
	LFM2CollectingThinking
	LFM2CollectingContent
	LFM2CollectingToolCalls
)

const (
	lfm2ThinkingOpenTag  = "<think>"
	lfm2ThinkingCloseTag = "</think>"
	lfm2ToolCallStartTag = "<|tool_call_start|>"
	lfm2ToolCallEndTag   = "<|tool_call_end|>"
)

type LFM2Parser struct {
	utf8Tail                 streamUTF8Tail
	state                    LFM2ParserState
	buffer                   strings.Builder
	callIndex                int
	hasThinkingSupport       bool
	needsThinkingLeadingTrim bool // trim leading whitespace after <think> tag
	needsContentLeadingTrim  bool // trim leading whitespace after </think> tag
	toolNames                map[string]struct{}
	bare                     strings.Builder
	prose                    bool
	end                      pythonGroupEnd
}

func (p *LFM2Parser) HasToolSupport() bool {
	return true
}

func (p *LFM2Parser) HasThinkingSupport() bool {
	return p.hasThinkingSupport
}

func (p *LFM2Parser) ThinkingClose() []string {
	if p.state == LFM2LookingForThinking || p.state == LFM2CollectingThinking {
		return []string{lfm2ThinkingCloseTag}
	}
	return nil
}

func (p *LFM2Parser) PreservedTokens() []string {
	return []string{
		lfm2ThinkingOpenTag,
		lfm2ThinkingCloseTag,
		lfm2ToolCallStartTag,
		lfm2ToolCallEndTag,
	}
}

func (p *LFM2Parser) setInitialState(lastMessage *api.Message, thinkValue *api.ThinkValue) {
	prefill := lastMessage != nil && lastMessage.Role == "assistant"

	// Check both model capability AND request preference
	thinkingEnabled := p.HasThinkingSupport() && (thinkValue != nil && thinkValue.Bool())

	if !thinkingEnabled {
		p.state = LFM2CollectingContent
		return
	}

	if prefill && lastMessage.Content != "" {
		p.state = LFM2CollectingContent
		return
	}

	// Thinking is enabled, but the model decides per-turn whether to reason. Wait
	// for a leading <think> tag before treating output as thinking; otherwise it's
	// a direct answer.
	p.state = LFM2LookingForThinking
}

func (p *LFM2Parser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.utf8Tail = ""
	p.buffer.Reset()
	p.needsThinkingLeadingTrim = false
	p.needsContentLeadingTrim = false
	p.toolNames = make(map[string]struct{}, len(tools))
	p.callIndex = 0
	p.bare.Reset()
	p.end = pythonGroupEnd{}
	p.prose = lastMessage != nil && lastMessage.Role == "assistant" && lastMessage.Content != ""
	for _, tool := range tools {
		if tool.Function.Name != "" {
			p.toolNames[tool.Function.Name] = struct{}{}
		}
	}
	p.setInitialState(lastMessage, thinkValue)
	return tools
}

type lfm2Event interface {
	isLFM2Event()
}

type lfm2EventThinkingContent struct {
	content string
}

type lfm2EventContent struct {
	content string
}

type lfm2EventToolCall struct {
	toolCall api.ToolCall
}

func (lfm2EventThinkingContent) isLFM2Event() {}
func (lfm2EventContent) isLFM2Event()         {}
func (lfm2EventToolCall) isLFM2Event()        {}

func (p *LFM2Parser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	s = p.utf8Tail.complete(s, done)
	p.buffer.WriteString(s)

	// On the final chunk a partial "<think>" prefix can never complete, so commit
	// the buffered output as a direct answer rather than withholding it.
	if done && p.state == LFM2LookingForThinking {
		trimmed := strings.TrimLeftFunc(p.buffer.String(), unicode.IsSpace)
		if !strings.HasPrefix(trimmed, lfm2ThinkingOpenTag) {
			p.buffer.Reset()
			p.buffer.WriteString(trimmed)
			p.state = LFM2CollectingContent
		}
	}

	events, err := p.parseEvents()
	if err != nil {
		return "", "", nil, err
	}
	if done && p.ToolCallOpen() {
		return "", "", nil, errors.New("incomplete LFM2 tool call")
	}
	if done && p.buffer.Len() > 0 {
		switch p.state {
		case LFM2CollectingContent:
			events = append(events, lfm2EventContent{content: p.buffer.String()})
			p.buffer.Reset()
		case LFM2CollectingThinking:
			events = append(events, lfm2EventThinkingContent{content: p.buffer.String()})
			p.buffer.Reset()
		}
	}

	var toolCalls []api.ToolCall
	var contentSb strings.Builder
	var thinkingSb strings.Builder
	for _, event := range events {
		switch event := event.(type) {
		case lfm2EventToolCall:
			toolCalls = append(toolCalls, event.toolCall)
		case lfm2EventThinkingContent:
			thinkingSb.WriteString(event.content)
		case lfm2EventContent:
			contentSb.WriteString(event.content)
		}
	}

	content = contentSb.String()
	if !p.prose && len(p.toolNames) > 0 {
		if len(toolCalls) > 0 || p.ToolCallOpen() {
			// Visible text preceding an explicit wrapper is never a bare call.
			content = p.bare.String() + content
			p.bare.Reset()
			p.prose = true
		} else if p.state == LFM2CollectingContent && (content != "" || done) {
			content, toolCalls = p.resolveBare(content, done)
		}
	}

	for i := range toolCalls {
		toolCalls[i].Function.Index = p.callIndex
		p.callIndex++
	}

	return content, thinkingSb.String(), toolCalls, nil
}

func (p *LFM2Parser) ToolCallOpen() bool {
	return p.state == LFM2CollectingToolCalls
}

// A bare command must be the entire visible answer. Keep only a possible
// leading invocation until EOF. Once a prefix is prose, the last streamed
// chunk cannot turn a code example into a command.
func (p *LFM2Parser) resolveBare(s string, done bool) (string, []api.ToolCall) {
	if p.bare.Len() > 0 {
		p.bare.WriteString(s)
		s = p.bare.String()
	}
	body := strings.TrimLeftFunc(s, unicode.IsSpace)
	body = strings.TrimLeftFunc(strings.TrimPrefix(body, "["), unicode.IsSpace)
	name, _, opened := strings.Cut(body, "(")
	name = strings.TrimSpace(name)
	if !done {
		_, possible := p.toolNames[name]
		if !opened {
			for tool := range p.toolNames {
				if strings.HasPrefix(tool, name) {
					possible = true
					break
				}
			}
		}
		if possible {
			if p.bare.Len() == 0 {
				p.bare.WriteString(s)
			}
			return "", nil
		}
	} else if _, declared := p.toolNames[name]; opened && declared {
		if calls, err := p.parseToolCallsContent(s); err == nil && p.toolCallsAllowed(calls) {
			p.bare.Reset()
			p.prose = true
			return "", calls
		}
	}
	p.bare.Reset()
	p.prose = true
	return s, nil
}

func (p *LFM2Parser) toolCallsAllowed(calls []api.ToolCall) bool {
	if len(calls) == 0 {
		return false
	}
	if len(p.toolNames) == 0 {
		return true
	}
	for _, call := range calls {
		if _, ok := p.toolNames[call.Function.Name]; !ok {
			return false
		}
	}
	return true
}

func (p *LFM2Parser) parseEvents() ([]lfm2Event, error) {
	var all []lfm2Event

	keepLooping := true
	for keepLooping {
		var events []lfm2Event
		var err error
		events, keepLooping, err = p.eat()
		if err != nil {
			return nil, err
		}
		if len(events) > 0 {
			all = append(all, events...)
		}
	}

	return all, nil
}

func (p *LFM2Parser) eat() ([]lfm2Event, bool, error) {
	var events []lfm2Event
	bufStr := p.buffer.String()
	if bufStr == "" {
		return events, false, nil
	}

	switch p.state {
	case LFM2LookingForThinking:
		// Decide whether this turn is a reasoning turn (begins with <think>) or a
		// direct answer (no tag). Leading whitespace is ignored either way.
		trimmed := strings.TrimLeftFunc(bufStr, unicode.IsSpace)
		if strings.HasPrefix(trimmed, lfm2ThinkingOpenTag) {
			after := trimmed[len(lfm2ThinkingOpenTag):]
			p.buffer.Reset()
			p.buffer.WriteString(after)
			p.state = LFM2CollectingThinking
			p.needsThinkingLeadingTrim = true
			return events, true, nil
		}
		if trimmed == "" || strings.HasPrefix(lfm2ThinkingOpenTag, trimmed) {
			// Only whitespace so far, or a partial "<think>" prefix; wait for more.
			return events, false, nil
		}
		// Direct answer: no thinking block.
		p.buffer.Reset()
		p.buffer.WriteString(trimmed)
		p.state = LFM2CollectingContent
		return events, true, nil

	case LFM2CollectingThinking:
		// Strip opening <think> tag if present
		if strings.HasPrefix(bufStr, lfm2ThinkingOpenTag) {
			bufStr = bufStr[len(lfm2ThinkingOpenTag):]
			p.needsThinkingLeadingTrim = true
			p.buffer.Reset()
			p.buffer.WriteString(bufStr)
		}

		// Trim leading whitespace after <think> tag (may span multiple chunks)
		if p.needsThinkingLeadingTrim {
			if trimmed := strings.TrimLeftFunc(bufStr, unicode.IsSpace); trimmed != bufStr {
				bufStr = trimmed
				p.buffer.Reset()
				p.buffer.WriteString(bufStr)
			}
			// Clear flag once we have non-whitespace content or buffer is empty
			if len(bufStr) > 0 {
				p.needsThinkingLeadingTrim = false
			}
		}

		if strings.Contains(bufStr, lfm2ThinkingCloseTag) { // thinking[</think>] -> content
			split := strings.SplitN(bufStr, lfm2ThinkingCloseTag, 2)
			thinking := split[0]
			thinking = strings.TrimRightFunc(thinking, unicode.IsSpace)

			remaining := split[1]
			remaining = strings.TrimLeftFunc(remaining, unicode.IsSpace)

			p.buffer.Reset()
			p.buffer.WriteString(remaining)
			p.state = LFM2CollectingContent
			p.needsThinkingLeadingTrim = false
			// Set flag to trim any additional whitespace that may arrive in later chunks
			p.needsContentLeadingTrim = len(remaining) == 0

			if len(thinking) > 0 {
				events = append(events, lfm2EventThinkingContent{content: thinking})
			}
			return events, true, nil
		} else if overlapLen := overlap(bufStr, lfm2ThinkingCloseTag); overlapLen > 0 { // partial </think>
			beforePartialTag := bufStr[:len(bufStr)-overlapLen]
			trailingLen := trailingWhitespaceLen(beforePartialTag)
			ambiguousStart := len(beforePartialTag) - trailingLen

			unambiguous := bufStr[:ambiguousStart]
			ambiguous := bufStr[ambiguousStart:]
			p.buffer.Reset()
			p.buffer.WriteString(ambiguous)
			if len(unambiguous) > 0 {
				events = append(events, lfm2EventThinkingContent{content: unambiguous})
			}
			return events, false, nil
		} else { // otherwise its thinking content
			whitespaceLen := trailingWhitespaceLen(bufStr)
			ambiguousStart := len(bufStr) - whitespaceLen

			unambiguous := bufStr[:ambiguousStart]
			ambiguous := bufStr[ambiguousStart:]
			p.buffer.Reset()
			p.buffer.WriteString(ambiguous)
			if len(unambiguous) > 0 {
				events = append(events, lfm2EventThinkingContent{content: unambiguous})
			}
			return events, false, nil
		}

	case LFM2CollectingContent:
		// Trim leading whitespace after </think> tag (may span multiple chunks)
		if p.needsContentLeadingTrim {
			if trimmed := strings.TrimLeftFunc(bufStr, unicode.IsSpace); trimmed != bufStr {
				bufStr = trimmed
				p.buffer.Reset()
				p.buffer.WriteString(bufStr)
			}
			// Clear flag once we have non-whitespace content
			if len(bufStr) > 0 {
				p.needsContentLeadingTrim = false
			}
		}

		if strings.Contains(bufStr, lfm2ToolCallStartTag) { // content[<|tool_call_start|>] -> tool calls
			split := strings.SplitN(bufStr, lfm2ToolCallStartTag, 2)
			contentBefore := strings.TrimRightFunc(split[0], unicode.IsSpace)
			remaining := split[1]

			p.buffer.Reset()
			p.buffer.WriteString(remaining)
			p.state = LFM2CollectingToolCalls

			if len(contentBefore) > 0 {
				events = append(events, lfm2EventContent{content: contentBefore})
			}
			return events, true, nil
		} else { // otherwise its content
			end := len(bufStr) - overlap(bufStr, lfm2ToolCallStartTag)
			p.buffer.Reset()
			p.buffer.WriteString(bufStr[end:])
			if end > 0 {
				events = append(events, lfm2EventContent{content: bufStr[:end]})
			}
			return events, false, nil
		}

	case LFM2CollectingToolCalls:
		if idx := p.end.find(bufStr, lfm2ToolCallEndTag); idx >= 0 {
			toolCalls, err := p.parseToolCallsContent(bufStr[:idx])
			if err != nil {
				return nil, false, err
			}
			remaining := strings.TrimLeftFunc(bufStr[idx+len(lfm2ToolCallEndTag):], unicode.IsSpace)
			p.state = LFM2CollectingContent
			p.buffer.Reset()
			p.buffer.WriteString(remaining)
			for _, tc := range toolCalls {
				events = append(events, lfm2EventToolCall{toolCall: tc})
			}
			return events, true, nil
		}
	}
	return events, false, nil
}

// parseToolCallsContent parses one or more Python-style tool calls.
// Example: [func1(arg='v'), func2(x=1)]
func (p *LFM2Parser) parseToolCallsContent(content string) ([]api.ToolCall, error) {
	content = strings.TrimSpace(content)

	// Be tolerant of malformed outputs that include wrapper tags without proper pairing.
	content = strings.TrimSpace(strings.TrimPrefix(content, lfm2ToolCallStartTag))
	content = strings.TrimSpace(strings.TrimSuffix(content, lfm2ToolCallEndTag))

	// Parse Python-style format: [func(arg1='val1'),func2(arg2='val2')] or func(arg1='val1')
	return p.parsePythonStyleToolCalls(content)
}

// parsePythonStyleToolCalls parses one or more Python-style tool calls
// Examples: [bash(command='ls'),bash(command='pwd')] or bash(command='ls')
func (p *LFM2Parser) parsePythonStyleToolCalls(content string) ([]api.ToolCall, error) {
	content = strings.TrimSpace(content)

	if strings.HasPrefix(content, "[") && strings.HasSuffix(content, "]") {
		content = content[1 : len(content)-1]
	} else if strings.HasSuffix(content, ",") {
		return nil, errors.New("incomplete LFM2 tool list")
	}
	items, err := splitPythonFields(content, ',')
	if err != nil {
		return nil, err
	}
	if len(items) == 0 {
		return nil, errors.New("no tool calls found")
	}
	calls := make([]api.ToolCall, 0, len(items))
	for _, item := range items {
		open := strings.IndexByte(item, '(')
		if open < 1 || findMatchingParen(item, open) != len(item)-1 {
			return nil, errors.New("invalid LFM2 tool call")
		}
		name := strings.TrimSpace(item[:open])
		if name == "" || strings.ContainsAny(name, "[]{}='\":,") || strings.IndexFunc(name, unicode.IsSpace) >= 0 {
			return nil, errors.New("invalid LFM2 tool name")
		}
		args := api.NewToolCallFunctionArguments()
		if err := parsePythonArgs(item[open+1:len(item)-1], &args); err != nil {
			return nil, err
		}
		calls = append(calls, api.ToolCall{Function: api.ToolCallFunction{Name: name, Arguments: args}})
	}
	return calls, nil
}

// findMatchingParen finds the index of the closing parenthesis matching the one at openIdx
// Returns -1 if not found. Handles nested parentheses and quoted strings.
func findMatchingParen(s string, openIdx int) int {
	depth := 1
	i := openIdx + 1
	for i < len(s) && depth > 0 {
		switch s[i] {
		case '(':
			depth++
		case ')':
			depth--
			if depth == 0 {
				return i
			}
		case '\'', '"':
			// Skip quoted string
			quote := s[i]
			i++
			for i < len(s) && s[i] != quote {
				if s[i] == '\\' && i+1 < len(s) {
					i++ // skip escaped char
				}
				i++
			}
		}
		i++
	}
	return -1
}

// parseToolCallContent parses a single tool call (for backward compatibility with tests)
func (p *LFM2Parser) parseToolCallContent(content string) (api.ToolCall, error) {
	calls, err := p.parseToolCallsContent(content)
	if err != nil {
		return api.ToolCall{}, err
	}
	if len(calls) == 0 {
		return api.ToolCall{}, errors.New("no tool call found")
	}
	return calls[0], nil
}

// parsePythonArgs parses Python-style keyword arguments: key='value', key2="value2"
func parsePythonArgs(argsStr string, args *api.ToolCallFunctionArguments) error {
	fields, err := splitPythonFields(argsStr, ',')
	if err != nil {
		return err
	}
	for _, field := range fields {
		key, token, found := strings.Cut(field, "=")
		key, token = strings.TrimSpace(key), strings.TrimSpace(token)
		if !found || key == "" || token == "" || strings.IndexFunc(key, unicode.IsSpace) >= 0 {
			return errors.New("invalid LFM2 keyword argument")
		}
		if _, exists := args.Get(key); exists {
			return errors.New("duplicate LFM2 keyword argument")
		}
		value, err := parsePythonLiteral(token)
		if err != nil {
			return err
		}
		args.Set(key, value)
	}
	return nil
}

func parsePythonLiteral(token string) (any, error) {
	switch token {
	case "":
		return nil, errors.New("missing LFM2 value")
	case "true", "True":
		return true, nil
	case "false", "False":
		return false, nil
	case "null", "None":
		return nil, nil
	}

	if token[0] == '\'' || token[0] == '"' {
		// LFM2 preserves backslash escapes in top-level keyword strings.
		return pythonQuotedBody(token)
	}

	if strings.HasPrefix(token, "[") || strings.HasPrefix(token, "{") {
		var parsed any
		if decodeTypedToolJSON(token, &parsed) {
			return api.ToolArgumentNumbers(parsed), nil
		}

		if converted, err := pythonLiteralToJSON(token); err == nil {
			if decodeTypedToolJSON(converted, &parsed) {
				return api.ToolArgumentNumbers(parsed), nil
			}
		}
		return nil, errors.New("invalid LFM2 list or object")
	}

	return pythonNumberOrText(token)
}

func pythonLiteralToJSON(s string) (string, error) {
	var out strings.Builder
	out.Grow(len(s) + len(s)/8)

	inString := false
	var quote byte
	escaped := false

	for i := 0; i < len(s); i++ {
		ch := s[i]

		if inString {
			if escaped {
				if ch != '\'' {
					out.WriteByte('\\')
				}
				out.WriteByte(ch)
				escaped = false
				continue
			}

			if ch == '\\' {
				escaped = true
				continue
			}

			if ch == quote {
				out.WriteByte('"')
				inString = false
				continue
			}

			if quote == '\'' && ch == '"' {
				out.WriteString(`\"`)
				continue
			}

			out.WriteByte(ch)
			continue
		}

		if ch == '\'' || ch == '"' {
			inString = true
			quote = ch
			escaped = false
			out.WriteByte('"')
			continue
		}

		// Replace Python identifiers with JSON equivalents when outside strings.
		if isIdentStart(ch) {
			j := i + 1
			for j < len(s) && isIdentPart(s[j]) {
				j++
			}

			ident := s[i:j]
			switch ident {
			case "True":
				out.WriteString("true")
			case "False":
				out.WriteString("false")
			case "None":
				out.WriteString("null")
			default:
				out.WriteString(ident)
			}

			i = j - 1
			continue
		}

		out.WriteByte(ch)
	}

	if inString {
		return "", errors.New("unterminated string")
	}

	return out.String(), nil
}

func isIdentStart(b byte) bool {
	return (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') || b == '_'
}

func isIdentPart(b byte) bool {
	return isIdentStart(b) || (b >= '0' && b <= '9')
}
