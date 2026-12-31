package parsers

import (
	"encoding/json"
	"errors"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
)

type FunctionGemmaParserState int

const (
	FunctionGemmaCollectingContent FunctionGemmaParserState = iota
	FunctionGemmaCollectingToolCalls
)

const (
	functionGemmaFunctionCallOpen  = "<start_function_call>"
	functionGemmaFunctionCallClose = "<end_function_call>"
	functionGemmaEscape            = "<escape>"
)

// This format uses <start_function_call>call:name{args}<end_function_call> for tool calls.
type FunctionGemmaParser struct {
	utf8Tail  streamUTF8Tail
	state     FunctionGemmaParserState
	buffer    strings.Builder
	tools     []api.Tool
	callIndex int
	scanFrom  int // bytes through the last closing tag inside a string
}

func (p *FunctionGemmaParser) HasToolSupport() bool     { return true }
func (p *FunctionGemmaParser) HasThinkingSupport() bool { return false }
func (p *FunctionGemmaParser) ThinkingClose() []string  { return nil }

func (p *FunctionGemmaParser) PreservedTokens() []string {
	return []string{
		functionGemmaFunctionCallOpen,
		functionGemmaFunctionCallClose,
		functionGemmaEscape,
	}
}

func (p *FunctionGemmaParser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.utf8Tail = ""
	p.buffer.Reset()
	p.tools = tools
	p.state = FunctionGemmaCollectingContent
	p.callIndex = 0
	p.scanFrom = 0
	return tools
}

type functionGemmaEvent interface {
	isFunctionGemmaEvent()
}

type FunctionGemmaEventContent struct {
	content string
}

type functionGemmaEventToolCall struct {
	toolCall api.ToolCall
}

func (FunctionGemmaEventContent) isFunctionGemmaEvent()  {}
func (functionGemmaEventToolCall) isFunctionGemmaEvent() {}

func (p *FunctionGemmaParser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	s = p.utf8Tail.complete(s, done)
	if appendToolDelta(&p.buffer, s, !done && p.state == FunctionGemmaCollectingToolCalls, functionGemmaFunctionCallClose) {
		return "", "", nil, nil
	}
	events, err := p.parseEvents(done)
	if err != nil {
		return "", "", nil, err
	}

	var toolCalls []api.ToolCall
	var contentSb strings.Builder
	for _, event := range events {
		switch event := event.(type) {
		case functionGemmaEventToolCall:
			toolCalls = append(toolCalls, event.toolCall)
		case FunctionGemmaEventContent:
			contentSb.WriteString(event.content)
		}
	}

	for i := range toolCalls {
		toolCalls[i].Function.Index = p.callIndex
		p.callIndex++
	}

	return contentSb.String(), "", toolCalls, nil
}

func (p *FunctionGemmaParser) parseEvents(done bool) ([]functionGemmaEvent, error) {
	var events []functionGemmaEvent
	buf := p.buffer.String()
	for {
		if p.state == FunctionGemmaCollectingContent {
			text, remaining, open := strings.Cut(buf, functionGemmaFunctionCallOpen)
			if !open && !done {
				n := len(buf) - overlap(buf, functionGemmaFunctionCallOpen)
				text, remaining = buf[:n], buf[n:]
			}
			if text != "" {
				events = append(events, FunctionGemmaEventContent{content: text})
			}
			buf = remaining
			if !open {
				break
			}
			p.state = FunctionGemmaCollectingToolCalls
		}

		end := p.callEnd(buf, done)
		if end < 0 {
			if done {
				return nil, errors.New("incomplete FunctionGemma tool call")
			}
			break
		}
		tc, err := p.parseToolCall(buf[:end])
		if err != nil {
			return nil, err
		}
		events = append(events, functionGemmaEventToolCall{toolCall: tc})
		buf = buf[end+len(functionGemmaFunctionCallClose):]
		p.state = FunctionGemmaCollectingContent
		p.scanFrom = 0
	}

	if len(buf) < p.buffer.Len() {
		p.buffer.Reset()
		p.buffer.WriteString(buf)
	}
	return events, nil
}

// The renderer encloses strings in <escape> tokens. A closing tag inside
// one of those strings is data, even when the next token is in another
// chunk. Resume at the last such tag to avoid rescanning long arguments.
func (p *FunctionGemmaParser) callEnd(buf string, done bool) int {
	inString := p.scanFrom != 0
	for {
		before, _, found := strings.Cut(buf[p.scanFrom:], functionGemmaFunctionCallClose)
		if !found {
			// Older outputs can use a lone <escape> as the literal last
			// value. Only disambiguate it at EOF, never partway through a
			// string containing a literal closing tag.
			if done && inString && strings.HasSuffix(buf, functionGemmaEscape+"}"+functionGemmaFunctionCallClose) {
				return len(buf) - len(functionGemmaFunctionCallClose)
			}
			return -1
		}
		for text := before; ; {
			var i int
			if inString {
				i = functionGemmaStringEnd(text)
			} else {
				i = strings.Index(text, functionGemmaEscape)
			}
			if i < 0 {
				break
			}
			text = text[i+len(functionGemmaEscape):]
			inString = !inString
		}
		end := p.scanFrom + len(before)
		if !inString {
			return end
		}
		p.scanFrom = end + len(functionGemmaFunctionCallClose)
	}
}

// The renderer leaves literal <escape> text in string values. Only a
// marker at a value boundary can close the string.
func functionGemmaStringEnd(s string) int {
	for start := 0; ; {
		i := strings.Index(s[start:], functionGemmaEscape)
		if i < 0 {
			return -1
		}
		i += start
		start = i + len(functionGemmaEscape)
		after := strings.TrimLeft(s[start:], " \t\r\n")
		if len(after) > 0 && (after[0] == ',' || after[0] == '}' || after[0] == ']') {
			return i
		}
	}
}

func (p *FunctionGemmaParser) parseToolCall(content string) (api.ToolCall, error) {
	head, body, open := strings.Cut(strings.TrimSpace(content), "{")
	name, prefix := strings.CutPrefix(head, "call:")
	name = strings.TrimSpace(name)
	if !open || !prefix || name == "" || strings.ContainsAny(name, "{}[],<>: \t\r\n") {
		return api.ToolCall{}, errors.New("invalid FunctionGemma tool call header")
	}

	r := functionGemmaArguments{rest: body}
	args, err := r.object(1)
	if err != nil {
		return api.ToolCall{}, err
	}
	if strings.TrimSpace(r.rest) != "" {
		return api.ToolCall{}, errors.New("unexpected text after FunctionGemma arguments")
	}
	return api.ToolCall{Function: api.ToolCallFunction{Name: name, Arguments: args}}, nil
}

// Consume each value once. Splitting on commas at every level can discard
// incomplete members or turn a malformed nested value into a plain string.
type functionGemmaArguments struct {
	rest string
}

func (r *functionGemmaArguments) take(token string) bool {
	var ok bool
	r.rest, ok = strings.CutPrefix(strings.TrimLeft(r.rest, " \t\r\n"), token)
	return ok
}

func (r *functionGemmaArguments) object(depth int) (api.ToolCallFunctionArguments, error) {
	args := api.NewToolCallFunctionArguments()
	if r.take("}") {
		return args, nil
	}
	for {
		i := strings.IndexAny(r.rest, ":{}[],")
		if i < 0 || r.rest[i] != ':' {
			return args, errors.New("expected a key and value in FunctionGemma arguments")
		}
		key := strings.TrimSpace(r.rest[:i])
		if _, exists := args.Get(key); exists || key == "" || strings.Contains(key, functionGemmaEscape) {
			return args, errors.New("invalid or duplicate FunctionGemma argument name")
		}
		r.rest = r.rest[i+1:]
		v, err := r.value(depth)
		if err != nil {
			return args, err
		}
		args.Set(key, v)
		if r.take("}") {
			return args, nil
		}
		if !r.take(",") {
			return args, errors.New("expected ',' or '}' in FunctionGemma arguments")
		}
	}
}

func (r *functionGemmaArguments) value(depth int) (any, error) {
	// Bound recursion to the nesting limit used by encoding/json.
	if depth > 10000 {
		return nil, errors.New("FunctionGemma arguments nested too deeply")
	}
	if r.take(functionGemmaEscape) {
		i := functionGemmaStringEnd(r.rest)
		if i < 0 {
			if depth == 1 && r.rest == "}" {
				return functionGemmaEscape, nil
			}
			return nil, errors.New("incomplete FunctionGemma string")
		}
		s := r.rest[:i]
		r.rest = r.rest[i+len(functionGemmaEscape):]
		return s, nil
	}
	if r.take("{") {
		obj, err := r.object(depth + 1)
		if err != nil {
			return nil, err
		}
		return obj.ToMap(), nil
	}
	if r.take("[") {
		items := []any{}
		if r.take("]") {
			return items, nil
		}
		for {
			item, err := r.value(depth + 1)
			if err != nil {
				return nil, err
			}
			items = append(items, item)
			if r.take("]") {
				return items, nil
			}
			if !r.take(",") {
				return nil, errors.New("expected ',' or ']' in FunctionGemma array")
			}
		}
	}

	i := strings.IndexAny(r.rest, ",}]")
	if i < 0 {
		return nil, errors.New("incomplete FunctionGemma argument")
	}
	raw := strings.TrimSpace(r.rest[:i])
	if raw == "" || strings.ContainsAny(raw, "{[") || strings.Contains(raw, functionGemmaEscape) {
		return nil, errors.New("invalid FunctionGemma argument")
	}
	// Older outputs use bare times and URLs. A colon in the first word
	// belongs to that value, but "x:1 y:2" is missing a comma.
	if prefix, _, colon := strings.Cut(raw, ":"); colon && (prefix == "" || strings.ContainsAny(prefix, " \t\r\n")) {
		return nil, errors.New("invalid FunctionGemma argument separator")
	}
	r.rest = r.rest[i:]
	switch raw {
	case "true":
		return true, nil
	case "false":
		return false, nil
	}

	// Preserve bare identifiers and dates. A numeric prefix is insufficient,
	// and non-finite floats cannot be serialized in a tool response.
	if (raw[0] == '-' || raw[0] >= '0' && raw[0] <= '9') && json.Valid([]byte(raw)) {
		if n, err := strconv.ParseInt(raw, 10, 64); err == nil {
			return n, nil
		}
		return api.ToolArgumentNumbers(json.Number(raw)), nil
	}
	return raw, nil
}
