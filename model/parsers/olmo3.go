package parsers

import (
	"fmt"
	"regexp"
	"strings"

	"github.com/ollama/ollama/api"
)

type olmo3ParserState int

const (
	olmo3StateContent olmo3ParserState = iota
	olmo3StateToolCalls
)

const (
	olmo3FuncCallsOpenTag  = "<function_calls>"
	olmo3FuncCallsCloseTag = "</function_calls>"
)

type Olmo3Parser struct {
	utf8Tail  streamUTF8Tail
	state     olmo3ParserState
	buffer    strings.Builder
	callIndex int
	end       pythonGroupEnd
}

func (p *Olmo3Parser) HasToolSupport() bool {
	return true
}

func (p *Olmo3Parser) HasThinkingSupport() bool {
	return false
}

func (p *Olmo3Parser) ThinkingClose() []string {
	return nil
}

func (p *Olmo3Parser) PreservedTokens() []string {
	return []string{
		olmo3FuncCallsOpenTag,
		olmo3FuncCallsCloseTag,
	}
}

func (p *Olmo3Parser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	*p = Olmo3Parser{}
	return tools
}

func (p *Olmo3Parser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	s = p.utf8Tail.complete(s, done)
	if p.state == olmo3StateContent && p.buffer.Len() == 0 && !strings.Contains(s, "<") {
		return s, "", nil, nil
	}
	if p.buffer.Len() > 0 {
		p.buffer.WriteString(s)
		s = p.buffer.String()
	}
	var visible strings.Builder
	for {
		if p.state == olmo3StateContent {
			before, rest, open := strings.Cut(s, olmo3FuncCallsOpenTag)
			p.buffer.Reset()
			if !open {
				end := len(s)
				if !done {
					end -= overlap(s, olmo3FuncCallsOpenTag)
				}
				visible.WriteString(s[:end])
				p.buffer.WriteString(s[end:])
				break
			}
			visible.WriteString(before)
			p.state = olmo3StateToolCalls
			s = rest
		}

		end := p.end.find(s, olmo3FuncCallsCloseTag)
		if end < 0 {
			if done {
				return "", "", nil, fmt.Errorf("incomplete OLMo tool call")
			}
			if p.buffer.Len() == 0 {
				p.buffer.WriteString(s)
			}
			break
		}
		group, err := parseOlmo3FunctionCalls(s[:end])
		if err != nil {
			return "", "", nil, err
		}
		for i := range group {
			group[i].Function.Index = p.callIndex
			p.callIndex++
		}
		calls = append(calls, group...)
		p.buffer.Reset()
		p.state = olmo3StateContent
		s = s[end+len(olmo3FuncCallsCloseTag):]
	}
	return visible.String(), "", calls, nil
}

// parseOlmo3FunctionCalls parses function calls in Python-esque format:
// func_name(arg1="value1", arg2=123)
// Multiple calls are separated by newlines
func parseOlmo3FunctionCalls(s string) ([]api.ToolCall, error) {
	var calls []api.ToolCall
	s = strings.TrimSpace(s)
	if s == "" {
		return calls, nil
	}

	// Split by newlines for multiple function calls
	lines := strings.Split(s, "\n")
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}

		call, err := parseOlmo3SingleFunctionCall(line)
		if err != nil {
			return nil, fmt.Errorf("failed to parse OLMo call %d: %w", len(calls)+1, err)
		}
		calls = append(calls, call)
	}

	return calls, nil
}

// Regex to match function call: func_name(args)
var funcCallRegex = regexp.MustCompile(`^(\w+)\((.*)\)$`)

func parseOlmo3SingleFunctionCall(s string) (api.ToolCall, error) {
	matches := funcCallRegex.FindStringSubmatch(s)
	if matches == nil {
		return api.ToolCall{}, fmt.Errorf("invalid function call format")
	}

	funcName := matches[1]
	argsStr := matches[2]

	args, err := parseOlmo3Arguments(argsStr)
	if err != nil {
		return api.ToolCall{}, fmt.Errorf("failed to parse arguments: %w", err)
	}

	return api.ToolCall{
		Function: api.ToolCallFunction{
			Name:      funcName,
			Arguments: args,
		},
	}, nil
}

// parseOlmo3Arguments parses comma-separated key=value pairs
// Handles nested parentheses, brackets, braces, and quoted strings
func parseOlmo3Arguments(s string) (api.ToolCallFunctionArguments, error) {
	args := api.NewToolCallFunctionArguments()
	s = strings.TrimSpace(s)
	if s == "" {
		return args, nil
	}

	// Split by commas, but respect nested structures and quotes
	parts, err := splitPythonFields(s, ',')
	if err != nil {
		return args, err
	}

	for _, part := range parts {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}

		// Find the first = sign
		eqIdx := strings.Index(part, "=")
		if eqIdx == -1 {
			return api.ToolCallFunctionArguments{}, fmt.Errorf("invalid OLMo argument format")
		}

		key := strings.TrimSpace(part[:eqIdx])
		if key == "" {
			return args, fmt.Errorf("empty OLMo argument name")
		}
		if _, exists := args.Get(key); exists {
			return args, fmt.Errorf("duplicate OLMo argument")
		}
		valueStr := strings.TrimSpace(part[eqIdx+1:])

		value, err := parseOlmo3Value(valueStr)
		if err != nil {
			return api.ToolCallFunctionArguments{}, fmt.Errorf("failed to parse value for %s: %w", key, err)
		}

		args.Set(key, value)
	}

	return args, nil
}

// Parse the compact Python-style literal syntax used by OLMo.
func parseOlmo3Value(s string) (any, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil, fmt.Errorf("empty OLMo value")
	}
	switch s[0] {
	case '"', '\'':
		value, err := olmoString(s)
		if err != nil {
			return nil, err
		}
		return value, nil
	case '[':
		if !strings.HasSuffix(s, "]") {
			return nil, fmt.Errorf("incomplete OLMo array")
		}
		parts, err := splitPythonFields(s[1:len(s)-1], ',')
		if err != nil {
			return nil, err
		}
		arr := make([]any, 0, len(parts))
		for _, part := range parts {
			value, err := parseOlmo3Value(part)
			if err != nil {
				return nil, err
			}
			arr = append(arr, value)
		}
		return arr, nil
	case '{':
		if !strings.HasSuffix(s, "}") {
			return nil, fmt.Errorf("incomplete OLMo object")
		}
		parts, err := splitPythonFields(s[1:len(s)-1], ',')
		if err != nil {
			return nil, err
		}
		obj := make(map[string]any, len(parts))
		for _, part := range parts {
			pair, err := splitPythonFields(part, ':')
			if err != nil || len(pair) != 2 {
				return nil, fmt.Errorf("invalid OLMo object entry")
			}
			key := pair[0]
			if key[0] == '\'' || key[0] == '"' {
				key, err = olmoString(key)
				if err != nil {
					return nil, err
				}
			}
			if _, exists := obj[key]; exists {
				return nil, fmt.Errorf("duplicate OLMo object key")
			}
			value, err := parseOlmo3Value(pair[1])
			if err != nil {
				return nil, err
			}
			obj[key] = value
		}
		return obj, nil
	}
	switch s {
	case "true", "True":
		return true, nil
	case "false", "False":
		return false, nil
	case "null", "None", "nil":
		return nil, nil
	}
	return pythonNumberOrText(s)
}

var olmoEscapes = strings.NewReplacer(
	`\\`, `\`, `\"`, `"`, `\'`, `'`, `\n`, "\n", `\t`, "\t", `\r`, "\r",
)

func olmoString(s string) (string, error) {
	inner, err := pythonQuotedBody(s)
	if err != nil || !strings.Contains(inner, `\`) {
		return inner, err
	}
	return olmoEscapes.Replace(inner), nil
}
