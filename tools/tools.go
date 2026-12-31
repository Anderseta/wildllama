package tools

import (
	"bytes"
	"encoding/json"
	"strings"
	"text/template"

	"github.com/ollama/ollama/api"
)

type toolsState int

const (
	toolsState_LookingForTag toolsState = iota
	toolsState_ToolCalling
	toolsState_Done
)

type Parser struct {
	tag   string
	tools []api.Tool

	state  toolsState
	buffer []byte
	n      int

	object        jsonSpan
	ending        jsonSpan
	bufferExposed bool
}

// GetBuffer exposes mutable pending bytes. Such callers can change delimiters
// between chunks, so their parser must keep scanning the full buffer.
func (p *Parser) GetBuffer() []byte {
	p.bufferExposed = true
	return p.buffer
}

// Tag returns the tool-call tag string the parser looks for in the output
// stream.
func (p *Parser) Tag() string {
	return p.tag
}

// NewParser creates a new tool call parser from a model's chat
// template and a list of provided tools.
func NewParser(tmpl *template.Template, tools []api.Tool) *Parser {
	return NewParserWithTag(tools, parseTag(tmpl))
}

func NewParserWithTag(tools []api.Tool, tag string) *Parser {
	return &Parser{
		tag:   tag,
		tools: tools,
	}
}

// Add processes a string input to parse tool calls and content that
// should be sent back to the user.
func (p *Parser) Add(s string) (calls []api.ToolCall, content string) {
	if p.state == toolsState_Done {
		return nil, s
	}

	// Most text chunks cannot contain even the first byte of the delimiter.
	// Forward those directly when no partial tag was carried from the last one.
	if p.state == toolsState_LookingForTag && len(p.buffer) == 0 && p.tag != "" && strings.IndexByte(s, p.tag[0]) < 0 {
		if (p.tag == "{" || p.tag == "[") && strings.TrimSpace(s) != "" {
			p.state = toolsState_Done
		}
		p.buffer = []byte{}
		return nil, s
	}

	p.buffer = append(p.buffer, s...)
	if p.bufferExposed {
		p.object, p.ending = jsonSpan{}, jsonSpan{}
	}

	if p.state == toolsState_LookingForTag {
		i, found := p.findTag()

		if i == -1 {
			content = string(p.buffer)
			p.buffer = []byte{}
		} else {
			content = string(p.buffer[:i])
			p.buffer = p.buffer[i:]
		}

		// for models where { or [ are used as tool calling
		// tags, we only support parsing tools if the first non-
		// whitespace character is { or [
		if p.tag == "{" || p.tag == "[" {
			if strings.TrimSpace(content) != "" {
				p.state = toolsState_Done
				content += string(p.buffer)
				p.buffer = nil // Already emitted. Content must not repeat this suffix at EOF.
				return nil, content
			}
		}

		if !found {
			return nil, content
		}

		p.state = toolsState_ToolCalling
	}

	buffered := len(p.buffer)
	for {
		call := p.parseToolCall()
		if call == nil {
			break
		}

		calls = append(calls, *call)
	}

	if p.done() {
		p.state = toolsState_Done
		content += string(p.buffer)
		p.buffer = []byte{}
		p.object = jsonSpan{}
	} else if !p.bufferExposed && len(calls) != 0 && buffered >= 64<<10 && len(p.buffer) <= 4096 {
		// A trailing delimiter must not keep a large, consumed argument alive.
		p.buffer = bytes.Clone(p.buffer)
	}

	return calls, content
}

// findTag searches the buffer to find and handle a tool calling tag
// returning true if the tag was found and false otherwise, and
// a string content signaling any content that should be sent back to the user
func (p *Parser) findTag() (int, bool) {
	// First check for complete substring anywhere in s
	if i := bytes.Index(p.buffer, []byte(p.tag)); i > -1 {
		return i, true
	}

	// Then check for partial suffix overlap
	max := min(len(p.buffer), len(p.tag))
	for i := max; i > 0; i-- {
		if bytes.HasSuffix(p.buffer, []byte(p.tag[:i])) {
			return len(p.buffer) - i, false
		}
	}
	return -1, false
}

// parseToolCall finds the next complete tool call in the buffer
// incrementing n and advancing the buffer.
func (p *Parser) parseToolCall() *api.ToolCall {
	// Every supported argument form requires a complete JSON object. Wait for
	// it before looking up tool names in a potentially long, partial argument.
	if p.object.data == nil {
		if !p.object.advance(p.buffer, '{', '}', true) {
			return nil
		}
		body := p.buffer[p.object.start:p.object.next]
		if tool, args := p.namedObject(body); tool != nil {
			return p.completeCall(tool, args, p.object.next-1)
		}
	}
	data := p.object.decodeObject(p.buffer)
	if data == nil {
		return nil
	}
	tool, end := p.selectTool(data)
	if tool == nil {
		return nil
	}

	// For a name outside JSON the whole object is the argument list,
	// including any field that happens to be called "name".
	argsMap := data
	if end == 0 {
		argsMap, _ = p.object.findArguments(tool, p.buffer)
		if argsMap == nil {
			return nil
		}
	}
	end = max(end, p.object.next-1)

	args := api.NewToolCallFunctionArguments()
	for k, v := range argsMap {
		args.Set(k, v)
	}
	return p.completeCall(tool, args, end)
}

func (p *Parser) completeCall(tool *api.Tool, args api.ToolCallFunctionArguments, end int) *api.ToolCall {
	tc := &api.ToolCall{
		Function: api.ToolCallFunction{
			Name:      tool.Function.Name,
			Arguments: args,
			Index:     p.n,
		},
	}

	p.n++
	p.buffer = p.buffer[end:]
	p.object, p.ending = jsonSpan{}, jsonSpan{}
	return tc
}

// The common two-field call can decode its arguments straight into the
// ordered result. Going through two maps both copies the entire object and
// randomizes the order of keys on replay. Leave nested function envelopes,
// escaped names and additional fields to the general decoder.
func (p *Parser) namedObject(body []byte) (*api.Tool, api.ToolCallFunctionArguments) {
	var empty api.ToolCallFunctionArguments
	// advance has already identified the opening and closing braces.
	fields := bytes.Trim(body[1:len(body)-1], " \t\r\n")
	// Split only at the outer separator. The other field is a plain name,
	// so any commas inside the object or its strings stay in the argument.
	var nameField, argField []byte
	if bytes.HasPrefix(fields, []byte(`"name"`)) {
		nameField, argField, _ = bytes.Cut(fields, []byte(","))
	} else if i := bytes.LastIndexByte(fields, ','); i >= 0 {
		argField, nameField = fields[:i], fields[i+1:]
	} else {
		return nil, empty
	}
	nameKey, name, ok := bytes.Cut(nameField, []byte(":"))
	if !ok || !bytes.Equal(bytes.Trim(nameKey, " \t\r\n"), []byte(`"name"`)) {
		return nil, empty
	}
	name = bytes.Trim(name, " \t\r\n")
	if len(name) < 3 || name[0] != '"' || name[len(name)-1] != '"' {
		return nil, empty
	}
	name = name[1 : len(name)-1]
	for _, c := range name {
		if c < ' ' || c >= 0x80 || c == '"' || c == '\\' {
			return nil, empty
		}
	}
	key, raw, ok := bytes.Cut(argField, []byte(":"))
	key = bytes.Trim(key, " \t\r\n")
	if !ok || !bytes.Equal(key, []byte(`"arguments"`)) && !bytes.Equal(key, []byte(`"parameters"`)) {
		return nil, empty
	}
	raw = bytes.Trim(raw, " \t\r\n")
	if len(raw) < 2 || raw[0] != '{' || raw[len(raw)-1] != '}' {
		return nil, empty
	}
	// Preserve encoding/json's nesting limit, which includes the envelope.
	if len(raw) >= 20000 && bytes.Count(raw, []byte("{"))+bytes.Count(raw, []byte("[")) >= 10000 && !json.Valid(body) {
		return nil, empty
	}
	for i := range p.tools {
		if string(name) == p.tools[i].Function.Name {
			var args api.ToolCallFunctionArguments
			if args.UnmarshalJSON(raw) == nil {
				return &p.tools[i], args
			}
			break
		}
	}
	return nil, empty
}

// A tool mentioned in an argument or in the next call must not override
// the explicit function name, regardless of field or chunk order.
func (p *Parser) selectTool(data map[string]any) (*api.Tool, int) {
	if p.tag != "{" && p.tag != "[" && data["arguments"] == nil && data["parameters"] == nil && data["function"] == nil {
		// Legacy templates can put a function name before a bare object.
		prefix := p.buffer[:p.object.start]
		if bytes.HasPrefix(prefix, []byte(p.tag)) {
			prefix = prefix[len(p.tag):]
		}
		if tool, end := findTool(p.tools, prefix); tool != nil {
			return tool, end
		}
	}
	obj := data
	if inner, ok := data["function"].(map[string]any); ok && data["name"] == nil {
		obj = inner
	}
	if name, present := obj["name"]; present {
		for i := range p.tools {
			if name == p.tools[i].Function.Name && name != "" {
				return &p.tools[i], 0
			}
		}
		return nil, 0
	}
	// Some templates use the tool name itself as the JSON key.
	for i := range p.tools {
		if _, ok := data[p.tools[i].Function.Name]; ok {
			return &p.tools[i], 0
		}
	}
	if p.tag == "{" || p.tag == "[" {
		return nil, 0
	}
	// Accept a name after the object, but never search into the next one.
	suffix := p.buffer[p.object.next:]
	if i := bytes.IndexAny(suffix, "<{["); i >= 0 {
		suffix = suffix[:i]
	}
	tool, end := findTool(p.tools, suffix)
	return tool, p.object.next + end
}

// findTool finds the first tool name in the list that matches the
// beginning of the buffer, returning nil if no tool is found
// or if the buffer ends with a partial tool name since we need
// to wait for more data to disambiguate.
// The second return value is the end position of the tool name
// if one is found, otherwise 0.
func findTool(tools []api.Tool, buf []byte) (*api.Tool, int) {
	if len(buf) == 0 {
		return nil, 0
	}

	// check if buffer ends with a partial tool name
	// this prevents matching "get" when seeing "get_weather"
	var longest string
	for _, t := range tools {
		if len(t.Function.Name) > len(longest) {
			longest = t.Function.Name
		}
	}

	// Only check up to longest characters from the end
	for i := 1; i <= min(len(buf), len(longest)); i++ {
		tail := buf[len(buf)-i:]
		for _, t := range tools {
			name := []byte(t.Function.Name)
			if len(tail) < len(name) && bytes.HasPrefix(name, tail) {
				return nil, 0
			}
		}
	}

	// find first occurrence of the longest tool name
	var found *api.Tool
	start := -1
	end := -1

	for i := range tools {
		name := []byte(tools[i].Function.Name)
		pos := bytes.Index(buf, name)
		if pos == -1 {
			continue
		}

		// Skip if we have a better match already
		if start != -1 {
			if pos > start {
				continue
			}
			if pos == start && len(name) <= len(found.Function.Name) {
				continue
			}
		}

		found = &tools[i]
		start = pos
		end = pos + len(name)
	}

	if found != nil {
		return found, end
	}

	return nil, 0
}

// findArguments returns the first object that appears to be
// arguments for the provided tool in the provided buffer,
// returning nil if no arguments are found and the end position
// TODO (jmorganca): this does not support parsing omitted arguments
// objects for functions that have all-optional parameters
// e.g. `{"name": "get_conditions", "arguments": {}}` will work but
// `{"name": "get_conditions"}` will not currently work
func (span *jsonSpan) findArguments(tool *api.Tool, buffer []byte) (map[string]any, int) {
	data := span.decodeObject(buffer)
	if data == nil {
		return nil, 0
	}
	if inner, ok := data["function"].(map[string]any); ok && data["name"] == nil {
		data = inner
	}
	if args, found := toolArgumentObject(tool, data); found {
		return args, span.next - 1
	}
	return data, span.next - 1
}

// Decode once even if the name arrives after the object. Use the same
// integer-preserving decoder as native tool calls and history replay.
func (span *jsonSpan) decodeObject(buffer []byte) map[string]any {
	if span.data != nil {
		return span.data
	}
	for span.advance(buffer, '{', '}', true) {
		var data api.ToolCallFunctionArguments
		if err := data.UnmarshalJSON(buffer[span.start:span.next]); err != nil {
			span.complete = false
			continue
		}
		span.data = data.ToMap()
		return span.data
	}
	return nil
}

func toolArgumentObject(tool *api.Tool, obj map[string]any) (map[string]any, bool) {
	findMap := func(name string, obj map[string]any) (map[string]any, bool) {
		if args, ok := obj[name].(map[string]any); ok {
			return args, true
		}
		if argsStr, ok := obj[name].(string); ok {
			var argsData api.ToolCallFunctionArguments
			if err := argsData.UnmarshalJSON([]byte(argsStr)); err == nil {
				return argsData.ToMap(), true
			}
		}
		return nil, false
	}
	if _, hasName := obj["name"]; hasName {
		if args, ok := findMap("arguments", obj); ok {
			return args, true
		}
		if args, ok := findMap("parameters", obj); ok {
			return args, true
		}
		return nil, true
	}
	if args, ok := findMap(tool.Function.Name, obj); ok {
		return args, true
	}
	if _, keyed := obj[tool.Function.Name]; keyed && tool.Function.Name != "" {
		return nil, true
	}

	for _, v := range obj {
		switch child := v.(type) {
		case map[string]any:
			if result, found := toolArgumentObject(tool, child); found {
				return result, true
			}
		case []any:
			for _, item := range child {
				if childObj, ok := item.(map[string]any); ok {
					if result, found := toolArgumentObject(tool, childObj); found {
						return result, true
					}
				}
			}
		}
	}

	return nil, false
}

// done checks if the parser is done parsing by looking
// for closing tag. currently only } and ] are supported
// for closing tags as {} or [] pairs may not always
// represent tool calls and we need to send the content back
func (p *Parser) done() bool {
	switch p.tag {
	case "{":
		return p.ending.advance(p.buffer, '{', '}', false)
	case "[":
		return p.ending.advance(p.buffer, '[', ']', false)
	default:
		return false
	}
}

// jsonSpan tracks the first complete delimited value in a growing buffer.
// The indices remain valid across appends, even when the backing array moves.
type jsonSpan struct {
	start, next, depth        int
	quoted, escaped, complete bool
	data                      map[string]any
}

func (span *jsonSpan) advance(buf []byte, open, close byte, ignoreStrayClose bool) bool {
	if span.complete {
		return true
	}
	for i := span.next; i < len(buf); i++ {
		c := buf[i]
		switch {
		case span.escaped:
			span.escaped = false
		case c == '\\':
			span.escaped = true
		case c == '"':
			span.quoted = !span.quoted
		case span.quoted:
			continue
		case c == open:
			if span.depth == 0 {
				span.start = i
			}
			span.depth++
		case c == close:
			if ignoreStrayClose && span.depth == 0 {
				continue
			}
			span.depth--
			if span.depth == 0 {
				span.next = i + 1
				span.complete = true
				return true
			}
		}
	}
	span.next = len(buf)
	return false
}

// IncompleteCall reports a cut argument or a pending call in a recognized
// batch when the runner reaches its output limit. An ordinary JSON answer
// without an explicit tag or any recognized call is still assistant text.
func (p *Parser) IncompleteCall() bool {
	if p.state != toolsState_ToolCalling {
		return false
	}
	if p.tag == "{" || p.tag == "[" {
		return p.n > 0 && (p.object.depth > 0 || bytes.HasSuffix(bytes.TrimSpace(p.buffer), []byte(",")))
	}
	return p.object.depth > 0 || p.tag != "" && bytes.HasSuffix(bytes.TrimSpace(p.buffer), []byte(p.tag))
}

// Content returns text held back for an ambiguous delimiter at end of stream.
func (p *Parser) Content() string {
	if p.n > 0 {
		return ""
	}

	if p.tag == "{" || p.tag == "[" || len(p.buffer) < len(p.tag) && bytes.HasPrefix([]byte(p.tag), p.buffer) {
		return string(p.buffer)
	}

	return ""
}
