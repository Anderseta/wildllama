package parsers

import (
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
)

const (
	lagunaThinkingOpenTag  = "<think>"
	lagunaThinkingCloseTag = "</think>"
	lagunaToolCallOpenTag  = "<tool_call>"
	lagunaToolCallCloseTag = "</tool_call>"
	lagunaUserOpenTag      = "<user>"
	lagunaUserCloseTag     = "</user>"
	lagunaArgKeyOpenTag    = "<arg_key>"
	lagunaArgKeyCloseTag   = "</arg_key>"
	lagunaArgValueOpenTag  = "<arg_value>"
	lagunaArgValueCloseTag = "</arg_value>"
)

type lagunaParserState int

const (
	lagunaParserStateThinking lagunaParserState = iota
	lagunaParserStateContent
	lagunaParserStateTool
)

type LagunaParser struct {
	utf8Tail              streamUTF8Tail
	state                 lagunaParserState
	buffer                strings.Builder
	tools                 []api.Tool
	callIndex             int
	thinkingEnabled       bool
	thinkingSuppressed    bool
	allowLeadingThinkOpen bool
	trimThinkingStart     bool
	atContentStart        bool
	context               lagunaContentContext
	pendingJSON           bool
	pendingAlias          bool
	toolScan              lagunaToolScan
}

// Track Markdown fences across delta boundaries without retaining the answer.
type lagunaContentContext struct {
	seen, afterColon bool
	fence, marker    byte
	run              int
}

func (c lagunaContentContext) after(s string) lagunaContentContext {
	if text := strings.TrimSpace(s); text != "" {
		c.seen = true
		c.afterColon = strings.HasSuffix(text, ":")
	}
	for i := 0; i < len(s); i++ {
		if s[i] != '`' && s[i] != '~' {
			c.run = 0
			continue
		}
		if c.marker != s[i] {
			c.marker, c.run = s[i], 0
		}
		c.run++
		if c.run == 3 {
			if c.fence == c.marker {
				c.fence = 0
			} else if c.fence == 0 {
				c.fence = c.marker
			}
		}
	}
	return c
}

func (c lagunaContentContext) tagIndex(s, tag string) int {
	for start := 0; start < len(s); {
		idx := strings.Index(s[start:], tag)
		if idx < 0 {
			break
		}
		idx += start
		c = c.after(s[start:idx])
		if c.fence == 0 && !(c.marker == '`' && c.run > 0) {
			return idx
		}
		start = idx + len(tag)
		c.run = 0
	}
	return -1
}

func (p *LagunaParser) HasToolSupport() bool {
	return true
}

func (p *LagunaParser) HasThinkingSupport() bool {
	return true
}

func (p *LagunaParser) ThinkingClose() []string {
	if p.state == lagunaParserStateThinking {
		return []string{lagunaThinkingCloseTag}
	}
	return nil
}

func (p *LagunaParser) PreservedTokens() []string {
	return []string{
		lagunaThinkingOpenTag,
		lagunaThinkingCloseTag,
		lagunaToolCallOpenTag,
		lagunaToolCallCloseTag,
		lagunaUserOpenTag,
		lagunaUserCloseTag,
		lagunaArgKeyOpenTag,
		lagunaArgKeyCloseTag,
		lagunaArgValueOpenTag,
		lagunaArgValueCloseTag,
	}
}

func (p *LagunaParser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.utf8Tail = ""
	p.tools = tools
	p.callIndex = 0
	p.buffer.Reset()
	// The prompt primes the reasoning mode: <think> when thinking is enabled
	// (so the model's output begins with reasoning and no opening tag), or
	// </think> otherwise. Thinking defaults off, matching the chat template.
	p.thinkingEnabled = thinkValue != nil && thinkValue.Bool()
	p.thinkingSuppressed = !p.thinkingEnabled
	p.atContentStart = true
	p.context = lagunaContentContext{}
	p.pendingJSON = false
	p.pendingAlias = false
	p.trimThinkingStart = false
	p.toolScan = lagunaToolScan{}

	// When the request ends with an assistant prefill, the renderer continues
	// that turn in place instead of emitting a fresh generation prompt: it has
	// already written the closing </think>, so the model resumes with content
	// (or a tool call), not reasoning. Start in the content state even when
	// thinking is enabled, otherwise the continuation would be reported as
	// thinking until done and clients would receive an empty answer.
	assistantPrefill := lastMessage != nil && lastMessage.Role == "assistant"

	if p.thinkingEnabled && !assistantPrefill {
		p.state = lagunaParserStateThinking
		p.allowLeadingThinkOpen = true
	} else {
		p.state = lagunaParserStateContent
		p.allowLeadingThinkOpen = false
	}
	return tools
}

// LagunaV8Parser matches the v8 renderer, which closes any assistant history
// turn and emits a fresh assistant generation prompt instead of continuing the
// final assistant message in place.
type LagunaV8Parser struct {
	LagunaParser
}

func (p *LagunaV8Parser) Init(tools []api.Tool, _ *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	return p.LagunaParser.Init(tools, nil, thinkValue)
}

// A held JSON object or <user> alias can only change interpretation at
// a content boundary or EOF. Inspect the new bytes with just enough
// overlap for split markers. A '>' in generated code isn't a boundary.
func lagunaContentBoundary(buf string, start int) bool {
	if strings.IndexByte(buf[start:], '>') < 0 {
		return false
	}
	for _, tag := range []string{lagunaToolCallOpenTag, lagunaThinkingOpenTag, lagunaUserOpenTag, lagunaUserCloseTag} {
		if strings.Contains(buf[max(0, start-len(tag)+1):], tag) {
			return true
		}
	}
	return false
}

func (p *LagunaParser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	s = p.utf8Tail.complete(s, done)
	if p.pendingJSON || p.pendingAlias {
		start := p.buffer.Len()
		p.buffer.WriteString(s)
		if !done && !lagunaContentBoundary(p.buffer.String(), start) {
			return "", "", nil, nil
		}
		p.pendingJSON, p.pendingAlias = false, false
	} else if appendToolDelta(&p.buffer, s, !done && p.state == lagunaParserStateTool, lagunaToolCallCloseTag) {
		return "", "", nil, nil
	}
	var contentSB, thinkingSB strings.Builder

	for {
		progress := false
		switch p.state {
		case lagunaParserStateThinking:
			progress, thinking = p.consumeThinking(done)
			if p.thinkingEnabled {
				thinkingSB.WriteString(thinking)
			}
		case lagunaParserStateContent:
			var parsedCalls []api.ToolCall
			progress, content, parsedCalls, err = p.consumeContent(done)
			if err != nil {
				return "", "", nil, err
			}
			contentSB.WriteString(content)
			if len(parsedCalls) > 0 {
				p.context = lagunaContentContext{}
			} else if content != "" {
				p.context = p.context.after(content)
			}
			calls = append(calls, parsedCalls...)
		case lagunaParserStateTool:
			var call api.ToolCall
			progress, call, err = p.consumeTool(done)
			if err != nil {
				return "", "", nil, err
			}
			if progress {
				p.context = lagunaContentContext{}
				calls = append(calls, call)
			}
		}
		if !progress {
			break
		}
	}

	return contentSB.String(), thinkingSB.String(), calls, nil
}

func (p *LagunaParser) consumeThinking(done bool) (bool, string) {
	acc := p.buffer.String()
	if p.allowLeadingThinkOpen {
		trimmed := strings.TrimLeftFunc(acc, unicode.IsSpace)
		if strings.HasPrefix(trimmed, lagunaThinkingOpenTag) {
			// the model echoed the primed <think>; drop it
			p.buffer.Reset()
			p.buffer.WriteString(trimmed[len(lagunaThinkingOpenTag):])
			p.allowLeadingThinkOpen = false
			p.trimThinkingStart = true
			return true, ""
		}
		if strings.HasPrefix(lagunaThinkingOpenTag, trimmed) && !done {
			// possibly a partial opening tag; keep it (minus leading space) and wait
			p.buffer.Reset()
			p.buffer.WriteString(trimmed)
			return false, ""
		}
		// reasoning begins here: drop the leading whitespace the model emits
		// after the primed <think> (its trained format is "<think>\n…").
		p.buffer.Reset()
		p.buffer.WriteString(trimmed)
		p.allowLeadingThinkOpen = false
		acc = trimmed
	}

	if p.trimThinkingStart {
		acc = strings.TrimLeftFunc(acc, unicode.IsSpace)
		p.buffer.Reset()
		if acc == "" && !done {
			return false, ""
		}
		p.buffer.WriteString(acc)
		p.trimThinkingStart = false
	}
	// Reasoning may end directly in a tool call. A closing think tag
	// after the opener belongs to the tool argument.
	closeIdx := strings.Index(acc, lagunaThinkingCloseTag)
	toolIdx := strings.Index(acc, lagunaToolCallOpenTag)
	if toolIdx >= 0 && (closeIdx < 0 || toolIdx < closeIdx) {
		thinking := strings.TrimRightFunc(acc[:toolIdx], unicode.IsSpace)
		p.buffer.Reset()
		p.buffer.WriteString(acc[toolIdx+len(lagunaToolCallOpenTag):])
		p.state = lagunaParserStateTool
		return true, thinking
	}
	if closeIdx >= 0 {
		thinking := strings.TrimRightFunc(acc[:closeIdx], unicode.IsSpace)
		p.buffer.Reset()
		p.buffer.WriteString(strings.TrimLeftFunc(acc[closeIdx+len(lagunaThinkingCloseTag):], unicode.IsSpace))
		p.state = lagunaParserStateContent
		return true, thinking
	}
	if done {
		p.buffer.Reset()
		p.state = lagunaParserStateContent
		acc = strings.TrimRightFunc(acc, unicode.IsSpace)
		return acc != "", acc
	}

	overlapLen := max(overlap(acc, lagunaThinkingCloseTag), overlap(acc, lagunaToolCallOpenTag))
	keep := overlapLen + trailingWhitespaceLen(acc[:len(acc)-overlapLen])
	if keep < len(acc) {
		emit := acc[:len(acc)-keep]
		p.buffer.Reset()
		p.buffer.WriteString(acc[len(acc)-keep:])
		return emit != "", emit
	}
	return false, ""
}

func (p *LagunaParser) consumeContent(done bool) (bool, string, []api.ToolCall, error) {
	if p.atContentStart {
		// Drop the leading whitespace the model emits before content (its trained
		// format puts a newline after the primed/closed </think>).
		trimmed := strings.TrimLeftFunc(p.buffer.String(), unicode.IsSpace)
		p.buffer.Reset()
		p.buffer.WriteString(trimmed)
		if trimmed == "" {
			return false, "", nil, nil
		}
		p.atContentStart = false
	}
	acc := p.buffer.String()
	toolIdx := p.context.tagIndex(acc, lagunaToolCallOpenTag)
	if p.thinkingEnabled || p.thinkingSuppressed {
		// A later <think> may be literal text in a tool argument.
		if idx := strings.Index(acc, lagunaThinkingOpenTag); idx != -1 && (toolIdx < 0 || idx < toolIdx) {
			content := acc[:idx]
			after := strings.TrimLeftFunc(acc[idx+len(lagunaThinkingOpenTag):], unicode.IsSpace)
			p.buffer.Reset()
			p.buffer.WriteString(after)
			p.state = lagunaParserStateThinking
			p.allowLeadingThinkOpen = false
			p.trimThinkingStart = true
			return true, content, nil, nil
		}
	}
	if p.thinkingEnabled {
		trimmed := strings.TrimLeftFunc(acc, unicode.IsSpace)
		if strings.HasPrefix(trimmed, lagunaThinkingCloseTag) {
			p.buffer.Reset()
			p.buffer.WriteString(strings.TrimLeftFunc(strings.TrimPrefix(trimmed, lagunaThinkingCloseTag), unicode.IsSpace))
			return true, "", nil, nil
		}
		if strings.HasPrefix(lagunaThinkingCloseTag, trimmed) && !done {
			return false, "", nil, nil
		}
	}
	if p.thinkingSuppressed {
		trimmed := strings.TrimLeftFunc(acc, unicode.IsSpace)
		if strings.HasPrefix(trimmed, lagunaThinkingCloseTag) {
			p.buffer.Reset()
			p.buffer.WriteString(strings.TrimLeftFunc(strings.TrimPrefix(trimmed, lagunaThinkingCloseTag), unicode.IsSpace))
			return true, "", nil, nil
		}
		if strings.HasPrefix(lagunaThinkingCloseTag, trimmed) && !done {
			return false, "", nil, nil
		}
	}
	// Honor the first wrapper in the stream, including when a complete
	// alias and the next tool call arrive in a single delta.
	if idx := p.context.tagIndex(acc, lagunaUserOpenTag); idx != -1 && len(p.tools) > 0 && (toolIdx < 0 || idx < toolIdx) {
		before := strings.TrimRightFunc(acc[:idx], unicode.IsSpace)
		afterOpen := acc[idx+len(lagunaUserOpenTag):]
		if closeIdx := strings.Index(afterOpen, lagunaUserCloseTag); closeIdx != -1 {
			raw := afterOpen[:closeIdx]
			if call, ok := p.parseToolAlias(raw); ok {
				after := strings.TrimLeftFunc(afterOpen[closeIdx+len(lagunaUserCloseTag):], unicode.IsSpace)
				p.buffer.Reset()
				p.buffer.WriteString(after)
				return true, before, []api.ToolCall{call}, nil
			}
		} else if !done && toolIdx < 0 {
			if before != "" {
				p.buffer.Reset()
				p.buffer.WriteString(acc[len(before):])
				return true, before, nil, nil
			}
			p.pendingAlias = true
			return false, "", nil, nil
		}
	}
	if toolIdx != -1 {
		content := strings.TrimRightFunc(acc[:toolIdx], unicode.IsSpace)
		after := acc[toolIdx+len(lagunaToolCallOpenTag):]
		p.buffer.Reset()
		p.buffer.WriteString(after)
		p.state = lagunaParserStateTool
		return true, content, nil, nil
	}
	if len(p.tools) > 0 {
		if text, ok := p.beginStandaloneJSON(acc); ok {
			if !done {
				return false, text, nil, nil
			}
			tail, calls := p.finishStandaloneJSON()
			return false, text + tail, calls, nil
		}
	}
	if done {
		p.buffer.Reset()
		acc = strings.TrimRightFunc(acc, unicode.IsSpace)
		return acc != "", acc, nil, nil
	}
	overlapLen := max(overlap(acc, lagunaToolCallOpenTag), overlap(acc, lagunaUserOpenTag))
	if p.thinkingEnabled || p.thinkingSuppressed {
		overlapLen = max(overlapLen, overlap(acc, lagunaThinkingOpenTag))
	}
	if p.thinkingSuppressed {
		overlapLen = max(overlapLen, overlap(acc, lagunaThinkingCloseTag))
	}
	// Whitespace next to a partial tag belongs to the same decision as
	// the tag. Keep it until we know whether this is text or a tool.
	keep := overlapLen + trailingWhitespaceLen(acc[:len(acc)-overlapLen])
	if keep > 0 && keep < len(acc) {
		emit := acc[:len(acc)-keep]
		p.buffer.Reset()
		p.buffer.WriteString(acc[len(acc)-keep:])
		return emit != "", emit, nil, nil
	}
	if keep == 0 && acc != "" {
		p.buffer.Reset()
		return true, acc, nil, nil
	}
	return false, "", nil, nil
}

// A bare call must occupy its own final line. Wait for the drain so a closing
// brace at a chunk boundary cannot turn an example followed by prose into a call.
func (p *LagunaParser) beginStandaloneJSON(acc string) (string, bool) {
	idx := strings.IndexByte(acc, '{')
	if idx < 0 {
		return "", false
	}
	before := strings.TrimRightFunc(acc[:idx], unicode.IsSpace)
	ctx := p.context.after(before)
	if ctx.seen && !strings.ContainsAny(acc[len(before):idx], "\r\n") {
		return "", false
	}
	if ctx.fence != 0 || ctx.afterColon {
		return "", false
	}
	first := strings.TrimLeftFunc(acc[idx+1:], unicode.IsSpace)
	for _, key := range []string{`"name"`, `"arguments"`} {
		if strings.HasPrefix(first, key) || strings.HasPrefix(key, first) {
			p.pendingJSON = strings.HasPrefix(first, key)
			if before != "" {
				p.buffer.Reset()
				p.buffer.WriteString(acc[len(before):])
			}
			return before, true
		}
	}
	return "", false
}

func (p *LagunaParser) finishStandaloneJSON() (string, []api.ToolCall) {
	raw := p.buffer.String()
	p.pendingJSON = false
	p.buffer.Reset()
	call, complete, _ := p.jsonTool(raw)
	if !complete {
		return strings.TrimRightFunc(raw, unicode.IsSpace), nil
	}
	call.Function.Index = p.callIndex
	p.callIndex++
	return "", []api.ToolCall{call}
}

// Inspect only the top-level fields of a declared call. Ordinary JSON,
// including nested examples and unknown tools, stays visible as text.
func (p *LagunaParser) jsonTool(raw string) (call api.ToolCall, complete, open bool) {
	dec := json.NewDecoder(strings.NewReader(raw))
	if tok, err := dec.Token(); err != nil || tok != json.Delim('{') {
		return
	}
	var haveArgs bool
	for range 2 {
		key, err := dec.Token()
		if err != nil {
			return
		}
		switch key {
		case "name":
			var name string
			if call.Function.Name != "" || dec.Decode(&name) != nil {
				return
			}
			resolved, ok := lagunaResolveToolName(name, p.tools)
			if !ok {
				return
			}
			call.Function.Name = resolved
		case "arguments":
			if haveArgs {
				return
			}
			haveArgs = true
			rest := strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(raw[dec.InputOffset():]), ":"))
			if rest != "" && !strings.HasPrefix(rest, "{") {
				return
			}
			if err := dec.Decode(&call.Function.Arguments); err != nil {
				open = call.Function.Name != "" && (err == io.EOF || err == io.ErrUnexpectedEOF)
				return
			}
		default:
			return
		}
	}
	if call.Function.Name == "" || !haveArgs {
		return
	}
	if strings.TrimSpace(raw[dec.InputOffset():]) == "" {
		open = true
		return
	}
	end, err := dec.Token()
	complete = err == nil && end == json.Delim('}') && strings.TrimSpace(raw[dec.InputOffset():]) == ""
	return
}

// ToolCallOpen reports an interrupted call after the last non-final delta.
func (p *LagunaParser) ToolCallOpen() bool {
	if p.state == lagunaParserStateTool {
		return true
	}
	if p.state != lagunaParserStateContent || len(p.tools) == 0 {
		return false
	}
	raw := strings.TrimSpace(p.buffer.String())
	if p.pendingJSON {
		_, _, open := p.jsonTool(raw)
		return open
	}
	body, alias := strings.CutPrefix(raw, lagunaUserOpenTag)
	if !alias || strings.Contains(body, lagunaUserCloseTag) {
		return false
	}
	body = strings.TrimSpace(body)
	partial := max(overlap(body, lagunaUserCloseTag), overlap(body, lagunaArgKeyOpenTag))
	body = strings.TrimSpace(body[:len(body)-partial])
	if strings.HasPrefix(body, "{") {
		_, complete, open := p.jsonTool(body)
		return complete || open
	}
	name, ok := lagunaToolCallName(body)
	if !ok {
		return false
	}
	_, known := lagunaResolveToolName(name, p.tools)
	return known
}

func (p *LagunaParser) parseToolAlias(raw string) (api.ToolCall, bool) {
	raw = cleanLagunaToolCallRaw(raw)
	if strings.HasPrefix(raw, "{") {
		call, complete, _ := p.jsonTool(raw)
		if complete {
			call.Function.Index = p.callIndex
			p.callIndex++
		}
		return call, complete
	}
	name, ok := lagunaToolCallName(raw)
	if !ok {
		return api.ToolCall{}, false
	}
	if _, ok := lagunaResolveToolName(name, p.tools); !ok {
		return api.ToolCall{}, false
	}
	call, err := parseLagunaToolCall(raw, p.tools)
	if err != nil {
		return api.ToolCall{}, false
	}
	call.Function.Index = p.callIndex
	p.callIndex++
	return call, true
}

func lagunaResolveToolName(name string, tools []api.Tool) (string, bool) {
	for i := range tools {
		if tools[i].Function.Name == name {
			return name, true
		}
	}

	aliases := map[string]string{
		"read_file":  "read",
		"write_file": "write",
		"edit_file":  "edit",
		"web_fetch":  "webfetch",
	}
	if alias, ok := aliases[name]; ok {
		for i := range tools {
			if tools[i].Function.Name == alias {
				return alias, true
			}
		}
	}
	return name, false
}

func trimLagunaToolOpen(raw string) string {
	raw = strings.TrimLeftFunc(raw, unicode.IsSpace)
	for strings.HasPrefix(raw, lagunaToolCallOpenTag) {
		raw = strings.TrimLeftFunc(raw[len(lagunaToolCallOpenTag):], unicode.IsSpace)
	}
	return raw
}

func cleanLagunaToolCallRaw(raw string) string {
	raw = strings.TrimSpace(trimLagunaToolOpen(raw))
	raw = strings.TrimSpace(strings.TrimSuffix(raw, lagunaToolCallCloseTag))
	// Some generations repeat the same call with another opening tag.
	// A literal tag inside an argument must not truncate the payload.
	if first, next, ok := strings.Cut(raw, lagunaToolCallOpenTag); ok && strings.TrimSpace(first) == strings.TrimSpace(next) {
		return strings.TrimSpace(first)
	}
	return raw
}

func lagunaToolCallName(raw string) (string, bool) {
	raw = cleanLagunaToolCallRaw(raw)
	nameEnd := strings.Index(raw, lagunaArgKeyOpenTag)
	if nameEnd < 0 {
		nameEnd = strings.Index(raw, "{")
	}
	if nameEnd < 0 {
		nameEnd = len(raw)
	}
	name := strings.TrimSpace(raw[:nameEnd])
	return name, name != ""
}

type lagunaToolScan struct {
	json qwenJSONToolScan
	xml  valueTagScan
}

func (s *lagunaToolScan) closeIndex(raw string) int {
	// Both a JSON call and a name followed by a JSON object use the
	// same closing tag and string escaping as Qwen.
	body := trimLagunaToolOpen(raw)
	if first := strings.IndexAny(body, "{<"); first >= 0 && body[first] == '{' {
		return s.json.closeIndex(raw)
	}
	// XML-like values are unescaped, including arbitrary quotes and
	// literal tool markers. Resume after each marker already examined.
	return s.xml.closeIndex(raw, lagunaArgValueOpenTag, lagunaArgValueCloseTag, lagunaToolCallCloseTag)
}

func (p *LagunaParser) consumeTool(done bool) (bool, api.ToolCall, error) {
	raw := p.buffer.String()
	idx := p.toolScan.closeIndex(raw)
	if idx < 0 && !done {
		return false, api.ToolCall{}, nil
	}
	p.buffer.Reset()
	p.toolScan = lagunaToolScan{}
	p.state = lagunaParserStateContent
	if idx >= 0 {
		p.buffer.WriteString(strings.TrimLeftFunc(raw[idx+len(lagunaToolCallCloseTag):], unicode.IsSpace))
		raw = raw[:idx]
	}
	call, err := parseLagunaToolCall(raw, p.tools)
	if err != nil {
		return false, api.ToolCall{}, err
	}
	call.Function.Index = p.callIndex
	p.callIndex++
	return true, call, nil
}

// Consume exactly one key/value pair. Skipping unrecognized text could
// execute a different call with a missing or overwritten argument.
func nextLagunaArgument(raw string) (key, value, rest string, ok bool) {
	raw, ok = strings.CutPrefix(raw, lagunaArgKeyOpenTag)
	if !ok {
		return
	}
	key, raw, ok = strings.Cut(raw, lagunaArgKeyCloseTag)
	key = strings.TrimSpace(key)
	if !ok || key == "" || strings.ContainsAny(key, "<>") {
		return "", "", "", false
	}
	raw, ok = strings.CutPrefix(strings.TrimLeftFunc(raw, unicode.IsSpace), lagunaArgValueOpenTag)
	if !ok {
		return
	}
	value, rest, ok = strings.Cut(raw, lagunaArgValueCloseTag)
	if !ok || strings.Contains(value, lagunaArgKeyOpenTag) ||
		strings.Contains(value, lagunaArgKeyCloseTag) || strings.Contains(value, lagunaArgValueOpenTag) {
		return "", "", "", false
	}
	return key, value, strings.TrimLeftFunc(rest, unicode.IsSpace), true
}

func parseLagunaToolCall(raw string, tools []api.Tool) (api.ToolCall, error) {
	raw = cleanLagunaToolCallRaw(raw)
	if strings.HasPrefix(raw, "{") {
		var parsed struct {
			Name      string                        `json:"name"`
			Arguments api.ToolCallFunctionArguments `json:"arguments"`
		}
		if err := json.Unmarshal([]byte(raw), &parsed); err != nil {
			return api.ToolCall{}, fmt.Errorf("failed to parse Laguna JSON tool call: %w", err)
		}
		if strings.TrimSpace(parsed.Name) == "" {
			return api.ToolCall{}, fmt.Errorf("empty Laguna tool call name")
		}
		if name, ok := lagunaResolveToolName(parsed.Name, tools); ok {
			parsed.Name = name
		}
		return api.ToolCall{
			Function: api.ToolCallFunction{
				Name:      parsed.Name,
				Arguments: parsed.Arguments,
			},
		}, nil
	}

	nameEnd := strings.IndexAny(raw, "{<")
	name := raw
	argsText := ""
	if nameEnd >= 0 {
		name = raw[:nameEnd]
		argsText = raw[nameEnd:]
	}
	name = strings.TrimSpace(name)
	if name == "" {
		return api.ToolCall{}, fmt.Errorf("empty Laguna tool call name")
	}
	if resolved, ok := lagunaResolveToolName(name, tools); ok {
		name = resolved
	}

	var matchedTool *api.Tool
	for i := range tools {
		if tools[i].Function.Name == name {
			matchedTool = &tools[i]
			break
		}
	}

	call := api.ToolCall{
		Function: api.ToolCallFunction{
			Name:      name,
			Arguments: api.NewToolCallFunctionArguments(),
		},
	}
	if strings.HasPrefix(strings.TrimSpace(argsText), "{") {
		if err := json.Unmarshal([]byte(strings.TrimSpace(argsText)), &call.Function.Arguments); err != nil {
			return api.ToolCall{}, fmt.Errorf("failed to parse Laguna JSON tool call arguments: %w", err)
		}
		return call, nil
	}
	for argsText != "" {
		key, value, rest, ok := nextLagunaArgument(argsText)
		if !ok {
			return api.ToolCall{}, fmt.Errorf("invalid Laguna tool argument pair")
		}
		if _, exists := call.Function.Arguments.Get(key); exists {
			return api.ToolCall{}, fmt.Errorf("duplicate Laguna tool argument")
		}
		argsText = rest
		var paramType api.PropertyType
		if matchedTool != nil && matchedTool.Function.Parameters.Properties != nil {
			if prop, ok := matchedTool.Function.Parameters.Properties.Get(key); ok {
				if len(prop.AnyOf) > 0 {
					for _, anyOfProp := range prop.AnyOf {
						paramType = append(paramType, anyOfProp.Type...)
					}
				} else {
					paramType = prop.Type
				}
			}
		}
		call.Function.Arguments.Set(key, parseValue(value, paramType))
	}
	return call, nil
}
