package parsers

import (
	"fmt"
	"log/slog"
	"strings"

	"github.com/ollama/ollama/api"
)

const (
	glimmerStartTag      = "<|start|>"
	glimmerMessageTag    = "<|message|>"
	glimmerEndMessageTag = "<|eom|>"
	glimmerEndTurnTag    = "<|eot|>"

	glimmerAssistantHeaderPrefix = glimmerStartTag + "assistant"

	glimmerATEMCallsOpen   = "<atem:function_calls>"
	glimmerATEMCallsClose  = "</atem:function_calls>"
	glimmerATEMInvokeOpen  = `<atem:invoke name="`
	glimmerATEMInvokeClose = "</atem:invoke>"
	glimmerATEMParamOpen   = `<atem:parameter name="`
	glimmerATEMParamClose  = "</atem:parameter>"
)

type glimmerParserState int

const (
	glimmerParserHeader glimmerParserState = iota
	glimmerParserContent
	glimmerParserThinking
	glimmerParserTool
)

type GlimmerParser struct {
	utf8Tail     streamUTF8Tail
	state        glimmerParserState
	buffer       strings.Builder
	waitTag      string
	toolScan     valueTagScan
	recipient    string
	tools        map[string]api.Tool
	callIndex    int
	emitThinking bool

	// contentStreamed records whether any of the current message's body has
	// already been emitted as content. The fumbled-recipient tool-call
	// fallback only applies while nothing has streamed, so a message either
	// becomes a tool call or streams as content — never half of each.
	contentStreamed bool
}

func (p *GlimmerParser) HasToolSupport() bool     { return true }
func (p *GlimmerParser) HasThinkingSupport() bool { return true }

// The model opens the message to the user, with or without naming the
// recipient, before any content; its self message may end implicitly, so
// the header alone marks the boundary.
func (p *GlimmerParser) ThinkingClose() []string {
	if p.emitThinking {
		return []string{
			glimmerStartTag + "assistant to=user" + glimmerMessageTag,
			glimmerStartTag + "assistant" + glimmerMessageTag,
		}
	}
	return nil
}

func (p *GlimmerParser) PreservedTokens() []string {
	return []string{glimmerStartTag, glimmerMessageTag, glimmerEndMessageTag, glimmerEndTurnTag}
}

func (p *GlimmerParser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.utf8Tail = ""
	p.state = glimmerParserHeader
	p.buffer.Reset()
	p.waitTag = ""
	p.toolScan = valueTagScan{}
	p.recipient = ""
	p.tools = glimmerToolsByName(tools)
	p.callIndex = 0
	p.emitThinking = thinkValue == nil || thinkValue.Bool()
	p.contentStreamed = false
	return tools
}

func (p *GlimmerParser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	s = p.utf8Tail.complete(s, done)
	// Channel markers begin with "<|". Only a trailing '<' could still
	// become one across deltas. holdContent separately guards the ATEM
	// fallback at the beginning of a message.
	if !done && p.buffer.Len() == 0 && s != "" && !strings.HasSuffix(s, "<") && !strings.Contains(s, "<|") {
		switch p.state {
		case glimmerParserContent:
			if !p.holdContent(s) {
				p.contentStreamed = true
				return s, "", nil, nil
			}
		case glimmerParserThinking:
			if p.emitThinking {
				return "", s, nil, nil
			}
			return "", "", nil, nil
		}
	}

	// A held tool call can span thousands of deltas. Search just the new
	// bytes plus the split-tag overlap until the wrapper closes.
	if appendToolDelta(&p.buffer, s, !done && p.waitTag != "", p.waitTag) {
		return "", "", nil, nil
	}
	p.waitTag = ""
	var contentSB, thinkingSB strings.Builder
	remaining := p.buffer.String()

	for {
		if p.state == glimmerParserHeader {
			progress, fallback := p.consumeHeader(&remaining, done)
			contentSB.WriteString(fallback)
			if !progress {
				break
			}
			continue
		}

		progress, body, complete := p.consumeBody(&remaining, done)
		switch p.state {
		case glimmerParserContent:
			if call, ok := p.contentToolCallFallback(body, complete); ok {
				calls = append(calls, call)
			} else if body != "" {
				contentSB.WriteString(body)
				p.contentStreamed = true
			}
		case glimmerParserThinking:
			if p.emitThinking {
				thinkingSB.WriteString(body)
			}
		case glimmerParserTool:
			if complete {
				call, parseErr := p.parseToolCall(body)
				if parseErr != nil {
					p.toolScan = valueTagScan{}
					keepParserSuffix(&p.buffer, remaining)
					return contentSB.String(), thinkingSB.String(), calls, parseErr
				}
				calls = append(calls, call)
			}
		}
		if complete {
			p.state = glimmerParserHeader
			p.toolScan = valueTagScan{}
			p.recipient = ""
			p.contentStreamed = false
		}
		if !progress {
			break
		}
	}

	keepParserSuffix(&p.buffer, remaining)
	return contentSB.String(), thinkingSB.String(), calls, nil
}

func (p *GlimmerParser) consumeHeader(remaining *string, done bool) (progress bool, fallback string) {
	acc := *remaining
	if strings.HasPrefix(acc, glimmerAssistantHeaderPrefix) {
		acc = acc[len(glimmerAssistantHeaderPrefix):]
		*remaining = acc
	} else if strings.HasPrefix(glimmerAssistantHeaderPrefix, acc) && strings.HasPrefix(acc, "<") && !done {
		return false, ""
	}

	idx := strings.Index(acc, glimmerMessageTag)
	if idx < 0 {
		if !done {
			p.waitTag = glimmerMessageTag
			return false, ""
		}
		*remaining = ""
		return acc != "", acc
	}

	header := strings.TrimSpace(acc[:idx])
	*remaining = acc[idx+len(glimmerMessageTag):]
	p.recipient = strings.TrimSpace(strings.TrimPrefix(header, "to="))
	p.setStateForRecipient()
	return true, ""
}

func (p *GlimmerParser) setStateForRecipient() {
	_, isTool := glimmerResolveToolName(p.tools, p.recipient)
	switch {
	case p.recipient == "self":
		p.state = glimmerParserThinking
	case isTool:
		p.state = glimmerParserTool
	default:
		p.state = glimmerParserContent
	}
}

func (p *GlimmerParser) consumeBody(remaining *string, done bool) (progress bool, body string, complete bool) {
	acc := *remaining
	hold := p.state == glimmerParserTool || p.holdContent(acc)
	controlStart := 0
	if hold {
		if close := p.toolScan.closeIndex(acc, glimmerATEMParamOpen, glimmerATEMParamClose, glimmerATEMCallsClose); close >= 0 {
			controlStart = close + len(glimmerATEMCallsClose)
		} else {
			if !done {
				// A partial opening tag in ordinary content may still turn
				// into plain text. Wait for a close only after a full open.
				if p.state == glimmerParserTool || strings.HasPrefix(strings.TrimLeft(acc, " \t\r\n"), glimmerATEMCallsOpen) {
					p.waitTag = glimmerATEMCallsClose
				}
				return false, "", false
			}
			controlStart = len(acc)
		}
	}

	idx, markerLen, pending := p.bodyBoundary(acc, controlStart, done)
	if idx >= 0 && !pending {
		*remaining = acc[idx+markerLen:]
		return true, acc[:idx], true
	}
	if done {
		*remaining = ""
		return acc != "" || p.state == glimmerParserTool, acc, true
	}
	if hold {
		// The wrapper is complete. Resume at its end while waiting for the
		// message boundary, including when the token budget runs out.
		p.toolScan.offset = controlStart - len(glimmerATEMCallsClose)
		return false, "", false
	}
	if pending {
		body = acc[:idx]
		*remaining = acc[idx:]
		return body != "", body, false
	}

	keep := 0
	for _, marker := range []string{glimmerEndMessageTag, glimmerEndTurnTag} {
		keep = max(keep, overlap(acc, marker))
	}
	if len(acc) == keep {
		return false, "", false
	}
	body = acc[:len(acc)-keep]
	*remaining = acc[len(acc)-keep:]
	return body != "", body, false
}

// Find the first explicit terminator or implicit assistant header in one
// pass, without scanning subsequent messages for the other possible markers.
// An implicit header belongs to the next message and consumes zero bytes.
func (p *GlimmerParser) bodyBoundary(s string, start int, done bool) (idx, markerLen int, pending bool) {
	for search := start; search < len(s); {
		i := strings.Index(s[search:], "<|")
		if i < 0 {
			break
		}
		i += search
		switch {
		case strings.HasPrefix(s[i:], glimmerEndMessageTag):
			return i, len(glimmerEndMessageTag), false
		case strings.HasPrefix(s[i:], glimmerEndTurnTag):
			return i, len(glimmerEndTurnTag), false
		case strings.HasPrefix(s[i:], glimmerStartTag):
			switch p.assistantHeaderStatus(s[i:], done) {
			case glimmerHeaderValid:
				return i, 0, false
			case glimmerHeaderPending:
				return i, 0, true
			}
		}
		search = i + len("<|")
	}

	if !done {
		if keep := overlap(s[start:], glimmerAssistantHeaderPrefix); keep > 0 {
			return len(s) - keep, 0, true
		}
	}
	return -1, 0, false
}

type glimmerHeaderStatus int

const (
	glimmerHeaderInvalid glimmerHeaderStatus = iota
	glimmerHeaderPending
	glimmerHeaderValid
)

func (p *GlimmerParser) assistantHeaderStatus(s string, done bool) glimmerHeaderStatus {
	if len(s) < len(glimmerAssistantHeaderPrefix) {
		if !done && strings.HasPrefix(glimmerAssistantHeaderPrefix, s) {
			return glimmerHeaderPending
		}
		return glimmerHeaderInvalid
	}
	if !strings.HasPrefix(s, glimmerAssistantHeaderPrefix) {
		return glimmerHeaderInvalid
	}

	rest := s[len(glimmerAssistantHeaderPrefix):]
	if strings.HasPrefix(rest, glimmerMessageTag) {
		return glimmerHeaderValid
	}
	if !done && strings.HasPrefix(glimmerMessageTag, rest) {
		return glimmerHeaderPending
	}
	if rest == "" {
		if done {
			return glimmerHeaderInvalid
		}
		return glimmerHeaderPending
	}

	const recipientPrefix = " to="
	if len(rest) < len(recipientPrefix) {
		if !done && strings.HasPrefix(recipientPrefix, rest) {
			return glimmerHeaderPending
		}
		return glimmerHeaderInvalid
	}
	if !strings.HasPrefix(rest, recipientPrefix) {
		return glimmerHeaderInvalid
	}

	recipientAndAfter := rest[len(recipientPrefix):]
	messageIdx := strings.Index(recipientAndAfter, glimmerMessageTag)
	if messageIdx >= 0 {
		if p.validAssistantRecipient(recipientAndAfter[:messageIdx]) {
			return glimmerHeaderValid
		}
		return glimmerHeaderInvalid
	}
	if done {
		return glimmerHeaderInvalid
	}
	if recipientAndAfter == "" {
		return glimmerHeaderPending
	}
	if strings.ContainsAny(recipientAndAfter, " \t\r\n") {
		return glimmerHeaderInvalid
	}
	if lt := strings.IndexByte(recipientAndAfter, '<'); lt >= 0 {
		if strings.HasPrefix(glimmerMessageTag, recipientAndAfter[lt:]) {
			return glimmerHeaderPending
		}
		return glimmerHeaderInvalid
	}
	return glimmerHeaderPending
}

func (p *GlimmerParser) validAssistantRecipient(recipient string) bool {
	_, tool := glimmerResolveToolName(p.tools, recipient)
	return recipient == "self" || recipient == "user" || tool
}

// holdContent reports whether the content accumulated so far may be a fumbled
// tool call: a message that opens with the ATEM wrapper despite a non-tool
// recipient (the model sometimes omits the recipient, addresses the namespace
// or the user, or names the wrapper element itself). Such content is withheld
// from streaming until the message completes, so contentToolCallFallback can
// decide whether it is a tool call or ordinary content. Anything else streams
// immediately.
func (p *GlimmerParser) holdContent(acc string) bool {
	if p.state != glimmerParserContent || p.contentStreamed || len(p.tools) == 0 {
		return false
	}
	trimmed := strings.TrimLeft(acc, " \t\r\n")
	return strings.HasPrefix(glimmerATEMCallsOpen, trimmed) || strings.HasPrefix(trimmed, glimmerATEMCallsOpen)
}

// contentToolCallFallback recovers a tool call from a content-position message
// whose complete body is solely a well-formed ATEM block invoking a declared
// tool. The recipient header is authoritative when it names a tool; this
// fallback exists for the fumbled headers holdContent describes, where
// streaming the raw XML at the client is never the right answer. The function
// name is read from the invoke element, not the header.
func (p *GlimmerParser) contentToolCallFallback(body string, complete bool) (api.ToolCall, bool) {
	if !complete || p.contentStreamed || len(p.tools) == 0 {
		return api.ToolCall{}, false
	}
	trimmed := strings.TrimSpace(body)
	if !strings.HasPrefix(trimmed, glimmerATEMCallsOpen) || !strings.HasSuffix(trimmed, glimmerATEMCallsClose) {
		return api.ToolCall{}, false
	}
	resolved, ok := glimmerResolveToolName(p.tools, glimmerATEMInvokeName(trimmed))
	if !ok {
		return api.ToolCall{}, false
	}
	tool := p.tools[resolved]
	if _, args, err := parseGlimmerATEM(trimmed, tool); err == nil {
		return p.newToolCall(resolved, args), true
	}
	return api.ToolCall{}, false
}

// glimmerATEMInvokeName extracts the invoke element's function name from a body
// already known to carry the ATEM wrapper, or "" when the invoke is malformed.
func glimmerATEMInvokeName(body string) string {
	inner := strings.TrimSpace(body[len(glimmerATEMCallsOpen) : len(body)-len(glimmerATEMCallsClose)])
	if !strings.HasPrefix(inner, glimmerATEMInvokeOpen) {
		return ""
	}
	name, _, ok := glimmerCutInvokeName(inner[len(glimmerATEMInvokeOpen):])
	if !ok {
		return ""
	}
	return name
}

// glimmerCutInvokeName splits an ATEM invoke element's name attribute from
// the text after its `">` terminator, recovering the <|message|> boundary
// tokens the model occasionally fumbles into the name region — echoing the
// header form `to=read<|message|>`. Observed shapes: the tag inside a
// terminated name (`name="read<|message|>">`) and the tag in place of the
// terminator itself (`name="read<|message|><atem:parameter ...`). Function
// names are identifiers, so a boundary token before the terminator is never
// legitimate; parameter values are unaffected because they only appear
// after the terminator.
func glimmerCutInvokeName(s string) (name, rest string, ok bool) {
	var b strings.Builder
	rest = s
	fumbled := false
	for {
		termIdx := strings.Index(rest, `">`)
		tagIdx := strings.Index(rest, glimmerMessageTag)
		if tagIdx >= 0 && (termIdx < 0 || tagIdx < termIdx) {
			// Boundary token before the terminator: drop it and keep
			// scanning. If the parameter list begins immediately after,
			// the token replaced the terminator and the name is complete.
			fumbled = true
			b.WriteString(rest[:tagIdx])
			rest = rest[tagIdx+len(glimmerMessageTag):]
			if strings.HasPrefix(rest, glimmerATEMParamOpen) {
				break
			}
			continue
		}
		if termIdx < 0 {
			return "", "", false
		}
		b.WriteString(rest[:termIdx])
		rest = rest[termIdx+2:]
		break
	}
	if fumbled {
		slog.Warn("glimmer parser recovered stray message boundary token in ATEM invoke name", "name", b.String())
	}
	return b.String(), rest, true
}

func (p *GlimmerParser) parseToolCall(body string) (api.ToolCall, error) {
	if p.recipient == "" {
		return api.ToolCall{}, fmt.Errorf("empty Glimmer function name")
	}

	recipient, ok := glimmerResolveToolName(p.tools, p.recipient)
	if !ok {
		return api.ToolCall{}, fmt.Errorf("undeclared Glimmer function %q", p.recipient)
	}
	tool := p.tools[recipient]

	name, args, err := parseGlimmerATEM(body, tool)
	if err != nil {
		return api.ToolCall{}, fmt.Errorf("parse Glimmer call to %s: %w", p.recipient, err)
	}
	if resolved, ok := glimmerResolveToolName(p.tools, name); !ok || resolved != recipient {
		return api.ToolCall{}, fmt.Errorf("Glimmer recipient %q does not match ATEM invoke %q", p.recipient, name)
	}
	return p.newToolCall(recipient, args), nil
}

// glimmerResolveToolName resolves a recipient or ATEM invoke name to a declared
// tool name. Exact matches win. The chat template derives a namespace from
// the first dot-component of each declared tool name and advertises
// recipients "<ns>.*" to the model, so an undotted tool `read` is
// legitimately addressable as `read.read`; resolve `ns.fn` to the declared
// `fn` when ns is fn's own derived namespace.
func glimmerResolveToolName(tools map[string]api.Tool, name string) (string, bool) {
	if tools[name].Function.Name != "" {
		return name, true
	}
	if ns, fn, ok := strings.Cut(name, "."); ok {
		if tools[fn].Function.Name != "" {
			fnNS, _, _ := strings.Cut(fn, ".")
			if ns == fnNS {
				return fn, true
			}
		}
	}
	return name, false
}

func glimmerToolsByName(tools []api.Tool) map[string]api.Tool {
	if len(tools) == 0 {
		return nil
	}

	byName := make(map[string]api.Tool, len(tools))
	for _, tool := range tools {
		name := strings.TrimSpace(tool.Function.Name)
		if name == "" {
			continue
		}
		byName[name] = tool
	}
	return byName
}

func parseGlimmerATEM(body string, tool api.Tool) (string, api.ToolCallFunctionArguments, error) {
	body = strings.TrimSpace(body)
	if !strings.HasPrefix(body, glimmerATEMCallsOpen) || !strings.HasSuffix(body, glimmerATEMCallsClose) {
		return "", api.ToolCallFunctionArguments{}, fmt.Errorf("missing ATEM function_calls wrapper")
	}

	invoke := strings.TrimSpace(body[len(glimmerATEMCallsOpen) : len(body)-len(glimmerATEMCallsClose)])
	if !strings.HasPrefix(invoke, glimmerATEMInvokeOpen) || !strings.HasSuffix(invoke, glimmerATEMInvokeClose) {
		return "", api.ToolCallFunctionArguments{}, fmt.Errorf("missing ATEM invoke wrapper")
	}
	invoke = invoke[len(glimmerATEMInvokeOpen):]
	name, rest, ok := glimmerCutInvokeName(invoke)
	if !ok || len(rest) < len(glimmerATEMInvokeClose) {
		return "", api.ToolCallFunctionArguments{}, fmt.Errorf("malformed ATEM invoke name")
	}
	// Permit indentation and CRLF between parameters, preserving the
	// contents of each value verbatim.
	params := strings.TrimSpace(rest[:len(rest)-len(glimmerATEMInvokeClose)])

	args := api.NewToolCallFunctionArguments()
	for params != "" {
		if !strings.HasPrefix(params, glimmerATEMParamOpen) {
			return "", api.ToolCallFunctionArguments{}, fmt.Errorf("malformed ATEM parameter")
		}
		params = params[len(glimmerATEMParamOpen):]
		paramNameEnd := strings.Index(params, `">`)
		if paramNameEnd < 0 {
			return "", api.ToolCallFunctionArguments{}, fmt.Errorf("malformed ATEM parameter name")
		}
		paramName := params[:paramNameEnd]
		if strings.TrimSpace(paramName) == "" || strings.ContainsAny(paramName, `<>"`) {
			return "", api.ToolCallFunctionArguments{}, fmt.Errorf("malformed ATEM parameter name")
		}
		if _, exists := args.Get(paramName); exists {
			return "", api.ToolCallFunctionArguments{}, fmt.Errorf("duplicate ATEM parameter %q", paramName)
		}
		params = params[paramNameEnd+2:]
		valueEnd := strings.Index(params, glimmerATEMParamClose)
		if valueEnd < 0 {
			return "", api.ToolCallFunctionArguments{}, fmt.Errorf("unterminated ATEM parameter %q", paramName)
		}
		value := params[:valueEnd]
		params = params[valueEnd+len(glimmerATEMParamClose):]
		params = strings.TrimLeft(params, " \t\r\n")

		var paramType api.PropertyType
		if tool.Function.Parameters.Properties != nil {
			if property, ok := tool.Function.Parameters.Properties.Get(paramName); ok {
				if len(property.AnyOf) > 0 {
					for _, option := range property.AnyOf {
						paramType = append(paramType, option.Type...)
					}
				} else {
					paramType = property.Type
				}
			}
		}
		args.Set(paramName, parseTypedToolValue(value, paramType))
	}

	return name, args, nil
}

func (p *GlimmerParser) newToolCall(name string, args api.ToolCallFunctionArguments) api.ToolCall {
	call := api.ToolCall{Function: api.ToolCallFunction{
		Name:      name,
		Arguments: args,
		Index:     p.callIndex,
	}}
	p.callIndex++
	return call
}
