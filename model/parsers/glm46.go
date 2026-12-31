package parsers

import (
	"context"
	"encoding/xml"
	"fmt"
	"log/slog"
	"strings"
	"unicode"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/logutil"
)

type glm46ParserState int

const (
	glm46ParserState_LookingForThinkingOpen glm46ParserState = iota
	glm46ParserState_ThinkingStartedEatingWhitespace
	glm46ParserState_CollectingThinking
	glm46ParserState_EatingContentWhitespace
	glm46ParserState_CollectingContent
	glm46ParserState_ToolStartedEatingWhitespace
	glm46ParserState_CollectingToolContent
)

const (
	glm46ThinkingOpenTag  = "<think>"
	glm46ThinkingCloseTag = "</think>"
	glm46ToolOpenTag      = "<tool_call>"
	glm46ToolCloseTag     = "</tool_call>"
	glm46ArgKeyOpenTag    = "<arg_key>"
	glm46ArgKeyCloseTag   = "</arg_key>"
	glm46ArgValueOpenTag  = "<arg_value>"
	glm46ArgValueCloseTag = "</arg_value>"
)

type GLM46Parser struct {
	utf8Tail        streamUTF8Tail
	state           glm46ParserState
	buffer          strings.Builder
	toolScan        valueTagScan
	tools           []api.Tool
	callIndex       int
	thinkingEnabled bool
}

func (p *GLM46Parser) HasToolSupport() bool {
	return true
}

func (p *GLM46Parser) HasThinkingSupport() bool {
	return true
}

func (p *GLM46Parser) ThinkingClose() []string {
	if p.thinkingEnabled {
		return []string{glm46ThinkingCloseTag}
	}
	return nil
}

func (p *GLM46Parser) PreservedTokens() []string {
	return []string{
		glm46ThinkingOpenTag,
		glm46ThinkingCloseTag,
		glm46ToolOpenTag,
		glm46ToolCloseTag,
		glm46ArgKeyOpenTag,
		glm46ArgKeyCloseTag,
		glm46ArgValueOpenTag,
		glm46ArgValueCloseTag,
	}
}

func (p *GLM46Parser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.utf8Tail = ""
	p.buffer.Reset()
	p.toolScan = valueTagScan{}
	p.state = glm46ParserState_LookingForThinkingOpen
	p.tools = tools
	p.callIndex = 0
	p.thinkingEnabled = thinkValue == nil || thinkValue.Bool()
	return tools
}

type glm46Event interface {
	isGLM46Event()
}

type glm46EventContent struct {
	content string
}

func (glm46EventContent) isGLM46Event() {}

type glm46EventRawToolCall struct {
	raw string
	// A call with an inferred outer close has already passed strict decoding.
	parsed *GLMToolCallXML
}

func (glm46EventRawToolCall) isGLM46Event() {}

type glm46EventThinkingContent struct {
	content string
}

func (glm46EventThinkingContent) isGLM46Event() {}

func (p *GLM46Parser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	s = p.utf8Tail.complete(s, done)
	if p.state == glm46ParserState_CollectingThinking || p.state == glm46ParserState_CollectingContent {
		tag := glm46ToolOpenTag
		if p.state == glm46ParserState_CollectingThinking {
			tag = glm46ThinkingCloseTag
		}
		if text, ok := splitQwenTextDelta(&p.buffer, s, done, tag); ok {
			if p.state == glm46ParserState_CollectingThinking {
				return "", text, nil, nil
			}
			return text, "", nil, nil
		}
	}
	if appendToolDelta(&p.buffer, s, !done && p.state == glm46ParserState_CollectingToolContent, glm46ToolCloseTag) {
		return "", "", nil, nil
	}
	events := p.parseEvents()

	if done && (p.state == glm46ParserState_ToolStartedEatingWhitespace || p.state == glm46ParserState_CollectingToolContent) {
		event, err := p.finalizeToolCall()
		if err != nil {
			return "", "", nil, fmt.Errorf("incomplete GLM tool call: %v", err)
		}
		events = append(events, event)
	}
	if done && p.buffer.Len() > 0 {
		// A partial delimiter or spaces held for a possible control token
		// are ordinary output once no more bytes can follow.
		switch p.state {
		case glm46ParserState_LookingForThinkingOpen, glm46ParserState_CollectingContent:
			events = append(events, glm46EventContent{content: p.buffer.String()})
		case glm46ParserState_CollectingThinking:
			events = append(events, glm46EventThinkingContent{content: p.buffer.String()})
		}
		p.buffer.Reset()
	}

	var toolCalls []api.ToolCall
	var contentSb strings.Builder
	var thinkingSb strings.Builder

	for _, event := range events {
		switch event := event.(type) {
		case glm46EventRawToolCall:
			toolCall, err := parseGLM46ToolCall(event, p.tools)
			if err != nil {
				slog.Warn("glm-4.6 tool call parsing failed", "error", err)
				return "", "", nil, err
			}
			toolCall.Function.Index = p.callIndex
			p.callIndex++
			toolCalls = append(toolCalls, toolCall)
		case glm46EventThinkingContent:
			thinkingSb.WriteString(event.content)
		case glm46EventContent:
			// TODO(drifkin): if the same turn contains multiple interleaved content
			// events, we naively append them together here.
			contentSb.WriteString(event.content)
		}
	}

	return contentSb.String(), thinkingSb.String(), toolCalls, nil
}

func (p *GLM46Parser) finalizeToolCall() (glm46EventRawToolCall, error) {
	raw := p.buffer.String()
	scan := p.toolScan
	p.toolScan = valueTagScan{}
	// Preserve the existing repair for a missing final </arg_value>
	// only if the turn ends normally immediately after </tool_call>.
	// A token-limit stop checks ToolCallOpen before reaching this drain.
	if scan.inValue && scan.offset == len(strings.TrimRightFunc(raw, unicode.IsSpace)) {
		if glm46CrossesCallBoundary(raw) {
			return glm46EventRawToolCall{}, fmt.Errorf("ambiguous GLM tool calls in an unclosed argument")
		}
		raw = strings.TrimRightFunc(raw[:scan.offset-len(glm46ToolCloseTag)], unicode.IsSpace) + glm46ArgValueCloseTag
	} else if overlapLen := overlap(raw, glm46ToolCloseTag); overlapLen > 0 {
		raw = strings.TrimRightFunc(raw[:len(raw)-overlapLen], unicode.IsSpace)
	}

	parsed, err := decodeGLM46ToolCall(raw, false)
	if err != nil {
		return glm46EventRawToolCall{}, err
	}
	if err := validateFinalGLM46ToolCall(parsed, p.tools); err != nil {
		return glm46EventRawToolCall{}, err
	}

	p.buffer.Reset()
	p.state = glm46ParserState_CollectingContent
	return glm46EventRawToolCall{parsed: &parsed}, nil
}

// validateFinalGLM46ToolCall is intentionally stricter than normal GLM parsing.
// An inferred closing tag must never turn a partial set of required
// arguments into a mutating tool call.
func validateFinalGLM46ToolCall(parsed GLMToolCallXML, tools []api.Tool) error {
	functionName := strings.TrimSpace(parsed.Content)
	if functionName == "" {
		return fmt.Errorf("empty function name")
	}
	if len(parsed.Keys) != len(parsed.Values) {
		return fmt.Errorf("mismatched arg_key and arg_value counts: %d keys, %d values", len(parsed.Keys), len(parsed.Values))
	}

	var declaredTool *api.Tool
	for i := range tools {
		if tools[i].Function.Name == functionName {
			declaredTool = &tools[i]
			break
		}
	}
	if declaredTool == nil {
		return fmt.Errorf("tool %q is not declared", functionName)
	}

	seen := make(map[string]struct{}, len(parsed.Keys))
	for _, rawKey := range parsed.Keys {
		key := strings.TrimSpace(rawKey)
		if key == "" {
			return fmt.Errorf("empty argument name")
		}
		seen[key] = struct{}{}
	}

	for _, required := range declaredTool.Function.Parameters.Required {
		if _, ok := seen[required]; !ok {
			return fmt.Errorf("required argument %q is missing for tool %q", required, functionName)
		}
	}
	return nil
}

func (p *GLM46Parser) parseEvents() []glm46Event {
	var all []glm46Event
	// Walk each tag in place. A batch of tool calls otherwise copies the
	// entire unconsumed suffix twice for each call.
	remaining := p.buffer.String()
parse:
	for remaining != "" {
		switch p.state {
		case glm46ParserState_LookingForThinkingOpen:
			trimmed := strings.TrimLeftFunc(remaining, unicode.IsSpace)
			if after, ok := strings.CutPrefix(trimmed, glm46ThinkingOpenTag); ok {
				remaining = after
				p.state = glm46ParserState_ThinkingStartedEatingWhitespace
			} else if strings.HasPrefix(glm46ThinkingOpenTag, trimmed) {
				break parse
			} else {
				// Without an opening tag the leading spaces belong to content.
				p.state = glm46ParserState_CollectingContent
			}

		case glm46ParserState_ThinkingStartedEatingWhitespace, glm46ParserState_EatingContentWhitespace, glm46ParserState_ToolStartedEatingWhitespace:
			remaining = strings.TrimLeftFunc(remaining, unicode.IsSpace)
			if remaining == "" {
				break parse
			}
			switch p.state {
			case glm46ParserState_ThinkingStartedEatingWhitespace:
				p.state = glm46ParserState_CollectingThinking
			case glm46ParserState_EatingContentWhitespace:
				p.state = glm46ParserState_CollectingContent
			case glm46ParserState_ToolStartedEatingWhitespace:
				p.state = glm46ParserState_CollectingToolContent
			}

		case glm46ParserState_CollectingThinking, glm46ParserState_CollectingContent:
			tag, next := glm46ToolOpenTag, glm46ParserState_ToolStartedEatingWhitespace
			if p.state == glm46ParserState_CollectingThinking {
				tag, next = glm46ThinkingCloseTag, glm46ParserState_EatingContentWhitespace
			}
			before, after, found := strings.Cut(remaining, tag)
			if !found {
				// Keep a partial delimiter and any spaces immediately before it.
				end := len(remaining) - overlap(remaining, tag)
				before = remaining[:end]
			}
			text := strings.TrimRightFunc(before, unicode.IsSpace)
			if text != "" {
				if p.state == glm46ParserState_CollectingThinking {
					all = append(all, glm46EventThinkingContent{content: text})
				} else {
					all = append(all, glm46EventContent{content: text})
				}
			}
			if !found {
				remaining = remaining[len(text):]
				break parse
			}
			remaining = after
			p.state = next

		case glm46ParserState_CollectingToolContent:
			idx := p.toolScan.closeIndex(remaining, glm46ArgValueOpenTag, glm46ArgValueCloseTag, glm46ToolCloseTag)
			if idx < 0 {
				break parse
			}
			toolContent := strings.TrimRightFunc(remaining[:idx], unicode.IsSpace)
			if toolContent == "" {
				slog.Warn("glm46 tool call closing tag found but no content before it")
			}
			all = append(all, glm46EventRawToolCall{raw: toolContent})
			remaining = remaining[idx+len(glm46ToolCloseTag):]
			p.toolScan = valueTagScan{}
			p.state = glm46ParserState_EatingContentWhitespace

		default:
			panic("unreachable")
		}
	}
	keepParserSuffix(&p.buffer, remaining)
	if len(all) > 0 {
		slog.Log(context.TODO(), logutil.LevelTrace, "glm-4.6 events parsed", "events", all, "state", p.state, "buffer", p.buffer.String())
	}
	return all
}

// GLMToolCallXML represents the structure of a GLM-4.6 tool call for XML parsing
type GLMToolCallXML struct {
	XMLName xml.Name `xml:"tool_call"`
	Content string   `xml:",chardata"` // Function name (text nodes between tags)
	Keys    []string `xml:"arg_key"`   // All arg_key elements in document order
	Values  []string `xml:"arg_value"` // All arg_value elements in document order
}

// escapeGLM46Content escapes XML entities in text content while preserving arg_key/arg_value tags
func escapeGLM46Content(s string) string {
	var result strings.Builder
	inTag := false

	for i := range len(s) {
		ch := s[i]

		if ch == '<' {
			// Check if this is a known tag
			if strings.HasPrefix(s[i:], glm46ArgKeyOpenTag) ||
				strings.HasPrefix(s[i:], glm46ArgKeyCloseTag) ||
				strings.HasPrefix(s[i:], glm46ArgValueOpenTag) ||
				strings.HasPrefix(s[i:], glm46ArgValueCloseTag) {
				inTag = true
			}
		}

		if inTag {
			result.WriteByte(ch)
			if ch == '>' {
				inTag = false
			}
		} else {
			// Escape special characters in text content
			switch ch {
			case '&':
				result.WriteString("&amp;")
			case '<':
				result.WriteString("&lt;")
			case '>':
				result.WriteString("&gt;")
			default:
				result.WriteByte(ch)
			}
		}
	}

	return result.String()
}

// repairPhase represents the expected next tag in the repair cycle.
type repairPhase int

const (
	phaseArgKeyOpen  repairPhase = iota // expecting <arg_key>
	phaseArgKeyClose                    // expecting </arg_key>
	phaseArgValOpen                     // expecting <arg_value>
	phaseArgValClose                    // expecting </arg_value>
	phaseCount                          // number of phases
)

var glm46TagCycle = [phaseCount]string{glm46ArgKeyOpenTag, glm46ArgKeyCloseTag, glm46ArgValueOpenTag, glm46ArgValueCloseTag}

// Match only the four tags preserved by escapeGLM46Content. Stop at the
// first one even when a later tag is missing throughout a long argument list.
func nextGLM46Tag(s string) (int, string) {
	for pos := 0; pos < len(s); {
		i := strings.IndexByte(s[pos:], '<')
		if i < 0 {
			break
		}
		i += pos
		for _, tag := range glm46TagCycle {
			if strings.HasPrefix(s[i:], tag) {
				return i, tag
			}
		}
		pos = i + 1
	}
	return -1, ""
}

// Flat calls consist of a name and alternating key/value elements. The XML
// decoder concatenates text outside elements into the name, so only skip
// whitespace between pairs. Defer nested or irregular input to that decoder.
func flatGLM46ToolCall(raw string) (GLMToolCallXML, bool) {
	if !validToolXMLText(raw) {
		return GLMToolCallXML{}, false
	}
	end, _ := nextGLM46Tag(raw)
	if end < 0 {
		end = len(raw)
	}
	call := GLMToolCallXML{Content: cloneToolXMLText(strings.TrimSpace(raw[:end]))}
	raw = raw[end:]
	for raw != "" {
		for _, expected := range glm46TagCycle {
			i, tag := nextGLM46Tag(raw)
			if tag != expected {
				return GLMToolCallXML{}, false
			}
			switch tag {
			case glm46ArgKeyCloseTag:
				call.Keys = append(call.Keys, cloneToolXMLText(raw[:i]))
			case glm46ArgValueCloseTag:
				call.Values = append(call.Values, cloneToolXMLText(raw[:i]))
			default:
				if strings.TrimSpace(raw[:i]) != "" {
					return GLMToolCallXML{}, false
				}
			}
			raw = raw[i+len(tag):]
		}
		raw = strings.TrimLeftFunc(raw, unicode.IsSpace)
	}
	return call, true
}

// repairGLM46XML reconstructs well-formed XML from GLM model output that may
// have missing or mismatched tags. The expected structure is:
//
//	func_name
//	<arg_key>key</arg_key>
//	<arg_value>value</arg_value>
//	...
//
// GLM models frequently omit opening or closing tags. This function follows
// the expected tag cycle, scanning forward for each expected tag in sequence.
// When a tag is missing, it inserts the tag and consumes any text in between.
func repairGLM46XML(s string) string {
	// tagIndex returns the phase corresponding to the given tag.
	tagIndex := func(tag string) repairPhase {
		for i, t := range glm46TagCycle {
			if t == tag {
				return repairPhase(i)
			}
		}
		return -1
	}

	var result strings.Builder

	idx, firstTag := nextGLM46Tag(s)
	if idx == -1 {
		return s
	}
	prefix := s[:idx]
	s = s[idx:]

	// If the first tag is not <arg_key>, the text before it may contain both
	// the function name and key content (e.g. "weather city</arg_key>").
	// Function names cannot contain space, so split at the first space.
	phase := phaseArgKeyOpen
	if firstTag != glm46ArgKeyOpenTag {
		if spIdx := strings.IndexFunc(prefix, unicode.IsSpace); spIdx != -1 {
			result.WriteString(prefix[:spIdx])
			keyContent := strings.TrimLeftFunc(prefix[spIdx:], unicode.IsSpace)
			result.WriteString(glm46ArgKeyOpenTag)
			result.WriteString(keyContent)
			phase = phaseArgKeyClose
		} else {
			result.WriteString(prefix)
		}
	} else {
		result.WriteString(prefix)
	}

	// Walk through the expected tag cycle. At each step, look for the
	// expected tag. If a different tag appears first, emit the missing
	// tags to catch up, then continue.
	for len(s) > 0 {
		idx, found := nextGLM46Tag(s)
		expected := glm46TagCycle[phase]
		isOpen := phase%2 == 0 // even phases are opening tags

		if idx == -1 {
			// No more tags — emit remaining text with fixups
			if isOpen {
				// Expecting an opening tag but nothing left — we're done
				break
			}
			// Expecting a closing tag — emit text then close
			result.WriteString(s)
			result.WriteString(expected)
			phase = (phase + 1) % phaseCount
			break
		}

		if found == expected {
			// Found the expected tag — emit any text before it, then the tag
			result.WriteString(s[:idx])
			result.WriteString(expected)
			s = s[idx+len(expected):]
			phase = (phase + 1) % phaseCount
			continue
		}

		// Found a different tag. Insert missing tags to catch up.
		foundIdx := tagIndex(found)

		if isOpen && idx > 0 {
			// Text before the found tag while expecting an opening tag —
			// the opening tag was omitted. Emit it before the text.
			result.WriteString(expected)
			// Advance to the next phase (text content) and then look
			// for the closing tag — but the found tag might be that
			// closing tag or something further ahead. Emit text up to
			// the found tag and insert any missing tags between.
			result.WriteString(s[:idx])
			phase = (phase + 1) % phaseCount // now expecting closing
			s = s[idx:]
			// Fall through to re-evaluate with the closing tag expected
			continue
		}

		// Emit missing tags to advance from current phase to the found tag's phase
		for phase != foundIdx {
			tag := glm46TagCycle[phase]
			if phase%2 == 0 {
				result.WriteString(tag)
			} else {
				// Closing tag — emit any text before the found tag first,
				// but only if we're one step before the found tag
				if (phase+1)%phaseCount == foundIdx && idx > 0 {
					result.WriteString(s[:idx])
					s = s[idx:]
					idx = 0
				}
				result.WriteString(tag)
			}
			phase = (phase + 1) % phaseCount
		}
		// Now phase == foundIdx, re-process without advancing s
	}

	// If we stopped mid-pair (after an opening tag), close it
	switch phase {
	case phaseArgKeyClose: // after <arg_key>, expecting text/</arg_key>
		result.WriteString(glm46ArgKeyCloseTag)
		result.WriteString(glm46ArgValueOpenTag)
		result.WriteString(glm46ArgValueCloseTag)
	case phaseArgValOpen: // after </arg_key>, expecting <arg_value>
		result.WriteString(glm46ArgValueOpenTag)
		result.WriteString(glm46ArgValueCloseTag)
	case phaseArgValClose: // after <arg_value>, expecting text/</arg_value>
		result.WriteString(glm46ArgValueCloseTag)
	}

	return result.String()
}

// A complete value may contain literal examples of both wrappers. If the
// XML needs repair, closing it across this boundary could instead merge
// two actions and assign the second call's arguments to the first.
func glm46CrossesCallBoundary(raw string) bool {
	_, rest, found := strings.Cut(raw, glm46ToolCloseTag)
	return found && strings.Contains(rest, glm46ToolOpenTag)
}

func decodeGLM46ToolCall(raw string, allowRepair bool) (GLMToolCallXML, error) {
	if call, ok := flatGLM46ToolCall(raw); ok {
		return call, nil
	}
	escaped := escapeGLM46Content(raw)

	// Wrap the content in a root element to make it valid XML
	xmlString := "<tool_call>" + escaped + "</tool_call>"

	// Parse XML into struct, retrying once with repaired XML if it fails
	var parsed GLMToolCallXML
	if err := xml.Unmarshal([]byte(xmlString), &parsed); err != nil {
		if !allowRepair {
			return GLMToolCallXML{}, err
		}
		if glm46CrossesCallBoundary(raw) {
			return GLMToolCallXML{}, fmt.Errorf("ambiguous GLM tool calls in malformed XML: %w", err)
		}
		parsed = GLMToolCallXML{}
		repaired := "<tool_call>" + repairGLM46XML(escaped) + "</tool_call>"
		if err2 := xml.Unmarshal([]byte(repaired), &parsed); err2 != nil {
			return GLMToolCallXML{}, fmt.Errorf("failed to parse XML: %w", err)
		}
	}
	return parsed, nil
}

func parseGLM46ToolCall(raw glm46EventRawToolCall, tools []api.Tool) (api.ToolCall, error) {
	parsed := raw.parsed
	if parsed == nil {
		call, err := decodeGLM46ToolCall(raw.raw, true)
		if err != nil {
			return api.ToolCall{}, err
		}
		parsed = &call
	}

	// Extract and trim function name
	functionName := strings.TrimSpace(parsed.Content)
	if functionName == "" {
		return api.ToolCall{}, fmt.Errorf("empty function name")
	}

	// Verify keys and values are paired correctly
	if len(parsed.Keys) != len(parsed.Values) {
		return api.ToolCall{}, fmt.Errorf("mismatched arg_key and arg_value counts: %d keys, %d values", len(parsed.Keys), len(parsed.Values))
	}

	// Find the matching tool to get parameter types
	var matchedTool *api.Tool
	for i := range tools {
		if tools[i].Function.Name == functionName {
			matchedTool = &tools[i]
			break
		}
	}

	// Build arguments map by pairing keys and values
	toolCall := api.ToolCall{
		Function: api.ToolCallFunction{
			Name:      functionName,
			Arguments: api.NewToolCallFunctionArguments(),
		},
	}

	for i := range parsed.Keys {
		key := strings.TrimSpace(parsed.Keys[i])
		value := parsed.Values[i] // Don't trim here - parseValue handles it

		// Look up parameter type
		var paramType api.PropertyType
		if matchedTool != nil && matchedTool.Function.Parameters.Properties != nil {
			if prop, ok := matchedTool.Function.Parameters.Properties.Get(key); ok {
				// Handle anyOf by collecting all types from the union
				if len(prop.AnyOf) > 0 {
					for _, anyOfProp := range prop.AnyOf {
						paramType = append(paramType, anyOfProp.Type...)
					}
				} else {
					paramType = prop.Type
				}
			}
		}

		// Parse value with type coercion
		toolCall.Function.Arguments.Set(key, parseValue(value, paramType))
	}

	return toolCall, nil
}
