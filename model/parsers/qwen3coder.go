package parsers

import (
	"context"
	"encoding/json"
	"encoding/xml"
	"fmt"
	"log/slog"
	"math"
	"regexp"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/logutil"
)

type qwenParserState int

const (
	toolOpenTag  = "<tool_call>"
	toolCloseTag = "</tool_call>"
)

const (
	qwenParserState_LookingForToolStart qwenParserState = iota
	qwenParserState_CollectingToolContent
	qwenParserState_AfterTool
)

type Qwen3CoderParser struct {
	state                qwenParserState
	acc                  strings.Builder
	utf8Tail             qwenUTF8Tail
	tools                []api.Tool
	callIndex            int
	toolCloseSearchStart int
	parameterScanStart   int
	parameterDepth       int
}

func (p *Qwen3CoderParser) HasToolSupport() bool {
	return true
}

func (p *Qwen3CoderParser) HasThinkingSupport() bool {
	return false
}

func (p *Qwen3CoderParser) ThinkingClose() []string {
	return nil
}

func (p *Qwen3CoderParser) PreservedTokens() []string {
	return []string{
		toolOpenTag,
		toolCloseTag,
	}
}

func (p *Qwen3CoderParser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.acc.Reset()
	p.utf8Tail = ""
	p.state = qwenParserState_LookingForToolStart
	p.toolCloseSearchStart = 0
	p.parameterScanStart, p.parameterDepth = 0, 0
	p.tools = tools
	p.callIndex = 0
	return tools // Qwen doesn't modify tools
}

// JSON encodes each streamed delta separately, replacing split runes with
// U+FFFD. Hold at most three bytes until the next chunk, before looking for
// whitespace or tags. At EOF pass through any remaining bytes as before.
type qwenUTF8Tail string

func (tail *qwenUTF8Tail) complete(s string, done bool) string {
	if *tail != "" {
		s = string(*tail) + s
		*tail = ""
	}
	if done || s == "" || s[len(s)-1] < utf8.RuneSelf {
		return s
	}
	for i := len(s) - 1; i >= max(0, len(s)-utf8.UTFMax+1); i-- {
		if utf8.RuneStart(s[i]) {
			if !utf8.FullRuneInString(s[i:]) {
				*tail = qwenUTF8Tail(strings.Clone(s[i:]))
				return s[:i]
			}
			break
		}
	}
	return s
}

// The Qwen formats can emit ordinary text directly when there is no pending
// tag or trailing space. Keep the event path for detailed trace logging.
func plainQwenDelta(s string) bool {
	if s == "" || !utf8.RuneStart(s[0]) || strings.IndexByte(s, '<') >= 0 {
		return false
	}
	last, _ := utf8.DecodeLastRuneInString(s)
	return last != utf8.RuneError && !unicode.IsSpace(last) && !logutil.TraceEnabled(context.Background())
}

// Between plain text fragments these parsers retain only trailing whitespace
// and, optionally, a partial tag. Every partial Qwen tag ends in a
// non-whitespace byte. A new tag-free fragment can therefore resolve the
// pending whitespace without scanning or copying that prefix a second time.
func splitQwenTextDelta(buf *strings.Builder, chunk string) (string, bool) {
	if chunk == "" || !utf8.RuneStart(chunk[0]) || strings.IndexByte(chunk, '<') >= 0 || logutil.TraceEnabled(context.Background()) {
		return "", false
	}
	all := buf.String()
	if previous := all[:len(all)-len(chunk)]; previous != "" {
		last, _ := utf8.DecodeLastRuneInString(previous)
		if !unicode.IsSpace(last) {
			return "", false
		}
	}
	tail := trailingWhitespaceLen(chunk)
	if tail == len(chunk) {
		return "", true
	}
	end := len(all) - tail
	buf.Reset()
	buf.WriteString(all[end:])
	return all[:end], true
}

func (p *Qwen3CoderParser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	s = p.utf8Tail.complete(s, done)
	if p.state == qwenParserState_LookingForToolStart && p.acc.Len() == 0 && plainQwenDelta(s) {
		return s, "", nil, nil
	}
	p.acc.WriteString(s)

	events := p.parseDelta(s)
	if done {
		switch p.state {
		case qwenParserState_LookingForToolStart:
			if p.acc.Len() > 0 {
				events = append(events, qwenEventContent{content: p.acc.String()})
			}
		case qwenParserState_CollectingToolContent:
			if p.parameterDepth > 0 {
				return "", "", nil, fmt.Errorf("qwen tool call ended with an unclosed parameter")
			}
			events = append(events, qwenEventContent{content: toolOpenTag + p.acc.String()})
		}
		p.acc.Reset()
		p.state = qwenParserState_LookingForToolStart
		p.toolCloseSearchStart = 0
	}

	var toolCalls []api.ToolCall
	var sb strings.Builder
	for _, event := range events {
		switch event := event.(type) {
		case qwenEventRawToolCall:
			toolCall, err := parseToolCall(event, p.tools)
			if err != nil {
				slog.Warn("qwen tool call parsing failed", "error", err)
				return "", "", nil, err
			}
			toolCall.Function.Index = p.callIndex
			p.callIndex++
			toolCalls = append(toolCalls, toolCall)
		case qwenEventContent:
			// TODO(drifkin): if the same turn contains multiple interleaved content
			// events, we naively append them together here. See the note below about
			// `qwenEvent`s for more details
			sb.WriteString(event.content)
		}
	}

	return sb.String(), "", toolCalls, nil
}

func (p *Qwen3CoderParser) parseDelta(chunk string) []qwenEvent {
	if p.state == qwenParserState_LookingForToolStart {
		if text, ok := splitQwenTextDelta(&p.acc, chunk); ok {
			if text == "" {
				return nil
			}
			return []qwenEvent{qwenEventContent{content: text}}
		}
	}
	return p.parseEvents()
}

func (p *Qwen3CoderParser) parseEvents() []qwenEvent {
	var all []qwenEvent

	keepLooping := true
	for keepLooping {
		var events []qwenEvent
		events, keepLooping = eat(p)
		if len(events) > 0 {
			all = append(all, events...)
		}
	}

	if len(all) > 0 {
		slog.Log(context.TODO(), logutil.LevelTrace, "qwen events parsed", "events", all, "state", p.state, "acc", p.acc.String())
	}

	return all
}

// we use some internal event types in order to communicate between `Add` and
// `eat`. We do this to support interleaving content and parallel tool calls in
// the parser, even though qwen3-coder isn't supposed to do this. Our API
// doesn't currently support models outputting multiple messages in a turn, so
// we wouldn't be able to represent it yet, but there's no reason to prevent the
// parser from supporting it, especially for future models if they end up using
// a similar format.
type qwenEvent interface {
	isQwenEvent()
}

type qwenEventRawToolCall struct {
	raw string
}

type qwenEventContent struct {
	content string
}

func (qwenEventContent) isQwenEvent()     {}
func (qwenEventRawToolCall) isQwenEvent() {}

// eat consumes the parser's buffer, and returns a list of any unambiguous
// events from the current parser state. If the parser transitions to another
// state, it may have additional events to emit on the next call, which is what
// the second return value indicates
func eat(p *Qwen3CoderParser) ([]qwenEvent, bool) {
	var events []qwenEvent

	switch p.state {
	case qwenParserState_LookingForToolStart:
		if strings.Contains(p.acc.String(), toolOpenTag) {
			// we found a full tool open tag, so we can emit the content before the
			// tag, being sure to trim any trailing whitespace
			split := strings.SplitN(p.acc.String(), toolOpenTag, 2)
			before := split[0]
			before = strings.TrimRightFunc(before, unicode.IsSpace)
			if len(before) > 0 {
				events = append(events, qwenEventContent{content: before})
			}
			after := split[1]
			p.acc.Reset()
			p.acc.WriteString(after)
			p.state = qwenParserState_CollectingToolContent
			p.toolCloseSearchStart = 0
			return events, true
		} else if overlap := overlap(p.acc.String(), toolOpenTag); overlap > 0 {
			// we found a partial tool open tag, so we can emit the unambiguous part,
			// which is the (trailing-whitespace trimmed) content before the partial
			// tool open tag
			beforePartialTag := p.acc.String()[:len(p.acc.String())-overlap]
			trailingWhitespaceLen := trailingWhitespaceLen(beforePartialTag)
			ambiguousStart := len(beforePartialTag) - trailingWhitespaceLen
			unambiguous := p.acc.String()[:ambiguousStart]
			ambiguous := p.acc.String()[ambiguousStart:]
			p.acc.Reset()
			p.acc.WriteString(ambiguous)
			if len(unambiguous) > 0 {
				events = append(events, qwenEventContent{content: unambiguous})
			}
			return events, false
		} else {
			// we found content that is entirely not a tool call. We should withhold
			// any trailing whitespace in case this is the end of the content
			whitespaceLen := trailingWhitespaceLen(p.acc.String())
			ambiguousStart := len(p.acc.String()) - whitespaceLen
			unambiguous := p.acc.String()[:ambiguousStart]
			ambiguous := p.acc.String()[ambiguousStart:]
			p.acc.Reset()
			p.acc.WriteString(ambiguous)
			if len(unambiguous) > 0 {
				events = append(events, qwenEventContent{content: unambiguous})
			}
			return events, false
		}
	case qwenParserState_AfterTool:
		after := strings.TrimLeftFunc(p.acc.String(), unicode.IsSpace)
		p.acc.Reset()
		if after == "" {
			return events, false
		}
		p.acc.WriteString(after)
		p.state = qwenParserState_LookingForToolStart
		return events, true
	case qwenParserState_CollectingToolContent:
		acc := p.acc.String()
		for {
			index := strings.Index(acc[p.toolCloseSearchStart:], toolCloseTag)
			if index < 0 {
				p.toolCloseSearchStart = max(0, len(acc)-len(toolCloseTag)+1)
				return events, false
			}
			index += p.toolCloseSearchStart
			// Parameters can contain source code mentioning the closing tag.
			// Only inspect newly completed spans when a candidate is present.
			for _, tag := range qwenXMLTagRegex.FindAllString(acc[p.parameterScanStart:index], -1) {
				p.parameterDepth = qwenParameterDepth(p.parameterDepth, tag)
			}
			if p.parameterDepth > 0 {
				p.parameterScanStart = index + len(toolCloseTag)
				p.toolCloseSearchStart = p.parameterScanStart
				continue
			}
			p.parameterScanStart = 0
			before := acc[:index]
			if len(before) == 0 {
				slog.Warn("qwen tool call closing tag found but no content before it")
			}
			p.acc.Reset()
			p.acc.WriteString(acc[index+len(toolCloseTag):])
			events = append(events, qwenEventRawToolCall{raw: before})
			p.state = qwenParserState_AfterTool
			p.toolCloseSearchStart = 0
			return events, true
		}
	default:
		panic("unreachable")
	}
}

type XMLFunctionCall struct {
	XMLName    xml.Name       `xml:"function"`
	Name       string         `xml:"name,attr"`
	Parameters []XMLParameter `xml:"parameter"`
	Unexpected []struct{}     `xml:",any"`
	Text       string         `xml:",chardata"`
}

type XMLParameter struct {
	Name  string `xml:"name,attr"`
	Value string `xml:",chardata"`
}

// parseToolCall parses a raw tool call string into an api.ToolCall.
// The raw string follows an xml-like format, here's an example:
//
// <function=get_current_temperature>
// <parameter=location>
// San Francisco
// </parameter>
// <parameter=unit>
// celsius
// </parameter>
// </function>
func parseToolCall(raw qwenEventRawToolCall, tools []api.Tool) (api.ToolCall, error) {
	toolCall := api.ToolCall{}

	xmlString := strings.TrimSpace(transformToXML(raw.raw))

	var functionCall XMLFunctionCall
	decoder := xml.NewDecoder(strings.NewReader(xmlString))
	if err := decoder.Decode(&functionCall); err != nil {
		return api.ToolCall{}, err
	}
	// Decode stops after the first element. Never dispatch a partial call
	// when multiple functions or stray text share a single tool envelope.
	if !strings.HasPrefix(xmlString, "<function") || decoder.InputOffset() != int64(len(xmlString)) || strings.TrimSpace(functionCall.Name) == "" {
		return api.ToolCall{}, fmt.Errorf("expected one named function in qwen tool call")
	}
	if len(functionCall.Unexpected) != 0 || strings.TrimSpace(functionCall.Text) != "" {
		return api.ToolCall{}, fmt.Errorf("expected only parameters in qwen function")
	}

	toolCall.Function = api.ToolCallFunction{
		Name: functionCall.Name,
	}

	// Find the matching tool to get parameter types
	var matchedTool *api.Tool
	for i := range tools {
		if tools[i].Function.Name == functionCall.Name {
			matchedTool = &tools[i]
			break
		}
	}

	toolCall.Function.Arguments = api.NewToolCallFunctionArguments()
	for _, parameter := range functionCall.Parameters {
		if strings.TrimSpace(parameter.Name) == "" {
			return api.ToolCall{}, fmt.Errorf("empty parameter name in qwen tool call")
		}
		if _, exists := toolCall.Function.Arguments.Get(parameter.Name); exists {
			return api.ToolCall{}, fmt.Errorf("duplicate parameter in qwen tool call")
		}

		// Look up the parameter type if we found the tool
		var paramType api.PropertyType
		if matchedTool != nil && matchedTool.Function.Parameters.Properties != nil {
			if prop, ok := matchedTool.Function.Parameters.Properties.Get(parameter.Name); ok {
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

		toolCall.Function.Arguments.Set(parameter.Name, parseValue(parameter.Value, paramType))
	}

	return toolCall, nil
}

// parseValue converts a raw string value to the appropriate type based on the parameter type specification.
//
// For union types (multiple types in PropertyType, which we support but doesn't
// seem as though the reference parser does type coercion with those types in
// mind) we use a type precedence approach:
// 1. null - checked first regardless of declared types (matches reference implementation)
// 2. boolean - only "true"/"false" are valid booleans
// 3. integer - must parse as a whole number
// 4. number - must parse as numeric (returns int if no decimal part)
// 5. array - must parse as valid JSON array
// 6. object - must parse as valid JSON object
// 7. string - always succeeds (least specific type)
//
// This precedence ensures we return the most specific type that successfully parses,
// following the principle of least surprise. For example, with PropertyType{"string", "number"},
// "123" becomes 123 (number), while "hello" becomes "hello" (string).
func parseValue(raw string, paramType api.PropertyType) any {
	// first remove a single leading newlines, and a single trailing newline (if
	// they exist). This follows the reference implementation
	raw = strings.TrimPrefix(raw, "\n")
	raw = strings.TrimSuffix(raw, "\n")
	return parseTypedToolValue(raw, paramType)
}

func parseTypedToolValue(raw string, paramType api.PropertyType) any {
	// Check for null first (case-insensitive) - this takes precedence over any type
	if strings.ToLower(raw) == "null" {
		return nil
	}

	// If no type is specified, default to string
	if len(paramType) == 0 {
		return raw
	}

	// Check if any of the specified types match, using type precedence
	// Order: boolean -> integer -> number -> array -> object -> string
	typeSet := make(map[string]bool)
	for _, t := range paramType {
		typeSet[t] = true
	}

	// Try boolean first (most restrictive)
	if typeSet["boolean"] {
		lower := strings.ToLower(raw)
		switch lower {
		case "true":
			return true
		case "false":
			return false
		}
		// If not a valid boolean but boolean is the only type, return false (matching reference)
		if len(paramType) == 1 {
			return false
		}
		// Otherwise try other types
	}

	// Preserve integers before any conversion to binary64. Even an exactly
	// representable power of two can be rounded on the wire by JSON's shortest
	// float formatting when it exceeds int64.
	if typeSet["integer"] || typeSet["number"] {
		if i, err := strconv.ParseInt(raw, 10, 64); err == nil {
			// Return as int if it fits in int32, otherwise int64
			if i >= math.MinInt32 && i <= math.MaxInt32 {
				return int(i)
			}
			return i
		}
		if len(raw) >= 19 && (raw[0] == '-' || raw[0] >= '0' && raw[0] <= '9') &&
			!strings.ContainsAny(raw, ".eE") && json.Valid([]byte(raw)) {
			return api.ToolArgumentNumbers(json.Number(raw))
		}
		// If integer is the only type and parsing failed, fall back to string
		if !typeSet["number"] && len(paramType) == 1 {
			return raw
		}
	}

	// Try number (float)
	if typeSet["number"] {
		if f, err := strconv.ParseFloat(raw, 64); err == nil && !math.IsNaN(f) && !math.IsInf(f, 0) {
			// Match the API's handling of long mantissas and underflow. Keep
			// the usual coercion rules for short, ordinary decimal arguments.
			if (len(raw) >= 16 || math.Abs(f) < 0x1p-1022) && json.Valid([]byte(raw)) {
				if exact, ok := api.ToolArgumentNumbers(json.Number(raw)).(json.Number); ok {
					return exact
				}
			}
			// If the number has no decimal part, return as int (matching reference)
			// only inside int64's range. Its upper boundary is exclusive because
			// float64(math.MaxInt64) rounds up to 2^63.
			if f == math.Trunc(f) && f >= -0x1p63 && f < 0x1p63 {
				i := int64(f)
				if i >= math.MinInt32 && i <= math.MaxInt32 {
					return int(i)
				}
				return i
			}
			return f
		}
		// If number is the only type and parsing failed, fall back to string
		if len(paramType) == 1 {
			return raw
		}
	}

	// Try array
	if typeSet["array"] {
		var arr []any
		if decodeTypedToolJSON(raw, &arr) {
			return api.ToolArgumentNumbers(arr)
		}
		// If array is the only type and parsing failed, fall back to string
		if len(paramType) == 1 {
			return raw
		}
	}

	// Try object
	if typeSet["object"] {
		var obj map[string]any
		if decodeTypedToolJSON(raw, &obj) {
			return api.ToolArgumentNumbers(obj)
		}
		// If object is the only type and parsing failed, fall back to string
		if len(paramType) == 1 {
			return raw
		}
	}

	// String always succeeds (or if "string" is in the type set)
	if typeSet["string"] {
		return raw
	}

	// If we get here, none of the types matched and string wasn't an option
	// We return string as a fallback. The reference implementation will attempt
	// to parse the value as a python literal, but we purposefully don't support
	// that
	return raw
}

// Keep numeric literals intact until they can be normalized like JSON tool
// arguments. Decode reads just one value, so also reject trailing non-JSON
// whitespace or a second value, as json.Unmarshal would.
func decodeTypedToolJSON(raw string, dst any) bool {
	dec := json.NewDecoder(strings.NewReader(raw))
	dec.UseNumber()
	return dec.Decode(dst) == nil && strings.TrimLeft(raw[dec.InputOffset():], " \t\n\r") == ""
}

var qwenXMLTagRegex = regexp.MustCompile(`</?(?:function|parameter)(?:\s+name="[^"<]*"|=[^<>]+)?>`)

func qwenParameterDepth(depth int, tag string) int {
	switch {
	case strings.HasPrefix(tag, "<parameter"):
		return depth + 1
	case tag == "</parameter>" && depth > 0:
		return depth - 1
	}
	return depth
}

// Only structural Qwen tags become XML. Code inside a parameter can include
// literal tag examples and expressions such as <x=value>.
func transformToXML(raw string) string {
	var out strings.Builder
	last, depth := 0, 0
	for _, loc := range qwenXMLTagRegex.FindAllStringIndex(raw, -1) {
		escapeTextNode(&out, raw[last:loc[0]])
		tag := raw[loc[0]:loc[1]]
		next := qwenParameterDepth(depth, tag)
		if depth > 0 && next > 0 {
			escapeTextNode(&out, tag)
		} else if kind, name, ok := strings.Cut(tag[1:len(tag)-1], "="); ok && (kind == "function" || kind == "parameter") {
			out.WriteString("<" + kind + ` name="`)
			_ = xml.EscapeText(&out, []byte(name))
			out.WriteString(`">`)
		} else {
			out.WriteString(tag)
		}
		last, depth = loc[1], next
	}
	escapeTextNode(&out, raw[last:])
	return out.String()
}

// escapeTextNode escapes XML character data without altering other characters
// like newlines or tabs (which is why we don't use xml.EscapeText for this)
func escapeTextNode(sb *strings.Builder, s string) {
	if utf8.ValidString(s) {
		// Most tool arguments need no escaping. Copy runs instead of decoding
		// and appending every rune; retain the old invalid-UTF-8 behavior below.
		// Count expansion first so heavily escaped payloads also allocate once.
		sb.Grow(len(s) + 4*strings.Count(s, "&") + 3*strings.Count(s, "<") + 3*strings.Count(s, ">"))
		start := 0
		for i := 0; i < len(s); i++ {
			var escaped string
			switch s[i] {
			case '&':
				escaped = "&amp;"
			case '<':
				escaped = "&lt;"
			case '>':
				escaped = "&gt;"
			default:
				continue
			}
			if start < i {
				sb.WriteString(s[start:i])
			}
			sb.WriteString(escaped)
			start = i + 1
		}
		sb.WriteString(s[start:])
		return
	}
	for _, r := range s {
		switch r {
		case '&':
			sb.WriteString("&amp;")
		case '<':
			sb.WriteString("&lt;")
		case '>':
			sb.WriteString("&gt;")
		default:
			sb.WriteRune(r)
		}
	}
}
