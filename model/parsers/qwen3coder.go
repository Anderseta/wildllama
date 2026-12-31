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
	utf8Tail             streamUTF8Tail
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

// The Qwen formats can emit ordinary text directly when there is no pending
// tag or trailing space. Keep the event path for detailed trace logging.
func plainQwenDelta(s string) bool {
	if s == "" || !utf8.RuneStart(s[0]) || strings.IndexByte(s, '<') >= 0 {
		return false
	}
	last, _ := utf8.DecodeLastRuneInString(s)
	return last != utf8.RuneError && !unicode.IsSpace(last) && !logutil.TraceEnabled(context.Background())
}

// Between fragments keep only whitespace and a possible control prefix.
// For formats with known literal tags, a '<' in code or markup does not
// require the full event parser unless it completes a control token.
func splitQwenTextDelta(buf *strings.Builder, chunk string, done bool, tags ...string) (string, bool) {
	if buf.Len() == 0 && plainQwenDelta(chunk) {
		return chunk, true
	}
	if chunk == "" || !utf8.RuneStart(chunk[0]) || logutil.TraceEnabled(context.Background()) {
		return "", false
	}
	releasePrefix := false
	if previous := buf.String(); previous != "" {
		last, _ := utf8.DecodeLastRuneInString(previous)
		if !unicode.IsSpace(last) {
			// A partial tag followed by unrelated text becomes literal.
			// A matching continuation still needs the state-specific parser.
			i := strings.LastIndexByte(previous, '<')
			if len(tags) == 0 || i < 0 {
				return "", false
			}
			for _, tag := range tags {
				if rest, ok := strings.CutPrefix(tag, previous[i:]); ok &&
					(strings.HasPrefix(chunk, rest) || strings.HasPrefix(rest, chunk)) {
					return "", false
				}
			}
			releasePrefix = true
		}
	}
	end := len(chunk)
	if i := strings.IndexByte(chunk, '<'); i >= 0 {
		if len(tags) == 0 {
			return "", false
		}
		// Each control starts with '<' and contains no other '<'.
		last := strings.LastIndexByte(chunk, '<')
		for _, tag := range tags {
			if strings.Contains(chunk[i:], tag) {
				return "", false
			}
			if !done && strings.HasPrefix(tag, chunk[last:]) {
				end = last
			}
		}
	}
	if !done {
		end -= trailingWhitespaceLen(chunk[:end])
	}
	if end == 0 && !releasePrefix {
		buf.WriteString(chunk)
		return "", true
	}
	text := chunk[:end]
	if buf.Len() > 0 {
		buf.WriteString(text)
		text = buf.String()
		buf.Reset()
	}
	buf.WriteString(chunk[end:])
	return text, true
}

func splitQwenMessageDelta(buf *strings.Builder, chunk string, done, thinking bool) (string, bool) {
	if thinking {
		return splitQwenTextDelta(buf, chunk, done, toolOpenTag, thinkingCloseTag)
	}
	return splitQwenTextDelta(buf, chunk, done, toolOpenTag)
}

func (p *Qwen3CoderParser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	s = p.utf8Tail.complete(s, done)
	if p.state == qwenParserState_LookingForToolStart {
		if text, ok := splitQwenTextDelta(&p.acc, s, done, toolOpenTag); ok {
			return text, "", nil, nil
		}
	}
	p.acc.WriteString(s)
	if p.state == qwenParserState_CollectingToolContent && !done && strings.IndexByte(s, '>') < 0 {
		p.toolCloseSearchStart = max(p.toolCloseSearchStart, p.acc.Len()-len(toolCloseTag)+1)
		return "", "", nil, nil
	}

	events := p.parseEvents()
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

func (p *Qwen3CoderParser) parseEvents() []qwenEvent {
	var all []qwenEvent
	remaining := p.acc.String()
	keepLooping := true
	for keepLooping {
		var events []qwenEvent
		events, keepLooping = p.eat(&remaining)
		if len(events) > 0 {
			all = append(all, events...)
		}
	}
	keepParserSuffix(&p.acc, remaining)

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
	raw  string
	tags [][2]int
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
func (p *Qwen3CoderParser) eat(remaining *string) ([]qwenEvent, bool) {
	var events []qwenEvent
	acc := *remaining
	switch p.state {
	case qwenParserState_LookingForToolStart:
		if before, after, ok := strings.Cut(acc, toolOpenTag); ok {
			// we found a full tool open tag, so we can emit the content before the
			// tag, being sure to trim any trailing whitespace
			before = strings.TrimRightFunc(before, unicode.IsSpace)
			if len(before) > 0 {
				events = append(events, qwenEventContent{content: before})
			}
			*remaining = after
			p.state = qwenParserState_CollectingToolContent
			p.toolCloseSearchStart = 0
			return events, true
		}
		// Withhold a possible partial opener and any preceding whitespace.
		end := len(acc) - overlap(acc, toolOpenTag)
		end -= trailingWhitespaceLen(acc[:end])
		*remaining = acc[end:]
		if end > 0 {
			events = append(events, qwenEventContent{content: acc[:end]})
		}
		return events, false
	case qwenParserState_AfterTool:
		*remaining = strings.TrimLeftFunc(acc, unicode.IsSpace)
		if *remaining == "" {
			return events, false
		}
		p.state = qwenParserState_LookingForToolStart
		return events, true
	case qwenParserState_CollectingToolContent:
		for {
			index := strings.Index(acc[p.toolCloseSearchStart:], toolCloseTag)
			if index < 0 {
				p.toolCloseSearchStart = max(0, len(acc)-len(toolCloseTag)+1)
				return events, false
			}
			index += p.toolCloseSearchStart
			// Parameters can contain source code mentioning the closing tag.
			// Only inspect newly completed spans when a candidate is present.
			span := acc[p.parameterScanStart:index]
			tags := qwenXMLTagIndexes(span)
			for _, loc := range tags {
				p.parameterDepth = qwenParameterDepth(p.parameterDepth, span[loc[0]:loc[1]])
			}
			if p.parameterDepth > 0 {
				p.parameterScanStart = index + len(toolCloseTag)
				p.toolCloseSearchStart = p.parameterScanStart
				continue
			}
			// Reuse these boundaries for decoding unless a literal closing
			// marker in the payload split the scan into multiple spans.
			if p.parameterScanStart != 0 {
				tags = nil
			}
			p.parameterScanStart = 0
			before := acc[:index]
			if len(before) == 0 {
				slog.Warn("qwen tool call closing tag found but no content before it")
			}
			*remaining = acc[index+len(toolCloseTag):]
			events = append(events, qwenEventRawToolCall{raw: before, tags: tags})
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
	functionCall, err := decodeQwenFunction(raw.raw, raw.tags)
	if err != nil {
		return api.ToolCall{}, err
	}

	toolCall.Function = api.ToolCallFunction{
		Name: functionCall.Name,
	}

	properties := toolProperties(tools, functionCall.Name)

	toolCall.Function.Arguments = api.NewToolCallFunctionArguments()
	for _, parameter := range functionCall.Parameters {
		if strings.TrimSpace(parameter.Name) == "" {
			return api.ToolCall{}, fmt.Errorf("empty parameter name in qwen tool call")
		}
		if _, exists := toolCall.Function.Arguments.Get(parameter.Name); exists {
			return api.ToolCall{}, fmt.Errorf("duplicate parameter in qwen tool call")
		}

		prop, _ := properties.Get(parameter.Name)
		toolCall.Function.Arguments.Set(parameter.Name, parseValue(parameter.Value, prop.Type, prop.AnyOf...))
	}

	return toolCall, nil
}

// The usual Qwen form has one <function=name> and flat <parameter=name>
// pairs. Use the same tag boundaries as the XML converter to copy their
// text directly. Leave nested examples, XML attributes and malformed
// characters to the full decoder.
func decodeQwenFunction(raw string, tags [][2]int) (XMLFunctionCall, error) {
	if tags == nil {
		tags = qwenXMLTagIndexes(raw)
	}
	if call, ok := flatQwenFunction(raw, tags); ok {
		return call, nil
	}
	return decodeQwenXML(transformToXML(raw, tags))
}

func flatQwenFunction(raw string, tags [][2]int) (XMLFunctionCall, bool) {
	if len(tags) < 2 || len(tags)%2 != 0 {
		return XMLFunctionCall{}, false
	}
	first, last := tags[0], tags[len(tags)-1]
	name, ok := strings.CutPrefix(raw[first[0]:first[1]-1], "<function=")
	if !ok || strings.TrimSpace(name) == "" || raw[last[0]:last[1]] != "</function>" ||
		strings.TrimSpace(raw[:first[0]]) != "" || strings.TrimSpace(raw[last[1]:]) != "" {
		return XMLFunctionCall{}, false
	}
	if !validToolXMLText(raw) {
		return XMLFunctionCall{}, false
	}
	var params []XMLParameter
	if len(tags) > 2 {
		params = make([]XMLParameter, 0, len(tags)/2-1)
	}
	end := first[1]
	for i := 1; i < len(tags)-1; i += 2 {
		open, close := tags[i], tags[i+1]
		key, ok := strings.CutPrefix(raw[open[0]:open[1]-1], "<parameter=")
		if !ok || raw[close[0]:close[1]] != "</parameter>" || strings.TrimSpace(raw[end:open[0]]) != "" {
			return XMLFunctionCall{}, false
		}
		// Keep small arguments and names independent of the stream buffer.
		params = append(params, XMLParameter{Name: strings.Clone(key), Value: cloneToolXMLText(raw[open[1]:close[0]])})
		end = close[1]
	}
	if strings.TrimSpace(raw[end:last[0]]) != "" {
		return XMLFunctionCall{}, false
	}
	return XMLFunctionCall{Name: strings.Clone(name), Parameters: params}, true
}

func decodeQwenXML(raw string) (XMLFunctionCall, error) {
	xmlString := strings.TrimSpace(raw)
	var call XMLFunctionCall
	decoder := xml.NewDecoder(strings.NewReader(xmlString))
	if err := decoder.Decode(&call); err != nil {
		return XMLFunctionCall{}, err
	}
	// Decode stops after the first element. Never dispatch a partial call
	// when multiple functions or stray text share a single tool envelope.
	if !strings.HasPrefix(xmlString, "<function") || decoder.InputOffset() != int64(len(xmlString)) || strings.TrimSpace(call.Name) == "" {
		return XMLFunctionCall{}, fmt.Errorf("expected one named function in qwen tool call")
	}
	if len(call.Unexpected) != 0 || strings.TrimSpace(call.Text) != "" {
		return XMLFunctionCall{}, fmt.Errorf("expected only parameters in qwen function")
	}
	return call, nil
}

// These XML formats use the first matching declaration. A nil properties
// map has the same Get behavior as an undeclared parameter.
func toolProperties(tools []api.Tool, name string) *api.ToolPropertiesMap {
	for i := range tools {
		if tools[i].Function.Name == name {
			return tools[i].Function.Parameters.Properties
		}
	}
	return nil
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
func parseValue(raw string, paramType api.PropertyType, anyOf ...api.ToolProperty) any {
	// first remove a single leading newlines, and a single trailing newline (if
	// they exist). This follows the reference implementation
	raw = strings.TrimPrefix(raw, "\n")
	raw = strings.TrimSuffix(raw, "\n")
	return parseTypedToolValue(raw, paramType, anyOf...)
}

func parseTypedToolValue(raw string, paramType api.PropertyType, anyOf ...api.ToolProperty) any {
	// Null takes precedence over any type. Avoid case-converting an entire
	// source file or JSON argument to check for a four-letter sentinel.
	if strings.EqualFold(raw, "null") {
		return nil
	}

	// If no type is specified, default to string.
	if len(anyOf) == 0 && (len(paramType) == 0 || len(paramType) == 1 && paramType[0] == "string") {
		return raw
	}

	// Reduce anyOf branches directly to the supported conversions. Avoid a
	// temporary slice of all type names per argument. Count even duplicate
	// and unknown types for the single-boolean fallback below.
	var boolean, integer, number, array, object bool
	count := 0
	include := func(types api.PropertyType) {
		count += len(types)
		for _, t := range types {
			switch t {
			case "boolean":
				boolean = true
			case "integer":
				integer = true
			case "number":
				number = true
			case "array":
				array = true
			case "object":
				object = true
			}
		}
	}
	if len(anyOf) == 0 {
		include(paramType)
	} else {
		for i := range anyOf {
			include(anyOf[i].Type)
		}
	}

	if boolean {
		// Lowercasing maps each rune to one rune. A boolean literal can
		// have at most five, even when the input is not ASCII.
		if len(raw) <= len("false")*utf8.UTFMax {
			switch strings.ToLower(raw) {
			case "true":
				return true
			case "false":
				return false
			}
		}
		// If not a valid boolean but boolean is the only type, return false (matching reference)
		if count == 1 {
			return false
		}
	}

	// strconv copies the whole argument into its errors. Skip it for text
	// and structured values that cannot possibly be finite numbers.
	if (integer || number) && len(raw) > 0 {
		if ch := raw[0]; ch >= '0' && ch <= '9' || ch == '+' || ch == '-' || ch == '.' {
			return parseToolNumber(raw, number)
		}
	}

	// Only try the JSON decoder for a compatible container. A whitespace-
	// padded JSON null also decodes into a typed nil slice or map, with
	// arrays taking precedence as before.
	if array || object {
		token := strings.TrimLeft(raw, " \t\r\n")
		if array && (strings.HasPrefix(token, "[") || strings.HasPrefix(token, "null")) {
			var arr []any
			if decodeTypedToolJSON(raw, &arr) {
				return api.ToolArgumentNumbers(arr)
			}
		}
		if object && (strings.HasPrefix(token, "{") || strings.HasPrefix(token, "null")) {
			var obj map[string]any
			if decodeTypedToolJSON(raw, &obj) {
				return api.ToolArgumentNumbers(obj)
			}
		}
	}
	return raw
}

func parseToolNumber(raw string, allowFloat bool) any {
	// Preserve integers before any conversion to binary64. Even an exactly
	// representable power of two can be rounded on the wire by JSON's shortest
	// float formatting when it exceeds int64.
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

	// Try number (float)
	if allowFloat {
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
	}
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

const qwenXMLTagPattern = `</?(?:function|parameter)(?:\s+name="[^"<]*"|=[^<>]+)?>`

var qwenXMLTagAtStart = regexp.MustCompile("^" + qwenXMLTagPattern)

// Code arguments often contain many comparisons or HTML tags. Only run
// the structural expression at possible function and parameter tags.
// Keep both offsets inline to avoid a heap allocation for every tag.
func qwenXMLTagIndexes(raw string) [][2]int {
	var tags [][2]int
	for pos := 0; pos < len(raw); {
		i := strings.IndexByte(raw[pos:], '<')
		if i < 0 {
			break
		}
		i += pos
		pos = i + 1
		name := strings.TrimPrefix(raw[pos:], "/")
		tail, ok := strings.CutPrefix(name, "function")
		if !ok {
			tail, ok = strings.CutPrefix(name, "parameter")
		}
		if !ok {
			continue
		}
		// The standard opening and closing tags need no regular expression.
		// An angle bracket inside a name invalidates the match, leaving
		// the next '<' available to start a new tag.
		if strings.HasPrefix(tail, "=") {
			j := strings.IndexAny(tail, "<>")
			if j <= 1 || tail[j] != '>' {
				continue
			}
			tail = tail[j:]
		}
		if strings.HasPrefix(tail, ">") {
			pos = len(raw) - len(tail) + 1
			tags = append(tags, [2]int{i, pos})
			continue
		}
		if loc := qwenXMLTagAtStart.FindStringIndex(raw[i:]); loc != nil {
			pos = i + loc[1]
			tags = append(tags, [2]int{i, pos})
		}
	}
	return tags
}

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
func transformToXML(raw string, tags [][2]int) string {
	var out strings.Builder
	last, depth := 0, 0
	for _, loc := range tags {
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
