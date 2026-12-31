package parsers

import (
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/harmony"
	"github.com/ollama/ollama/internal/streamio"
)

type Parser interface {
	// Init initializes the parser with tools, optional last message for chat prefill, and think value
	// Returns processed tools if the parser needs to modify them (e.g., harmony renames them)
	Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool
	// Add processes streamed content and returns parsed content, thinking, and tool calls
	// The done flag indicates if this is the last chunk (used for draining accumulators)
	Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error)
	// PreservedTokens returns parser grammar tokens that must remain visible in
	// llama-server detokenized output for this parser to recognize boundaries.
	PreservedTokens() []string
	// ThinkingClose returns the strings any of which ends the thinking the
	// response begins with, or none when it starts in content. Answered after
	// Init, which decides that from the think value, a prefill, and the
	// parser's default.
	ThinkingClose() []string
	HasToolSupport() bool
	HasThinkingSupport() bool
}

type ParserConstructor func() Parser

type ParserRegistry struct {
	constructors map[string]ParserConstructor
}

func (r *ParserRegistry) Register(name string, constructor ParserConstructor) {
	r.constructors[name] = constructor
}

var registry = ParserRegistry{
	constructors: make(map[string]ParserConstructor),
}

func Register(name string, constructor ParserConstructor) {
	registry.Register(name, constructor)
}

func ParserForName(name string) Parser {
	if parser, ok := registry.constructors[name]; ok {
		return parser()
	}
	var p Parser

	switch name {
	case "qwen3":
		p = &Qwen3Parser{hasThinkingSupport: false, defaultThinking: false}
	case "qwen3-thinking":
		p = &Qwen3Parser{hasThinkingSupport: true, defaultThinking: true}
	case "qwen3.5":
		p = &Qwen35Parser{}
	case "ornith":
		p = &Qwen35Parser{}
	case "qwen3-coder":
		p = &Qwen3CoderParser{}
	case "qwen3-vl-instruct":
		p = &Qwen3VLParser{hasThinkingSupport: false}
	case "qwen3-vl-thinking":
		p = &Qwen3VLParser{hasThinkingSupport: true}
	case "ministral":
		p = &MinistralParser{hasThinkingSupport: false}
	case "passthrough":
		return &PassthroughParser{}
	case "harmony":
		return harmony.NewHarmonyMessageHandler()
	case "cogito":
		return &CogitoParser{}
	case "deepseek3":
		return &DeepSeek3Parser{hasThinkingSupport: true}
	case "olmo3":
		return &Olmo3Parser{}
	case "olmo3-think":
		return &Olmo3ThinkParser{}
	case "nemotron-3-nano", "nemotron-3.5-nano":
		return &Nemotron3NanoParser{}
	case "functiongemma":
		return &FunctionGemmaParser{}
	case "glm-4.7":
		return &GLM47Parser{}
	case "flint":
		return &FlintParser{}
	case "gemma4":
		return &Gemma4Parser{hasThinkingSupport: true}
	case "gemma4-no-thinking":
		return &Gemma4Parser{hasThinkingSupport: false}
	case "glm-ocr":
		return &GlmOcrParser{}
	case "lfm2":
		return &LFM2Parser{hasThinkingSupport: false}
	case "lfm2-thinking":
		return &LFM2Parser{hasThinkingSupport: true}
	case "laguna":
		return &LagunaParser{}
	case "poolside-v1":
		return &LagunaV8Parser{}
	case "cohere":
		return &CohereParser{}
	case "glimmer":
		return &GlimmerParser{}
	default:
		return nil
	}
	return p
}

type PassthroughParser struct{ utf8Tail streamUTF8Tail }

func (p *PassthroughParser) Init(tools []api.Tool, lastMessage *api.Message, thinkValue *api.ThinkValue) []api.Tool {
	p.utf8Tail = ""
	return tools // passthrough doesn't modify tools
}

func (p *PassthroughParser) Add(s string, done bool) (content string, thinking string, calls []api.ToolCall, err error) {
	return p.utf8Tail.complete(s, done), "", nil, nil
}

func (p *PassthroughParser) PreservedTokens() []string {
	return nil
}

func (p *PassthroughParser) ThinkingClose() []string {
	return nil
}

func (p *PassthroughParser) HasToolSupport() bool {
	return false
}

func (p *PassthroughParser) HasThinkingSupport() bool {
	return false
}

// JSON encodes each streamed delta separately, replacing split runes with
// U+FFFD. Hold at most three bytes until the next chunk, before looking for
// whitespace or tags. At EOF pass through any remaining bytes as before.
type streamUTF8Tail string

func (tail *streamUTF8Tail) complete(s string, done bool) string {
	if *tail != "" {
		s = string(*tail) + s
		*tail = ""
	}
	if !done {
		if i := streamio.CompleteUTF8Prefix(s); i < len(s) {
			*tail = streamUTF8Tail(strings.Clone(s[i:]))
			return s[:i]
		}
	}
	return s
}

func splitAtTag(sb *strings.Builder, tag string, trimAfter bool) (string, string) {
	before, after, found := strings.Cut(sb.String(), tag)
	if !found {
		sb.Reset()
		return before, ""
	}
	before = strings.TrimRightFunc(before, unicode.IsSpace)
	if trimAfter {
		after = strings.TrimLeftFunc(after, unicode.IsSpace)
	}
	sb.Reset()
	sb.WriteString(after)
	return before, after // return events
}

// Parse a batch by slicing the builder's immutable string. Copy the pending
// suffix only once, after all complete messages in the delta are consumed.
// When the whole buffer is pending, keep appending to it across deltas.
func keepParserSuffix(buf *strings.Builder, suffix string) {
	if len(suffix) != buf.Len() {
		buf.Reset()
		buf.WriteString(suffix)
	}
}

// Leave invalid UTF-8, replacement runes and non-XML characters to each
// format's full decoder. Qwen and GLM handle malformed text differently.
func validToolXMLText(s string) bool {
	for _, r := range s {
		if (r < ' ' && r != '\t' && r != '\n' && r != '\r') || r == utf8.RuneError || r == '\ufffe' || r == '\uffff' {
			return false
		}
	}
	return true
}

// Detach a field from the stream buffer, folding CR and CRLF in character
// data to LF as encoding/xml does. This does not apply to escaped attributes.
func cloneToolXMLText(s string) string {
	i := strings.IndexByte(s, '\r')
	if i < 0 {
		return strings.Clone(s)
	}
	var b strings.Builder
	b.Grow(len(s))
	for i >= 0 {
		b.WriteString(s[:i])
		b.WriteByte('\n')
		s = strings.TrimPrefix(s[i+1:], "\n")
		i = strings.IndexByte(s, '\r')
	}
	b.WriteString(s)
	return b.String()
}

// appendToolDelta appends a chunk and reports whether the parser is still
// waiting for a closing tag. The old bytes were already scanned in the
// preceding Add; only their last len(tag)-1 bytes can start a split tag.
// The caller always runs its normal parser on the final chunk.
func appendToolDelta(buf *strings.Builder, s string, waiting bool, tag string) bool {
	before := buf.Len()
	buf.WriteString(s)
	if !waiting || tag == "" {
		return false
	}
	// A newly completed tag must end in this delta. Most tool arguments
	// contain no such byte, so skip even the split-tag overlap search.
	return strings.IndexByte(s, tag[len(tag)-1]) < 0 || !strings.Contains(buf.String()[max(0, before-len(tag)+1):], tag)
}

// valueTagScan recognizes wrapper endings outside a raw XML-like tool
// argument. Callers only need to scan when a possible ending arrives.
type valueTagScan struct {
	offset  int
	inValue bool
}

func (s *valueTagScan) closeIndex(raw, valueOpen, valueClose, wrapperClose string) int {
	for {
		idx := strings.Index(raw[s.offset:], wrapperClose)
		if idx < 0 {
			return -1
		}
		idx += s.offset
		chunk := raw[s.offset:idx]
		// Only an opener after the last closer can leave a value open.
		// A large argument usually ends just before the wrapper closes.
		if close := strings.LastIndex(chunk, valueClose); close >= 0 {
			s.inValue = strings.Contains(chunk[close+1:], valueOpen)
		} else if strings.Contains(chunk, valueOpen) {
			s.inValue = true
		}
		if !s.inValue {
			return idx
		}
		s.offset = idx + len(wrapperClose)
	}
}

// overlap returns the longest overlap between the suffix of s and the prefix of delim
func overlap(s, delim string) int {
	max := min(len(delim), len(s))
	for i := max; i > 0; i-- {
		if strings.HasSuffix(s, delim[:i]) {
			return i
		}
	}
	return 0
}

// trailingWhitespaceLen returns the length in bytes of trailing whitespace in s
func trailingWhitespaceLen(s string) int {
	remaining := s
	total := 0
	for len(remaining) > 0 {
		r, size := utf8.DecodeLastRuneInString(remaining)
		// if it's an invalid utf8 rune, assume it isn't whitespace
		if r == utf8.RuneError && size == 1 {
			break
		}
		if !unicode.IsSpace(r) {
			break
		}
		total += size
		remaining = remaining[:len(remaining)-size]
	}
	return total
}
