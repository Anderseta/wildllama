package api

import (
	"bytes"
	"encoding/json"
	"fmt"
	"iter"
	"log/slog"
	"math"
	"os"
	"reflect"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/buger/jsonparser"
	"github.com/google/uuid"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/internal/orderedmap"
	"github.com/ollama/ollama/types/model"
)

// StatusError is an error with an HTTP status code and message.
type StatusError struct {
	StatusCode   int
	Status       string
	ErrorMessage string `json:"error"`
}

func (e StatusError) Error() string {
	switch {
	case e.Status != "" && e.ErrorMessage != "":
		return fmt.Sprintf("%s: %s", e.Status, e.ErrorMessage)
	case e.Status != "":
		return e.Status
	case e.ErrorMessage != "":
		return e.ErrorMessage
	default:
		// this should not happen
		return "something went wrong, please see the ollama server logs for details"
	}
}

type AuthorizationError struct {
	StatusCode int
	Status     string
	SigninURL  string `json:"signin_url"`
}

func (e AuthorizationError) Error() string {
	if e.Status != "" {
		return e.Status
	}
	return "something went wrong, please see the ollama server logs for details"
}

// ImageData represents the raw binary data of an image file.
type ImageData []byte

// GenerateRequest describes a request sent by [Client.Generate]. While you
// have to specify the Model and Prompt fields, all the other fields have
// reasonable defaults for basic uses.
type GenerateRequest struct {
	// Model is the model name; it should be a name familiar to Ollama from
	// the library at https://ollama.com/library
	Model string `json:"model"`

	// Runner selects a runner variant from a manifest list.
	Runner string `json:"runner,omitempty"`

	// Prompt is the textual prompt to send to the model.
	Prompt string `json:"prompt"`

	// Suffix is the text that comes after the inserted text.
	Suffix string `json:"suffix"`

	// System overrides the model's default system message/prompt.
	System string `json:"system"`

	// Template overrides the model's default prompt template.
	Template string `json:"template"`

	// Context is the context parameter returned from a previous call to
	// [Client.Generate]. It can be used to keep a short conversational memory.
	Context []int `json:"context,omitempty"`

	// Stream specifies whether the response is streaming; it is true by default.
	Stream *bool `json:"stream,omitempty"`

	// Raw set to true means that no formatting will be applied to the prompt.
	Raw bool `json:"raw,omitempty"`

	// Format specifies the format to return a response in.
	Format json.RawMessage `json:"format,omitempty"`

	// KeepAlive controls how long the model will stay loaded in memory following
	// this request.
	KeepAlive *Duration `json:"keep_alive,omitempty"`

	// Images is an optional list of raw image bytes accompanying this
	// request, for multimodal models.
	Images []ImageData `json:"images,omitempty"`

	// Options lists model-specific options. For example, temperature can be
	// set through this field, if the model supports it.
	Options map[string]any `json:"options"`

	// Think controls whether thinking/reasoning models will think before
	// responding. Can be a boolean (true/false) or a model-defined thinking level.
	// Needs to be a pointer so we can distinguish between false (request that
	// thinking _not_ be used) and unset (use the old behavior
	// before this option was introduced)
	Think *ThinkValue `json:"think,omitempty"`

	// Truncate is a boolean that, when set to true, truncates the chat history messages
	// if the rendered prompt exceeds the context length limit.
	Truncate *bool `json:"truncate,omitempty"`

	// Shift is a boolean that, when set to true, shifts the chat history
	// when hitting the context length limit instead of erroring.
	Shift *bool `json:"shift,omitempty"`

	// DebugRenderOnly is a debug option that, when set to true, returns the rendered
	// template instead of calling the model.
	DebugRenderOnly bool `json:"_debug_render_only,omitempty"`

	// Logprobs specifies whether to return log probabilities of the output tokens.
	Logprobs bool `json:"logprobs,omitempty"`

	// TopLogprobs is the number of most likely tokens to return at each token position,
	// each with an associated log probability. Only applies when Logprobs is true.
	// Valid values are 0-20. Default is 0 (only return the selected token's logprob).
	TopLogprobs int `json:"top_logprobs,omitempty"`
}

// ChatRequest describes a request sent by [Client.Chat].
type ChatRequest struct {
	// Model is the model name, as in [GenerateRequest].
	Model string `json:"model"`

	// Runner selects a runner variant from a manifest list.
	Runner string `json:"runner,omitempty"`

	// Messages is the messages of the chat - can be used to keep a chat memory.
	Messages []Message `json:"messages"`

	// Stream enables streaming of returned responses; true by default.
	Stream *bool `json:"stream,omitempty"`

	// Format is the format to return the response in (e.g. "json").
	Format json.RawMessage `json:"format,omitempty"`

	// KeepAlive controls how long the model will stay loaded into memory
	// following the request.
	KeepAlive *Duration `json:"keep_alive,omitempty"`

	// Tools is an optional list of tools the model has access to.
	Tools `json:"tools,omitempty"`

	// Options lists model-specific options.
	Options map[string]any `json:"options"`

	// Think controls whether thinking/reasoning models will think before
	// responding. Can be a boolean (true/false) or a model-defined thinking level.
	Think *ThinkValue `json:"think,omitempty"`

	// Truncate is a boolean that, when set to true, truncates the chat history messages
	// if the rendered prompt exceeds the context length limit.
	Truncate *bool `json:"truncate,omitempty"`

	// Shift is a boolean that, when set to true, shifts the chat history
	// when hitting the context length limit instead of erroring.
	Shift *bool `json:"shift,omitempty"`

	// DebugRenderOnly is a debug option that, when set to true, returns the rendered
	// template instead of calling the model.
	DebugRenderOnly bool `json:"_debug_render_only,omitempty"`

	// Logprobs specifies whether to return log probabilities of the output tokens.
	Logprobs bool `json:"logprobs,omitempty"`

	// TopLogprobs is the number of most likely tokens to return at each token position,
	// each with an associated log probability. Only applies when Logprobs is true.
	// Valid values are 0-20. Default is 0 (only return the selected token's logprob).
	TopLogprobs int `json:"top_logprobs,omitempty"`
}

type Tools []Tool

func (t Tools) String() string {
	bts, _ := json.Marshal(t)
	return string(bts)
}

func (t Tool) String() string {
	bts, _ := json.Marshal(t)
	return string(bts)
}

// Message is a single message in a chat sequence. The message contains the
// role ("system", "user", or "assistant"), the content and an optional list
// of images.
type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
	// Thinking contains the text that was inside thinking tags in the
	// original model output when ChatRequest.Think is enabled.
	Thinking   string      `json:"thinking,omitempty"`
	Images     []ImageData `json:"images,omitempty"`
	ToolCalls  []ToolCall  `json:"tool_calls,omitempty"`
	ToolName   string      `json:"tool_name,omitempty"`
	ToolCallID string      `json:"tool_call_id,omitempty"`
}

func (m *Message) UnmarshalJSON(b []byte) error {
	if plain, ok := plainMessage(b); ok {
		*m = plain
		return nil
	}
	if len(b) >= 4096 {
		if turn, ok := imageTurn(b); ok {
			*m = turn
			return nil
		}
	}
	if turn, ok := replayStringTurn(b); ok {
		*m = turn
		return nil
	}
	type Alias Message
	var a Alias
	if err := json.Unmarshal(b, &a); err != nil {
		return err
	}

	*m = Message(a)
	m.Role = strings.ToLower(m.Role)
	return nil
}

// Tool results and retained reasoning can dominate the history in a coding
// session. Read the compact string fields in any order, including sorted
// clients. Defer allocating the message until the whole layout is known.
// Nested calls, media, duplicate keys and other encodings use the decoder.
func replayStringTurn(b []byte) (Message, bool) {
	if len(b) < 4 || b[0] != '{' || b[len(b)-2] != '"' || b[len(b)-1] != '}' {
		return Message{}, false
	}
	var role, content, thinking, name, id []byte
	b = b[1 : len(b)-1]
	for {
		if len(b) < 5 || b[0] != '"' {
			return Message{}, false
		}
		end := bytes.IndexByte(b[1:], '"') + 1
		if end == 0 || end+2 >= len(b) || b[end+1] != ':' || b[end+2] != '"' {
			return Message{}, false
		}
		var dst *[]byte
		switch string(b[1:end]) {
		case "role":
			dst = &role
		case "content":
			dst = &content
		case "thinking":
			dst = &thinking
		case "tool_name":
			dst = &name
		case "tool_call_id":
			dst = &id
		default:
			return Message{}, false
		}
		if *dst != nil {
			return Message{}, false
		}
		b = b[end+3:]
		n := replayStringEnd(b, 0)
		if n < 0 || n == len(b) {
			return Message{}, false
		}
		*dst, b = b[:n], b[n+1:]
		if len(b) == 0 {
			break
		}
		if b[0] != ',' {
			return Message{}, false
		}
		b = b[1:]
	}
	var m Message
	switch string(role) {
	case "tool":
		m.Role = "tool"
	case "assistant":
		m.Role = "assistant"
	default:
		return Message{}, false
	}
	// Keep the two short identifiers together, separate from potentially
	// large file contents. Unusual IDs use the standard string decoder.
	if len(name)+len(id) > 512 || bytes.IndexByte(name, '\\') >= 0 || bytes.IndexByte(id, '\\') >= 0 {
		return Message{}, false
	}
	keys := string(name) + string(id)
	m.ToolName, m.ToolCallID = keys[:len(name)], keys[len(name):]
	var err error
	if m.Content, err = replayText(content); err != nil {
		return Message{}, false
	}
	if m.Thinking, err = replayText(thinking); err != nil {
		return Message{}, false
	}
	return m, true
}

// Return the first unescaped quote or end of input, and reject text
// outside the escape set that replayText supports.
func replayStringEnd(b []byte, first int) int {
	for i := first; i < len(b); i++ {
		switch b[i] {
		case '"':
			if utf8.Valid(b[:i]) {
				return i
			}
			return -1
		case '\\':
			i++
			if i == len(b) {
				return -1
			}
			switch b[i] {
			case '"', '\\', '/', 'b', 'f', 'n', 'r', 't':
			case 'u':
				if _, ok := replayHTMLByte(b[i+1:]); !ok {
					return -1
				}
				i += 4
			default:
				return -1
			}
		default:
			if b[i] < ' ' {
				return -1
			}
		}
	}
	if !utf8.Valid(b) {
		return -1
	}
	return len(b)
}

// Most chat turns are just a standard role and text. Some clients sort
// object keys and emit content first. Extensions and uncommon escape
// sequences belong to the standard decoder.
func plainMessage(b []byte) (Message, bool) {
	const user, assistant, system = `{"role":"user","content":"`, `{"role":"assistant","content":"`, `{"role":"system","content":"`
	const prefix = `{"content":"`
	b, ok := bytes.CutSuffix(b, []byte(`"}`))
	if !ok {
		return Message{}, false
	}
	var role string
	var content []byte
	switch {
	case bytes.HasPrefix(b, []byte(user)):
		role, content = "user", b[len(user):]
	case bytes.HasPrefix(b, []byte(assistant)):
		role, content = "assistant", b[len(assistant):]
	case bytes.HasPrefix(b, []byte(system)):
		role, content = "system", b[len(system):]
	case bytes.HasPrefix(b, []byte(prefix)):
		const userEnd, assistantEnd, systemEnd = `","role":"user`, `","role":"assistant`, `","role":"system`
		text := b[len(prefix):]
		switch {
		case bytes.HasSuffix(text, []byte(userEnd)):
			role, content = "user", text[:len(text)-len(userEnd)]
		case bytes.HasSuffix(text, []byte(assistantEnd)):
			role, content = "assistant", text[:len(text)-len(assistantEnd)]
		case bytes.HasSuffix(text, []byte(systemEnd)):
			role, content = "system", text[:len(text)-len(systemEnd)]
		default:
			return Message{}, false
		}
	default:
		return Message{}, false
	}
	first := plainTextEnd(content)
	if first != len(content) {
		if content[first] != '\\' {
			return Message{}, false
		}
		return escapedPlainMessage(role, content, first)
	}
	if !utf8.Valid(content) {
		return Message{}, false
	}
	return Message{Role: role, Content: string(content)}, true
}

func plainTextEnd(text []byte) int {
	for i, c := range text {
		if c < 0x20 || c == '"' || c == '\\' {
			return i
		}
	}
	return len(text)
}

// Code and multiline prompts often have hundreds of escaped quotes,
// tabs and newlines. Check the entire string boundary before allocating
// so that an extra field can never become part of the message text.
func escapedPlainMessage(role string, content []byte, first int) (Message, bool) {
	if replayStringEnd(content, first) != len(content) {
		return Message{}, false
	}
	text, err := replayText(content)
	if err != nil {
		return Message{}, false
	}
	return Message{Role: role, Content: text}, true
}

// encoding/json escapes these ASCII characters even in ordinary code.
// Leave other Unicode escapes, including surrogate pairs, to encoding/json.
func replayHTMLByte(hex []byte) (byte, bool) {
	if len(hex) >= 4 {
		switch string(hex[:4]) {
		case "003c", "003C":
			return '<', true
		case "003e", "003E":
			return '>', true
		case "0026":
			return '&', true
		}
	}
	return 0, false
}

// Both callers supply a checked string body with only common escapes.
// Decode large patches directly into owned storage instead of allocating
// a full scratch buffer and then copying the whole document into a string.
func replayText(raw []byte) (string, error) {
	if len(raw) == 0 {
		return "", nil
	}
	if len(raw) <= 512 {
		var scratch [512]byte
		text, err := jsonparser.Unescape(raw, scratch[:])
		return string(text), err
	}
	i := bytes.IndexByte(raw, '\\')
	if i < 0 {
		return string(raw), nil
	}
	var out strings.Builder
	out.Grow(len(raw))
	for i >= 0 {
		if i+1 == len(raw) {
			return "", jsonparser.MalformedStringEscapeError
		}
		out.Write(raw[:i])
		switch c := raw[i+1]; c {
		case '"', '/', '\\':
			out.WriteByte(c)
		case 'b':
			out.WriteByte('\b')
		case 'f':
			out.WriteByte('\f')
		case 'n':
			out.WriteByte('\n')
		case 'r':
			out.WriteByte('\r')
		case 't':
			out.WriteByte('\t')
		case 'u':
			b, ok := replayHTMLByte(raw[i+2:])
			if !ok {
				return "", jsonparser.MalformedStringEscapeError
			}
			out.WriteByte(b)
			i += 4
		default:
			return "", jsonparser.MalformedStringEscapeError
		}
		raw = raw[i+2:]
		i = bytes.IndexByte(raw, '\\')
	}
	out.Write(raw)
	return out.String(), nil
}

type ToolCall struct {
	ID       string           `json:"id,omitempty"`
	Function ToolCallFunction `json:"function"`
}

type ToolCallFunction struct {
	Index     int                       `json:"index"`
	Name      string                    `json:"name"`
	Arguments ToolCallFunctionArguments `json:"arguments"`
}

// ToolCallFunctionArguments holds tool call arguments in insertion order.
type ToolCallFunctionArguments struct {
	om *orderedmap.Map[string, any]
}

// NewToolCallFunctionArguments creates a new empty ToolCallFunctionArguments.
func NewToolCallFunctionArguments() ToolCallFunctionArguments {
	return ToolCallFunctionArguments{om: orderedmap.New[string, any]()}
}

// Get retrieves a value by key.
func (t *ToolCallFunctionArguments) Get(key string) (any, bool) {
	if t == nil || t.om == nil {
		return nil, false
	}
	return t.om.Get(key)
}

// Set sets a key-value pair, preserving insertion order.
func (t *ToolCallFunctionArguments) Set(key string, value any) {
	if t == nil {
		return
	}
	if t.om == nil {
		t.om = orderedmap.New[string, any]()
	}
	t.om.Set(key, value)
}

// Len returns the number of arguments.
func (t *ToolCallFunctionArguments) Len() int {
	if t == nil || t.om == nil {
		return 0
	}
	return t.om.Len()
}

// All returns an iterator over all key-value pairs in insertion order.
func (t *ToolCallFunctionArguments) All() iter.Seq2[string, any] {
	if t == nil || t.om == nil {
		return func(yield func(string, any) bool) {}
	}
	return t.om.All()
}

// ToMap returns a regular map (order not preserved).
func (t *ToolCallFunctionArguments) ToMap() map[string]any {
	if t == nil || t.om == nil {
		return nil
	}
	return t.om.ToMap()
}

func (t *ToolCallFunctionArguments) String() string {
	if t == nil || t.om == nil {
		return "{}"
	}
	bts, _ := t.MarshalJSON()
	return string(bts)
}

func (t *ToolCallFunctionArguments) UnmarshalJSON(data []byte) error {
	if args, ok := replayToolArguments(data); ok {
		t.om = args
		return nil
	}
	if bytes.Equal(bytes.TrimSpace(data), []byte("null")) {
		t.om = orderedmap.New[string, any]()
		return json.Unmarshal(data, t.om)
	}
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.UseNumber()
	open, err := dec.Token()
	if err != nil {
		return err
	}
	if open != json.Delim('{') {
		return fmt.Errorf("tool arguments must be a JSON object")
	}
	args := orderedmap.New[string, any]()
	for dec.More() {
		key, err := dec.Token()
		if err != nil {
			return err
		}
		name, ok := key.(string)
		if !ok {
			return fmt.Errorf("expected a tool argument name")
		}
		if _, exists := args.Get(name); exists {
			return fmt.Errorf("duplicate tool argument name")
		}
		var value any
		if err := dec.Decode(&value); err != nil {
			return err
		}
		args.Set(name, ToolArgumentNumbers(value))
	}
	if _, err := dec.Token(); err != nil {
		return err
	}
	if len(bytes.TrimSpace(data[dec.InputOffset():])) != 0 {
		return fmt.Errorf("unexpected data after tool arguments")
	}
	t.om = args
	return nil
}

// Read replayed arguments from validated input, including common batches of
// edits such as {"files":[{"path":...,"code":...}]}. A streaming decoder
// otherwise grows a second buffer as large as the entire batch. Keep
// encoding/json for Unicode replacement semantics and all error diagnostics.
func replayToolArguments(data []byte) (*orderedmap.Map[string, any], bool) {
	if len(data) < 2 || data[0] != '{' || !utf8.Valid(data) || !json.Valid(data) {
		return nil, false
	}
	// Check the keys too: ObjectEach unescapes them before the callback.
	if start := bytes.Index(data, []byte(`\u`)); start >= 0 {
		for i := start; i+1 < len(data); i++ {
			if data[i] == '\\' && data[i+1] == 'u' {
				if _, ok := replayHTMLByte(data[i+2:]); !ok {
					return nil, false
				}
				i += 5
			}
		}
	}

	args := orderedmap.New[string, any]()
	err := jsonparser.ObjectEach(data, func(key, raw []byte, kind jsonparser.ValueType, _ int) error {
		value, err := replayToolValue(raw, kind, 0)
		if err != nil {
			return err
		}
		// The map is private until the entire call succeeds. Detect a
		// duplicate from the insertion instead of looking up each key twice.
		n := args.Len()
		args.Set(string(key), value)
		if args.Len() == n {
			return jsonparser.MalformedObjectError
		}
		return nil
	})
	return args, err == nil
}

// jsonparser finds a container's end before visiting its members. Bound
// rescanning and recursion, falling back to the regular decoder for deeper
// values. Only top-level names are ordered and required to be unique.
func replayToolValue(raw []byte, kind jsonparser.ValueType, depth int) (any, error) {
	switch kind {
	case jsonparser.String:
		return replayText(raw)
	case jsonparser.Number:
		// Short unsigned integer literals fit exactly in binary64. Avoid an
		// owned json.Number for common offsets, counts and timeouts. Signed
		// zero, exponents and high precision still use the normal conversion.
		if len(raw) < 16 {
			var n uint64
			for _, digit := range raw {
				if digit < '0' || digit > '9' {
					return ToolArgumentNumbers(json.Number(raw)), nil
				}
				n = n*10 + uint64(digit-'0')
			}
			return float64(n), nil
		}
		return ToolArgumentNumbers(json.Number(raw)), nil
	case jsonparser.Boolean:
		return raw[0] == 't', nil
	case jsonparser.Null:
		return nil, nil
	}
	if depth >= 4 {
		return nil, jsonparser.MalformedObjectError
	}
	switch kind {
	case jsonparser.Object:
		fields := make(map[string]any)
		err := jsonparser.ObjectEach(raw, func(key, value []byte, typ jsonparser.ValueType, _ int) error {
			v, err := replayToolValue(value, typ, depth+1)
			if err == nil {
				fields[string(key)] = v
			}
			return err
		})
		return fields, err
	case jsonparser.Array:
		items := []any{}
		var childErr error
		_, err := jsonparser.ArrayEach(raw, func(value []byte, typ jsonparser.ValueType, _ int, _ error) {
			if childErr != nil {
				return
			}
			v, err := replayToolValue(value, typ, depth+1)
			if err != nil {
				childErr = err
				return
			}
			items = append(items, v)
		})
		if err != nil {
			return nil, err
		}
		return items, childErr
	default:
		return nil, jsonparser.MalformedObjectError
	}
}

// ToolArgumentNumbers normalizes values decoded with json.Decoder.UseNumber
// for tool calls and replay. It keeps ordinary numbers as float64 and retains
// high-precision literals. Nested slices and maps are updated in place.
func ToolArgumentNumbers(value any) any {
	switch v := value.(type) {
	case json.Number:
		s := v.String()
		if len(s) >= 16 && !strings.ContainsAny(s, ".eE") {
			const safeInteger = 1<<53 - 1
			if i, err := v.Int64(); err == nil {
				if i < -safeInteger || i > safeInteger {
					return i
				}
			} else if u, err := strconv.ParseUint(s, 10, 64); err == nil {
				return u
			} else {
				return v
			}
		}
		if f, err := v.Float64(); err == nil {
			// A seed or ID can also arrive as a decimal or in scientific
			// notation. Retain the original JSON number if binary64 would
			// round a long mantissa or underflow a nonzero value.
			const smallestNormal = 0x1p-1022
			tiny := math.Abs(f) < smallestNormal
			if (len(s) >= 16 || tiny) && strings.ContainsAny(s, ".eE") {
				mantissa := s
				if i := strings.IndexAny(s, "eE"); i >= 0 {
					mantissa = s[:i]
				}
				digits := strings.Trim(mantissa, "-0.")
				significant := len(digits) - strings.Count(digits, ".")
				if significant > 0 && (significant >= 16 || tiny) && strconv.FormatFloat(f, 'g', -1, 64) != s {
					return v
				}
			}
			return f
		}
		return v
	case []any:
		for i, item := range v {
			v[i] = ToolArgumentNumbers(item)
		}
	case map[string]any:
		for key, item := range v {
			v[key] = ToolArgumentNumbers(item)
		}
	}
	return value
}

func (t ToolCallFunctionArguments) MarshalJSON() ([]byte, error) {
	if t.om == nil {
		return []byte("{}"), nil
	}
	return t.om.MarshalJSON()
}

type Tool struct {
	Type     string       `json:"type"`
	Items    any          `json:"items,omitempty"`
	Function ToolFunction `json:"function"`
}

// PropertyType can be either a string or an array of strings
type PropertyType []string

// UnmarshalJSON implements the json.Unmarshaler interface
func (pt *PropertyType) UnmarshalJSON(data []byte) error {
	// Try to unmarshal as a string first
	var s string
	if err := json.Unmarshal(data, &s); err == nil {
		*pt = []string{s}
		return nil
	}

	// If that fails, try to unmarshal as an array of strings
	var a []string
	if err := json.Unmarshal(data, &a); err != nil {
		return err
	}
	*pt = a
	return nil
}

// MarshalJSON implements the json.Marshaler interface
func (pt PropertyType) MarshalJSON() ([]byte, error) {
	if len(pt) == 1 {
		// If there's only one type, marshal as a string
		return json.Marshal(pt[0])
	}
	// Otherwise marshal as an array
	return json.Marshal([]string(pt))
}

// String returns a string representation of the PropertyType
func (pt PropertyType) String() string {
	if len(pt) == 0 {
		return ""
	}
	if len(pt) == 1 {
		return pt[0]
	}
	return fmt.Sprintf("%v", []string(pt))
}

// ToolPropertiesMap holds tool properties in insertion order.
type ToolPropertiesMap struct {
	om *orderedmap.Map[string, ToolProperty]
}

// NewToolPropertiesMap creates a new empty ToolPropertiesMap.
func NewToolPropertiesMap() *ToolPropertiesMap {
	return &ToolPropertiesMap{om: orderedmap.New[string, ToolProperty]()}
}

// Get retrieves a property by name.
func (t *ToolPropertiesMap) Get(key string) (ToolProperty, bool) {
	if t == nil || t.om == nil {
		return ToolProperty{}, false
	}
	return t.om.Get(key)
}

// Set sets a property, preserving insertion order.
func (t *ToolPropertiesMap) Set(key string, value ToolProperty) {
	if t == nil {
		return
	}
	if t.om == nil {
		t.om = orderedmap.New[string, ToolProperty]()
	}
	t.om.Set(key, value)
}

// Len returns the number of properties.
func (t *ToolPropertiesMap) Len() int {
	if t == nil || t.om == nil {
		return 0
	}
	return t.om.Len()
}

// All returns an iterator over all properties in insertion order.
func (t *ToolPropertiesMap) All() iter.Seq2[string, ToolProperty] {
	if t == nil || t.om == nil {
		return func(yield func(string, ToolProperty) bool) {}
	}
	return t.om.All()
}

// ToMap returns a regular map (order not preserved).
func (t *ToolPropertiesMap) ToMap() map[string]ToolProperty {
	if t == nil || t.om == nil {
		return nil
	}
	return t.om.ToMap()
}

func (t ToolPropertiesMap) MarshalJSON() ([]byte, error) {
	if t.om == nil {
		return []byte("null"), nil
	}
	return t.om.MarshalJSON()
}

func (t *ToolPropertiesMap) UnmarshalJSON(data []byte) error {
	var properties orderedmap.Map[string, ToolProperty]
	if err := properties.UnmarshalJSON(data); err != nil {
		return err
	}
	t.om = &properties
	return nil
}

type ToolProperty struct {
	AnyOf       []ToolProperty     `json:"anyOf,omitempty"`
	Type        PropertyType       `json:"type,omitempty"`
	Items       any                `json:"items,omitempty"`
	Description string             `json:"description,omitempty"`
	Enum        []any              `json:"enum,omitempty"`
	Properties  *ToolPropertiesMap `json:"properties,omitempty"`
	Required    []string           `json:"required,omitempty"`
}

// ToTypeScriptType converts a ToolProperty to a TypeScript type string
func (tp ToolProperty) ToTypeScriptType() string {
	if len(tp.AnyOf) > 0 {
		var types []string
		for _, anyOf := range tp.AnyOf {
			types = append(types, anyOf.ToTypeScriptType())
		}
		return strings.Join(types, " | ")
	}

	if len(tp.Type) == 0 {
		return "any"
	}

	if len(tp.Type) == 1 {
		return mapToTypeScriptType(tp.Type[0])
	}

	var types []string
	for _, t := range tp.Type {
		types = append(types, mapToTypeScriptType(t))
	}
	return strings.Join(types, " | ")
}

// mapToTypeScriptType maps JSON Schema types to TypeScript types
func mapToTypeScriptType(jsonType string) string {
	switch jsonType {
	case "string":
		return "string"
	case "number", "integer":
		return "number"
	case "boolean":
		return "boolean"
	case "array":
		return "any[]"
	case "object":
		return "Record<string, any>"
	case "null":
		return "null"
	default:
		return "any"
	}
}

type ToolFunctionParameters struct {
	Type       string             `json:"type"`
	Defs       any                `json:"$defs,omitempty"`
	Items      any                `json:"items,omitempty"`
	Required   []string           `json:"required,omitempty"`
	Properties *ToolPropertiesMap `json:"properties"`
}

func (t *ToolFunctionParameters) String() string {
	bts, _ := json.Marshal(t)
	return string(bts)
}

type ToolFunction struct {
	Name        string                 `json:"name"`
	Description string                 `json:"description,omitempty"`
	Parameters  ToolFunctionParameters `json:"parameters"`
}

func (t *ToolFunction) String() string {
	bts, _ := json.Marshal(t)
	return string(bts)
}

// TokenLogprob represents log probability information for a single token alternative.
type TokenLogprob struct {
	// Token is the text representation of the token.
	Token string `json:"token"`

	// Logprob is the log probability of this token.
	Logprob float64 `json:"logprob"`

	// Bytes contains the raw byte representation of the token
	Bytes []int `json:"bytes,omitempty"`
}

// Logprob contains log probability information for a generated token.
type Logprob struct {
	TokenLogprob

	// TopLogprobs contains the most likely tokens and their log probabilities
	// at this position, if requested via TopLogprobs parameter.
	TopLogprobs []TokenLogprob `json:"top_logprobs,omitempty"`
}

// PromptProgress reports actual native prompt evaluation, before generation.
// Cached and processed count different parts of Total; neither is output tokens.
type PromptProgress struct {
	Total     int     `json:"total"`
	Cached    int     `json:"cached"`
	Processed int     `json:"processed"`
	ElapsedMS float64 `json:"elapsed_ms"`
}

// GenerationProgress reports real output that is still being parsed or buffered.
// It contains no partial tool arguments and does not authorize tool execution.
type GenerationProgress struct {
	Phase string `json:"phase"`
}

// ChatResponse is the response returned by [Client.Chat]. Its fields are
// similar to [GenerateResponse].
type ChatResponse struct {
	PromptProgress     *PromptProgress     `json:"prompt_progress,omitempty"`
	GenerationProgress *GenerationProgress `json:"generation_progress,omitempty"`
	// Model is the model name that generated the response.
	Model string `json:"model"`

	// RemoteModel is the name of the upstream model that generated the response.
	RemoteModel string `json:"remote_model,omitempty"`

	// RemoteHost is the URL of the upstream Ollama host that generated the response.
	RemoteHost string `json:"remote_host,omitempty"`

	// CreatedAt is the timestamp of the response.
	CreatedAt time.Time `json:"created_at"`

	// Message contains the message or part of a message from the model.
	Message Message `json:"message"`

	// Done specifies if the response is complete.
	Done bool `json:"done"`

	// DoneReason is the reason the model stopped generating text.
	DoneReason string `json:"done_reason,omitempty"`

	// ToolCallsTruncated indicates that an incomplete batch of tool calls was
	// discarded after reaching the output limit. That batch returns no tool calls.
	ToolCallsTruncated bool `json:"tool_calls_truncated,omitempty"`

	DebugInfo *DebugInfo `json:"_debug_info,omitempty"`

	// Logprobs contains log probability information for the generated tokens,
	// if requested via the Logprobs parameter.
	Logprobs []Logprob `json:"logprobs,omitempty"`

	Metrics
}

// DebugInfo contains debug information for template rendering
type DebugInfo struct {
	RenderedTemplate string `json:"rendered_template"`
	ImageCount       int    `json:"image_count,omitempty"`
}

// PromptCacheReuse describes the native runner's decision before evaluating the prompt.
type PromptCacheReuse struct {
	Reason         string `json:"reason"`
	RetainedTokens int    `json:"retained_tokens"`
	MatchedTokens  int    `json:"matched_tokens"`
}

type Metrics struct {
	// GPUFirst contains optional native diagnostics. Shared counters can include
	// concurrent requests; the payload reports its scope and lifetime peaks.
	GPUFirst                  json.RawMessage   `json:"gpu_first,omitempty"`
	SpeculativeDraftTokens    *int              `json:"speculative_draft_tokens,omitempty"`
	SpeculativeAcceptedTokens *int              `json:"speculative_accepted_tokens,omitempty"`
	TotalDuration             time.Duration     `json:"total_duration,omitempty"`
	LoadDuration              time.Duration     `json:"load_duration,omitempty"`
	PromptEvalCount           int               `json:"prompt_eval_count,omitempty"`
	PromptEvalCachedCount     *int              `json:"prompt_eval_cached_count,omitempty"`
	PromptCacheReuse          *PromptCacheReuse `json:"prompt_cache_reuse,omitempty"`
	PromptEvalDuration        time.Duration     `json:"prompt_eval_duration,omitempty"`
	EvalCount                 int               `json:"eval_count,omitempty"`
	EvalDuration              time.Duration     `json:"eval_duration,omitempty"`
}

// Options specified in [GenerateRequest].  If you add a new option here, also
// add it to the API docs.
type Options struct {
	Runner
	BackendSampling     *bool `json:"backend_sampling,omitempty"`
	SpeculativeAdaptive *bool `json:"speculative_adaptive,omitempty"`
	ReasoningBudget     *int  `json:"reasoning_budget,omitempty"`

	// Predict options used at runtime
	NumKeep          int      `json:"num_keep,omitempty"`
	Seed             int      `json:"seed,omitempty"`
	NumPredict       int      `json:"num_predict,omitempty"`
	TopK             int      `json:"top_k,omitempty"`
	TopP             float32  `json:"top_p,omitempty"`
	MinP             float32  `json:"min_p,omitempty"`
	TypicalP         float32  `json:"typical_p,omitempty"` // Deprecated: rejected as a model parameter; still accepted per request with a warning
	RepeatLastN      int      `json:"repeat_last_n,omitempty"`
	Temperature      float32  `json:"temperature,omitempty"`
	RepeatPenalty    float32  `json:"repeat_penalty,omitempty"`
	PresencePenalty  float32  `json:"presence_penalty,omitempty"`
	FrequencyPenalty float32  `json:"frequency_penalty,omitempty"`
	Stop             []string `json:"stop,omitempty"`
}

// Runner options which must be set when the model is loaded into memory
type Runner struct {
	HostKVRecovery       bool              `json:"-"` // transient placement after GPU KV exhaustion
	OriginalUbatch       *int              `json:"-"` // reuse a smaller physical batch for this exact profile until unload
	KVCacheInitialTokens *int              `json:"kv_cache_initial_tokens,omitempty"`
	MOERuntime           *bool             `json:"moe_runtime,omitempty"`
	GPUExclusive         *bool             `json:"gpu_exclusive,omitempty"`
	GPUDiagnostics       *bool             `json:"gpu_diagnostics,omitempty"`
	GPUVRAMLimitMiB      *int              `json:"gpu_vram_limit_mib,omitempty"`
	SpeculativeType      string            `json:"speculative_type,omitempty"`
	RunnerEnv            map[string]string `json:"runner_env,omitempty"`
	NumUbatch            int               `json:"num_ubatch,omitempty"`
	MoeRAMLimitMiB       *int              `json:"moe_ram_limit_mib,omitempty"`
	NumCtx               int               `json:"num_ctx,omitempty"`
	NumBatch             int               `json:"num_batch,omitempty"`
	NumGPU               int               `json:"num_gpu,omitempty"`
	MainGPU              *int              `json:"main_gpu,omitempty"`
	UseMMap              *bool             `json:"use_mmap,omitempty"`
	NumThread            int               `json:"num_thread,omitempty"`
	DraftNumPredict      int               `json:"draft_num_predict,omitempty"`
}

// SystemOneRequest is the request passed to [Client.SystemOne]. It asks a
// decision model typed questions about a state.
type SystemOneRequest struct {
	Model     string              `json:"model"`
	Runner    string              `json:"runner,omitempty"`
	State     json.RawMessage     `json:"state"`
	Images    []ImageData         `json:"images,omitempty"`
	Videos    []json.RawMessage   `json:"videos,omitempty"`
	Questions *SystemOneQuestions `json:"questions"`
	KeepAlive *Duration           `json:"keep_alive,omitempty"`
}

// SystemOneQuestions keeps questions in request order, which is the order of
// the answers.
type SystemOneQuestions = orderedmap.Map[string, SystemOneQuestion]

// SystemOneQuestion is a noul (yes/no), choice, or score question. Criteria is
// an object for noul and choice questions and an ordered array for score.
type SystemOneQuestion struct {
	Type         string          `json:"type"`
	Instructions json.RawMessage `json:"instructions"`
	Criteria     json.RawMessage `json:"criteria,omitempty"`
}

// SystemOneResponse is the response returned by [Client.SystemOne]. Each
// answer's type field says which answer fields it has.
type SystemOneResponse struct {
	Model                 string            `json:"model"`
	Answers               *SystemOneAnswers `json:"answers"`
	Usage                 SystemOneUsage    `json:"usage"`
	PromptEvalCachedCount *int              `json:"prompt_eval_cached_count,omitempty"`
}

// SystemOneAnswers keeps answers in request order.
type SystemOneAnswers = orderedmap.Map[string, json.RawMessage]

// SystemOneUsage counts the tokens evaluated and generated to answer.
type SystemOneUsage struct {
	InputTokens  int `json:"input_tokens"`
	OutputTokens int `json:"output_tokens"`
}

// EmbedRequest is the request passed to [Client.Embed].
type EmbedRequest struct {
	// Model is the model name.
	Model string `json:"model"`

	// Runner selects a runner variant from a manifest list.
	Runner string `json:"runner,omitempty"`

	// Input is the input to embed. Three shapes are accepted:
	//   - a string, or a []string — one text entry per item
	//   - a map with any of "text", "image", "audio" — one multimodal item
	//     (image/audio values are base64-encoded blobs)
	//   - a list mixing strings and those maps — a batch where each item
	//     owns its own media
	Input any `json:"input"`

	// KeepAlive controls how long the model will stay loaded in memory following
	// this request.
	KeepAlive *Duration `json:"keep_alive,omitempty"`

	// Truncate truncates the input to fit the model's max sequence length.
	Truncate *bool `json:"truncate,omitempty"`

	// Dimensions truncates the output embedding to the specified dimension.
	Dimensions int `json:"dimensions,omitempty"`

	// Options lists model-specific options.
	Options map[string]any `json:"options"`
}

// EmbedResponse is the response from [Client.Embed].
type EmbedResponse struct {
	Model string `json:"model"`
	// Digest of the selected local manifest, in the same form as /api/tags.
	ModelDigest string      `json:"model_digest,omitempty"`
	Embeddings  [][]float32 `json:"embeddings"`

	TotalDuration   time.Duration `json:"total_duration,omitempty"`
	LoadDuration    time.Duration `json:"load_duration,omitempty"`
	PromptEvalCount int           `json:"prompt_eval_count,omitempty"`
}

// EmbeddingRequest is the request passed to [Client.Embeddings].
type EmbeddingRequest struct {
	// Model is the model name.
	Model string `json:"model"`

	// Runner selects a runner variant from a manifest list.
	Runner string `json:"runner,omitempty"`

	// Prompt is the textual prompt to embed.
	Prompt string `json:"prompt"`

	// KeepAlive controls how long the model will stay loaded in memory following
	// this request.
	KeepAlive *Duration `json:"keep_alive,omitempty"`

	// Options lists model-specific options.
	Options map[string]any `json:"options"`
}

// EmbeddingResponse is the response from [Client.Embeddings].
type EmbeddingResponse struct {
	Embedding []float64 `json:"embedding"`
}

// CreateRequest is the request passed to [Client.Create].
type CreateRequest struct {
	// Model is the model name to create.
	Model string `json:"model"`

	// Stream specifies whether the response is streaming; it is true by default.
	Stream *bool `json:"stream,omitempty"`

	// Quantize is the quantization format to apply when importing safetensors weights.
	Quantize string `json:"quantize,omitempty"`

	// DraftQuantize is the quantization format to apply when importing safetensors draft weights.
	DraftQuantize string `json:"draft_quantize,omitempty"`

	// From is the name of the model or file to use as the source.
	From string `json:"from,omitempty"`

	// List is the list of local model tags to include in a manifest list.
	List []string `json:"list,omitempty"`

	// RemoteHost is the URL of the upstream ollama API for the model (if any).
	RemoteHost string `json:"remote_host,omitempty"`

	// Files maps source file names to their SHA-256 digests.
	Files map[string]string `json:"files,omitempty"`

	// DraftFiles maps draft source file names to their SHA-256 digests.
	DraftFiles map[string]string `json:"draft_files,omitempty"`

	// Adapters maps one local GGUF LoRA filename to its SHA-256 blob digest.
	// Omitting it preserves any existing adapter on the source model.
	Adapters map[string]string `json:"adapters,omitempty"`

	// Template is the template used when constructing a request to the model.
	Template string `json:"template,omitempty"`

	// License is a string or list of strings for licenses.
	License any `json:"license,omitempty"`

	// System is the system prompt for the model.
	System string `json:"system,omitempty"`

	// Parameters is a map of hyper-parameters which are applied to the model.
	Parameters map[string]any `json:"parameters,omitempty"`

	// Messages is a list of messages added to the model before chat and generation requests.
	Messages []Message `json:"messages,omitempty"`

	// Renderer is the name of the renderer used when constructing a request to the model.
	Renderer string `json:"renderer,omitempty"`

	// Parser is the name of the parser used to parse the output of the request.
	Parser string `json:"parser,omitempty"`

	// Requires is the minimum version of Ollama required by the model.
	Requires string `json:"requires,omitempty"`

	// Capabilities adds to the model's inherited or inferred capabilities.
	Capabilities []string `json:"capabilities,omitempty"`

	// Info is a map of additional information for the model
	Info map[string]any `json:"info,omitempty"`

	// Deprecated: set the model name with Model instead
	Name string `json:"name"`
	// Deprecated: use Quantize instead
	Quantization string `json:"quantization,omitempty"`
}

// DeleteRequest is the request passed to [Client.Delete].
type DeleteRequest struct {
	Model string `json:"model"`

	// Deprecated: set the model name with Model instead
	Name string `json:"name"`
}

// ShowRequest is the request passed to [Client.Show].
type ShowRequest struct {
	Model        string `json:"model"`
	Runner       string `json:"runner,omitempty"`
	AllManifests bool   `json:"all_manifests,omitempty"`
	System       string `json:"system"`

	// Template is deprecated
	Template string `json:"template"`
	Verbose  bool   `json:"verbose"`

	Options map[string]any `json:"options"`

	// Deprecated: set the model name with Model instead
	Name string `json:"name"`

	SpeculativeInfo bool `json:"speculative_info,omitempty"`
}

// ShowResponse is the response returned from [Client.Show].
type ShowResponse struct {
	ModelOptions   map[string]any     `json:"model_options,omitempty"`
	Thinking       *model.Thinking    `json:"thinking,omitempty"`
	License        string             `json:"license,omitempty"`
	Modelfile      string             `json:"modelfile,omitempty"`
	Parameters     string             `json:"parameters,omitempty"`
	Template       string             `json:"template,omitempty"`
	System         string             `json:"system,omitempty"`
	Renderer       string             `json:"renderer,omitempty"`
	Parser         string             `json:"parser,omitempty"`
	TemplateSource string             `json:"template_source,omitempty"`
	Details        ModelDetails       `json:"details,omitempty"`
	Messages       []Message          `json:"messages,omitempty"`
	RemoteModel    string             `json:"remote_model,omitempty"`
	RemoteHost     string             `json:"remote_host,omitempty"`
	ModelInfo      map[string]any     `json:"model_info"`
	ProjectorInfo  map[string]any     `json:"projector_info,omitempty"`
	Tensors        []Tensor           `json:"tensors,omitempty"`
	Capabilities   []model.Capability `json:"capabilities,omitempty"`
	Voices         []string           `json:"voices,omitempty"`
	Manifests      []ManifestSummary  `json:"manifests,omitempty"`
	ModifiedAt     time.Time          `json:"modified_at,omitempty"`
	Requires       string             `json:"requires,omitempty"`

	SpeculativeInfo *SpeculativeModelInfo `json:"speculative_info,omitempty"`
}

// SpeculativeModelInfo identifies the GGUF weights independently of mutable model tags.
type SpeculativeModelInfo struct {
	TargetBytes   int64    `json:"target_bytes,omitempty"`
	DraftBytes    int64    `json:"draft_bytes,omitempty"`
	TargetDigests []string `json:"target_digests"`
	EmbeddedMTP   bool     `json:"embedded_mtp,omitempty"`
	DraftType     string   `json:"draft_type,omitempty"`
	DraftDigests  []string `json:"draft_digests,omitempty"`
}

// ManifestSummary describes one child manifest available through a model tag.
type ManifestSummary struct {
	Digest   string `json:"digest,omitempty"`
	Runner   string `json:"runner,omitempty"`
	Format   string `json:"format,omitempty"`
	Selected bool   `json:"selected,omitempty"`
}

// ShowManifest is a single manifest summary returned from [Client.ShowManifests].
type ShowManifest struct {
	Runner string `json:"runner,omitempty"`
	ShowResponse
}

// ShowManifestsResponse is the response returned from [Client.ShowManifests].
type ShowManifestsResponse struct {
	Manifests []ShowManifest `json:"manifests"`
	License   string         `json:"license,omitempty"`
}

// CopyRequest is the request passed to [Client.Copy].
type CopyRequest struct {
	Source      string `json:"source"`
	Destination string `json:"destination"`
}

// PullRequest is the request passed to [Client.Pull].
type PullRequest struct {
	Model                string  `json:"model"`
	Runner               string  `json:"runner,omitempty"`
	HuggingFaceFile      string  `json:"hf_file,omitempty"`
	HuggingFaceDraft     string  `json:"hf_draft,omitempty"`
	HuggingFaceProjector *string `json:"hf_projector,omitempty"`
	HuggingFaceRevision  string  `json:"hf_revision,omitempty"`
	Insecure             bool    `json:"insecure,omitempty"` // Deprecated: ignored
	Username             string  `json:"username"`           // Deprecated: ignored
	Password             string  `json:"password"`           // Deprecated: ignored
	Stream               *bool   `json:"stream,omitempty"`

	// Deprecated: set the model name with Model instead
	Name string `json:"name"`
}

// ProgressResponse is the response passed to progress functions like
// [PullProgressFunc] and [PushProgressFunc].
type ProgressResponse struct {
	// DownloadSource identifies the registry selected for an update by local name.
	DownloadSource string `json:"download_source,omitempty"`
	// DownloadSelection lets an interrupted client resume the resolved files at the same revision.
	DownloadSelection *model.HuggingFaceSelection `json:"download_selection,omitempty"`
	Status            string                      `json:"status"`
	Digest            string                      `json:"digest,omitempty"`
	Total             int64                       `json:"total,omitempty"`
	Completed         int64                       `json:"completed,omitempty"`
	OverallTotal      int64                       `json:"overall_total,omitempty"`
	OverallCompleted  int64                       `json:"overall_completed,omitempty"`
	File              string                      `json:"file,omitempty"`
	FileIndex         int                         `json:"file_index,omitempty"`
	FileCount         int                         `json:"file_count,omitempty"`
	Thinking          *ThinkingProgress           `json:"thinking_progress,omitempty"`
}

// ThinkingProgress describes optional template inspection after a download or import.
type ThinkingProgress struct {
	State    string          `json:"state"`
	Checked  int             `json:"checked"`
	Total    int             `json:"total"`
	Controls *model.Thinking `json:"controls,omitempty"`
}

// PushRequest is the request passed to [Client.Push].
type PushRequest struct {
	Model    string `json:"model"`
	Insecure bool   `json:"insecure,omitempty"`
	Username string `json:"username"`
	Password string `json:"password"`
	Stream   *bool  `json:"stream,omitempty"`

	// Deprecated: set the model name with Model instead
	Name string `json:"name"`
}

// ListResponse is the response from [Client.List].
type ListResponse struct {
	Models []ListModelResponse `json:"models"`
}

// ModelRecommendationsResponse is the response from [Client.ModelRecommendationsExperimental].
type ModelRecommendationsResponse struct {
	Recommendations []ModelRecommendation        `json:"recommendations"`
	Mappings        *ModelRecommendationMappings `json:"mappings,omitempty"`
}

// ModelRecommendationMapping defines one app-specific route preference.
type ModelRecommendationMapping struct {
	Model        string `json:"model"`
	RequiredPlan string `json:"required_plan,omitempty"`
}

// ModelRecommendationMappings defines the app-specific model routes.
type ModelRecommendationMappings map[string]ModelRecommendationMapping

// ModelRecommendation is a single recommendation entry in [ModelRecommendationsResponse].
type ModelRecommendation struct {
	Model           string                       `json:"model"`
	Description     string                       `json:"description"`
	ContextLength   int                          `json:"context_length,omitempty"`
	MaxOutputTokens int                          `json:"max_output_tokens,omitempty"`
	VRAMBytes       int64                        `json:"vram_bytes,omitempty"`
	RequiredPlan    string                       `json:"required_plan,omitempty"`
	Thinking        *ModelRecommendationThinking `json:"thinking,omitempty"`
}

// ModelRecommendationThinking advertises the controls a model honors and its
// default. Values may be booleans or named effort levels; other strings may
// still be accepted by the endpoint and fall back to the default.
type ModelRecommendationThinking = model.Thinking

// ProcessResponse is the response from [Client.Process].
type ProcessResponse struct {
	Models []ProcessModelResponse `json:"models"`
}

// ListModelResponse is a single model description in [ListResponse].
type ListModelResponse struct {
	Source       string             `json:"source,omitempty"`
	DownloadedAt time.Time          `json:"downloaded_at,omitzero"`
	Name         string             `json:"name"`
	Model        string             `json:"model"`
	RemoteModel  string             `json:"remote_model,omitempty"`
	RemoteHost   string             `json:"remote_host,omitempty"`
	ModifiedAt   time.Time          `json:"modified_at"`
	Size         int64              `json:"size"`
	Digest       string             `json:"digest"`
	Details      ModelDetails       `json:"details,omitempty"`
	Capabilities []model.Capability `json:"capabilities,omitempty"`
}

// ProcessModelResponse is a single model description in [ProcessResponse].
type ProcessModelResponse struct {
	Name          string         `json:"name"`
	Model         string         `json:"model"`
	Size          int64          `json:"size"`
	Digest        string         `json:"digest"`
	Details       ModelDetails   `json:"details,omitempty"`
	ExpiresAt     time.Time      `json:"expires_at"`
	SizeVRAM      int64          `json:"size_vram"`
	ContextLength int            `json:"context_length"`
	Runner        string         `json:"runner,omitempty"`
	Loading       bool           `json:"loading,omitempty"`
	Memory        *RuntimeMemory `json:"memory,omitempty"`
}

type TokenResponse struct {
	Token string `json:"token"`
}

type CloudStatus struct {
	Disabled bool   `json:"disabled"`
	Source   string `json:"source"`
}

// StatusResponse is the response from [Client.CloudStatusExperimental].
type StatusResponse struct {
	Cloud CloudStatus `json:"cloud"`
}

// WebSearchRequest is the request for [Client.WebSearchExperimental].
type WebSearchRequest struct {
	Query      string `json:"query"`
	MaxResults int    `json:"max_results,omitempty"`
}

// WebSearchResult is a single result from [Client.WebSearchExperimental].
type WebSearchResult struct {
	Title   string `json:"title"`
	URL     string `json:"url"`
	Content string `json:"content"`
}

// WebSearchResponse is the response from [Client.WebSearchExperimental].
type WebSearchResponse struct {
	Results []WebSearchResult `json:"results"`
}

// WebFetchRequest is the request for [Client.WebFetchExperimental].
type WebFetchRequest struct {
	URL string `json:"url"`
}

// WebFetchResponse is the response from [Client.WebFetchExperimental].
type WebFetchResponse struct {
	Title   string   `json:"title"`
	Content string   `json:"content"`
	Links   []string `json:"links,omitempty"`
}

// GenerateResponse is the response passed into [GenerateResponseFunc].
type GenerateResponse struct {
	PromptProgress *PromptProgress `json:"prompt_progress,omitempty"`
	// Model is the model name that generated the response.
	Model string `json:"model"`

	// RemoteModel is the name of the upstream model that generated the response.
	RemoteModel string `json:"remote_model,omitempty"`

	// RemoteHost is the URL of the upstream Ollama host that generated the response.
	RemoteHost string `json:"remote_host,omitempty"`

	// CreatedAt is the timestamp of the response.
	CreatedAt time.Time `json:"created_at"`

	// Response is the textual response itself.
	Response string `json:"response"`

	// Thinking contains the text that was inside thinking tags in the
	// original model output when ChatRequest.Think is enabled.
	Thinking string `json:"thinking,omitempty"`

	// Done specifies if the response is complete.
	Done bool `json:"done"`

	// DoneReason is the reason the model stopped generating text.
	DoneReason string `json:"done_reason,omitempty"`

	// Context is an encoding of the conversation used in this response; this
	// can be sent in the next request to keep a conversational memory.
	Context []int `json:"context,omitempty"`

	Metrics

	ToolCalls []ToolCall `json:"tool_calls,omitempty"`

	// ToolCallsTruncated marks a batch withheld because generation stopped
	// at the token limit in the middle of a tool call.
	ToolCallsTruncated bool `json:"tool_calls_truncated,omitempty"`

	DebugInfo *DebugInfo `json:"_debug_info,omitempty"`

	// Logprobs contains log probability information for the generated tokens,
	// if requested via the Logprobs parameter.
	Logprobs []Logprob `json:"logprobs,omitempty"`
}

// ModelDetails provides details about a model.
type ModelDetails struct {
	ParentModel       string   `json:"parent_model"`
	Format            string   `json:"format"`
	Family            string   `json:"family"`
	Families          []string `json:"families"`
	ParameterSize     string   `json:"parameter_size"`
	QuantizationLevel string   `json:"quantization_level"`
	ContextLength     int      `json:"context_length,omitempty"`
	EmbeddingLength   int      `json:"embedding_length,omitempty"`

	// Runner identifies which runner serves this model. Manifest-list models
	// list one row per child manifest; Runner is what distinguishes them.
	Runner string `json:"runner,omitempty"`
}

// UserResponse provides information about a user.
type UserResponse struct {
	ID        uuid.UUID `json:"id"`
	Email     string    `json:"email"`
	Name      string    `json:"name"`
	Bio       string    `json:"bio,omitempty"`
	AvatarURL string    `json:"avatarurl,omitempty"`
	FirstName string    `json:"firstname,omitempty"`
	LastName  string    `json:"lastname,omitempty"`
	Plan      string    `json:"plan,omitempty"`
}

// Tensor describes the metadata for a given tensor.
type Tensor struct {
	Name  string   `json:"name"`
	Type  string   `json:"type"`
	Shape []uint64 `json:"shape"`
}

func (m *Metrics) Summary() {
	if m.TotalDuration > 0 {
		fmt.Fprintf(os.Stderr, "total duration:       %v\n", m.TotalDuration)
	}

	if m.LoadDuration > 0 {
		fmt.Fprintf(os.Stderr, "load duration:        %v\n", m.LoadDuration)
	}

	if m.PromptEvalCount > 0 {
		fmt.Fprintf(os.Stderr, "prompt eval count:    %d token(s)\n", m.PromptEvalCount)
	}

	cached := 0
	if m.PromptEvalCachedCount != nil {
		cached = *m.PromptEvalCachedCount
	}
	if cached > 0 {
		fmt.Fprintf(os.Stderr, "prompt eval cached:   %d token(s)\n", cached)
	}

	if m.PromptEvalDuration > 0 {
		fmt.Fprintf(os.Stderr, "prompt eval duration: %s\n", m.PromptEvalDuration)
		uncached := max(0, m.PromptEvalCount-cached)
		fmt.Fprintf(os.Stderr, "prompt eval rate:     %.2f tokens/s\n", float64(uncached)/m.PromptEvalDuration.Seconds())
	}

	if m.EvalCount > 0 {
		fmt.Fprintf(os.Stderr, "eval count:           %d token(s)\n", m.EvalCount)
	}

	if m.EvalDuration > 0 {
		fmt.Fprintf(os.Stderr, "eval duration:        %s\n", m.EvalDuration)
		fmt.Fprintf(os.Stderr, "eval rate:            %.2f tokens/s\n", float64(m.EvalCount)/m.EvalDuration.Seconds())
	}
}

// All requests share the option schema, including fields promoted from Runner.
// Only the destination values are request-local.
var optionFields = func() map[string]reflect.StructField {
	fields := make(map[string]reflect.StructField)
	for _, field := range reflect.VisibleFields(reflect.TypeFor[Options]()) {
		name, _, _ := strings.Cut(field.Tag.Get("json"), ",")
		if field.IsExported() && name != "" && name != "-" {
			fields[name] = field
		}
	}
	return fields
}()

// JSON numbers arrive as float64 while FormatParams emits int64. Check the
// exclusive upper bound before conversion: float64(MaxInt64) rounds to 2^63.
func optionInteger(value any) (int, bool) {
	switch n := value.(type) {
	case int64:
		return int(n), n >= math.MinInt && n <= math.MaxInt
	case float64:
		if n >= math.MinInt && n < -float64(math.MinInt) && n == math.Trunc(n) {
			return int(n), true
		}
	}
	return 0, false
}

func (opts *Options) FromMap(m map[string]any) error {
	valueOpts := reflect.ValueOf(opts).Elem()
	for key, val := range m {
		if n, ok := val.(int); ok {
			val = int64(n)
		}
		if key == "reasoning_budget" && val != nil {
			var n float64
			switch value := val.(type) {
			case int64:
				n = float64(value)
			case float64:
				n = value
			default:
				return fmt.Errorf("reasoning_budget must be an integer between -1 and 2097152")
			}
			if math.IsNaN(n) || math.IsInf(n, 0) || n != math.Trunc(n) || n < -1 || n > 2097152 {
				return fmt.Errorf("reasoning_budget must be an integer between -1 and 2097152")
			}
		}
		if key == "kv_cache_initial_tokens" {
			// A request may opt out of the manifest override. Zero is an
			// explicit full allocation and cannot represent automatic KV.
			if val == nil {
				opts.KVCacheInitialTokens = nil
				continue
			}
			n, err := parseKVCacheInitialTokensOption(val)
			if err != nil {
				return err
			}
			opts.KVCacheInitialTokens = &n
			continue
		}
		if key == "speculative_type" && val != nil {
			value, ok := val.(string)
			if !ok || !slices.Contains([]string{"", "auto", "none", "draft-simple", "draft-mtp", "draft-eagle3", "draft-dflash", "draft-dflash2", "draft-dspark", "ngram-simple", "ngram-mod", "ngram-cache"}, value) {
				return fmt.Errorf("unsupported speculative_type")
			}
		}
		if key == "num_ubatch" && val != nil {
			var n float64
			switch value := val.(type) {
			case int64:
				n = float64(value)
			case float64:
				n = value
			default:
				return fmt.Errorf("num_ubatch must be an integer")
			}
			if math.IsNaN(n) || math.IsInf(n, 0) || n != math.Trunc(n) || n < 0 || n > 2097152 {
				return fmt.Errorf("num_ubatch must be between 0 and 2097152")
			}
		}
		if key == "runner_env" {
			if val == nil {
				continue
			}
			env, err := ParseRunnerEnvironment(val)
			if err != nil {
				return err
			}
			opts.RunnerEnv = env
			continue
		}
		opt, ok := optionFields[key]
		if !ok {
			slog.Warn("invalid option provided", "option", key)
			continue
		}

		field := valueOpts.FieldByIndex(opt.Index)
		if field.IsValid() && field.CanSet() {
			if val == nil {
				continue
			}
			if key == "moe_ram_limit_mib" || key == "gpu_vram_limit_mib" {
				var limit float64
				switch n := val.(type) {
				case int64:
					limit = float64(n)
				case float64:
					limit = n
				default:
					return fmt.Errorf("option %q must be an integer between 0 and 2097151", key)
				}
				if math.IsNaN(limit) || math.IsInf(limit, 0) || limit != math.Trunc(limit) || limit < 0 || limit > 2097151 {
					return fmt.Errorf("option %q must be an integer between 0 and 2097151", key)
				}
			}

			switch field.Kind() {
			case reflect.Int:
				n, ok := optionInteger(val)
				if !ok {
					return fmt.Errorf("option %q must be of type integer", key)
				}
				field.SetInt(int64(n))
			case reflect.Bool:
				val, ok := val.(bool)
				if !ok {
					return fmt.Errorf("option %q must be of type boolean", key)
				}
				field.SetBool(val)
			case reflect.Float32:
				n, ok := val.(float64)
				if f, native := val.(float32); native {
					n, ok = float64(f), true
				}
				if !ok || math.IsNaN(n) || math.IsInf(float64(float32(n)), 0) {
					return fmt.Errorf("option %q must be a finite float32", key)
				}
				field.SetFloat(n)
			case reflect.String:
				val, ok := val.(string)
				if !ok {
					return fmt.Errorf("option %q must be of type string", key)
				}
				field.SetString(val)
			case reflect.Slice:
				if native, ok := val.([]string); ok {
					field.Set(reflect.ValueOf(slices.Clone(native)))
					continue
				}
				// JSON unmarshals to []any, not []string
				val, ok := val.([]any)
				if !ok {
					return fmt.Errorf("option %q must be of type array", key)
				}
				// convert []any to []string
				slice := make([]string, len(val))
				for i, item := range val {
					str, ok := item.(string)
					if !ok {
						return fmt.Errorf("option %q must be of an array of strings", key)
					}
					slice[i] = str
				}
				field.Set(reflect.ValueOf(slice))
			case reflect.Pointer:
				switch field.Type().Elem().Kind() {
				case reflect.Bool:
					if native, ok := val.(*bool); ok {
						if native == nil {
							continue
						}
						val = *native
					}
					val, ok := val.(bool)
					if !ok {
						return fmt.Errorf("option %q must be of type boolean", key)
					}
					field.Set(reflect.ValueOf(&val))
				case reflect.Int:
					i, ok := optionInteger(val)
					if !ok {
						return fmt.Errorf("option %q must be of type integer", key)
					}
					field.Set(reflect.ValueOf(&i))
				default:
					return fmt.Errorf("unknown type loading config params: %v %v", field.Kind(), field.Type())
				}
			default:
				return fmt.Errorf("unknown type loading config params: %v", field.Kind())
			}
		}
	}

	return nil
}

// DefaultOptions is the default set of options for [GenerateRequest]; these
// values are used unless the user specifies other values explicitly.
func DefaultOptions() Options {
	return Options{
		// options set on request to runner
		NumPredict: -1,

		// set a minimal num_keep to avoid issues on context shifts
		NumKeep:          4,
		Temperature:      0.8,
		TopK:             40,
		TopP:             0.9,
		TypicalP:         1.0,
		RepeatLastN:      64,
		RepeatPenalty:    1.0,
		PresencePenalty:  0.0,
		FrequencyPenalty: 0.0,
		Seed:             -1,

		Runner: Runner{
			// options set when the model is loaded
			NumCtx:          int(envconfig.ContextLength()),
			NumBatch:        512,
			NumGPU:          -1, // -1 here indicates that NumGPU should be set dynamically
			NumThread:       0,  // let the runtime decide
			DraftNumPredict: 4,
			UseMMap:         nil,
		},
	}
}

// ThinkValue represents a boolean or model-defined thinking level.
type ThinkValue = model.ThinkValue

// ValidateLegacyThinking checks named levels for models without thinking metadata.
// Transport types are checked by ThinkValue.UnmarshalJSON or IsValid.
func ValidateLegacyThinking(think *ThinkValue) error {
	if !think.IsString() {
		return nil
	}
	switch think.String() {
	case "low", "medium", "high", "max":
		return nil
	default:
		return fmt.Errorf("invalid think value: %q (must be \"high\", \"medium\", \"low\", \"max\", true, or false)", think.String())
	}
}

type Duration struct {
	time.Duration
}

func (d Duration) MarshalJSON() ([]byte, error) {
	if d.Duration < 0 {
		return []byte("-1"), nil
	}
	return []byte("\"" + d.Duration.String() + "\""), nil
}

func (d *Duration) UnmarshalJSON(b []byte) (err error) {
	var v any
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}

	d.Duration = 5 * time.Minute

	switch t := v.(type) {
	case float64:
		if t < 0 {
			d.Duration = time.Duration(math.MaxInt64)
		} else {
			ns := t * float64(time.Second)
			if ns >= -float64(math.MinInt64) {
				return fmt.Errorf("duration exceeds the maximum supported length")
			}
			d.Duration = time.Duration(ns)
		}
	case string:
		d.Duration, err = time.ParseDuration(t)
		if err != nil {
			return err
		}
		if d.Duration < 0 {
			d.Duration = time.Duration(math.MaxInt64)
		}
	default:
		return fmt.Errorf("Unsupported type: '%s'", reflect.TypeOf(v))
	}

	return nil
}

// FormatParams converts specified parameter options to their correct types
func FormatParams(params map[string][]string) (map[string]any, error) {
	out := make(map[string]any, len(params))
	for key, vals := range params {
		opt, ok := optionFields[key]
		if !ok {
			return nil, fmt.Errorf("unknown parameter '%s'", key)
		}
		if len(vals) == 0 && opt.Type.Kind() != reflect.Slice {
			return nil, fmt.Errorf("missing value for parameter %q", key)
		}
		if key == "runner_env" {
			var raw map[string]any
			if len(vals) != 1 || json.Unmarshal([]byte(vals[0]), &raw) != nil || raw == nil {
				return nil, fmt.Errorf("runner_env must be a JSON object of strings")
			}
			env, err := ParseRunnerEnvironment(raw)
			if err != nil {
				return nil, err
			}
			out[key] = env
			continue
		}
		switch opt.Type.Kind() {
		case reflect.Float32:
			floatVal, err := strconv.ParseFloat(vals[0], 32)
			if err != nil || math.IsNaN(floatVal) || math.IsInf(floatVal, 0) {
				return nil, fmt.Errorf("invalid float value %s", vals)
			}

			out[key] = float32(floatVal)
		case reflect.Int:
			intVal, err := strconv.ParseInt(vals[0], 10, 64)
			if err != nil {
				return nil, fmt.Errorf("invalid int value %s", vals)
			}

			out[key] = intVal
		case reflect.Bool:
			boolVal, err := strconv.ParseBool(vals[0])
			if err != nil {
				return nil, fmt.Errorf("invalid bool value %s", vals)
			}

			out[key] = boolVal
		case reflect.String:
			out[key] = vals[0]
		case reflect.Slice:
			// TODO: only string slices are supported right now
			out[key] = vals
		case reflect.Pointer:
			switch opt.Type.Elem().Kind() {
			case reflect.Bool:
				boolVal, err := strconv.ParseBool(vals[0])
				if err != nil {
					return nil, fmt.Errorf("invalid bool value %s", vals)
				}
				out[key] = &boolVal
			case reflect.Int:
				intVal, err := strconv.ParseInt(vals[0], 10, 64)
				if err != nil {
					return nil, fmt.Errorf("invalid int value %s", vals)
				}
				out[key] = intVal
			default:
				return nil, fmt.Errorf("unknown type %s for %s", opt.Type.Kind(), key)
			}
		default:
			return nil, fmt.Errorf("unknown type %s for %s", opt.Type.Kind(), key)
		}
	}
	return out, nil
}
