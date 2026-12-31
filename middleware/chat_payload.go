package middleware

import (
	"bytes"
	"encoding/json"
	"errors"
	"slices"
	"unicode/utf8"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/streamio"
)

// ShareInferencePayload is only for an adapter immediately followed by its
// native handler, after any raw proxy. Standalone adapters still produce a
// complete JSON request for arbitrary downstream readers.
func ShareInferencePayload(c *gin.Context) {
	c.Set(chatPayloadKey, true)
	c.Next()
}

// ShareChatPayload retains the existing entry point for chat routes.
func ShareChatPayload(c *gin.Context) { ShareInferencePayload(c) }

const chatPayloadKey = "wildllama_chat_payload"

type chatPayload struct {
	body     *streamio.BufferedBody
	messages []api.Message
	calls    []convertedCalls
}

type convertedCalls struct {
	index int
	calls []api.ToolCall
}

// The adapter has already decoded the text and binary attachments. Keep
// message boundaries, roles, options and arguments that need normalization
// on the normal wire path.
func writeChatBody(c *gin.Context, req *api.ChatRequest) error {
	_, err := writeChatBodySize(c, req)
	return err
}

func writeChatBodySize(c *gin.Context, req *api.ChatRequest) (int, error) {
	var history []api.Message
	var calls []convertedCalls
	if c.GetBool(chatPayloadKey) && shareableChatHistory(req.Messages) {
		// Follow-up web searches retain the original request.
		header := *req
		header.Messages = slices.Clone(req.Messages)
		for i := range header.Messages {
			msg := &header.Messages[i]
			msg.Content, msg.Thinking, msg.Images = "", "", nil
			if shareableCalls(msg.ToolCalls) {
				calls = append(calls, convertedCalls{i, copyCalls(msg.ToolCalls)})
				msg.ToolCalls = nil
			}
		}
		history = req.Messages
		req = &header
	}
	var b bytes.Buffer
	if err := json.NewEncoder(&b).Encode(req); err != nil {
		return 0, err
	}
	body := streamio.NewBufferedBody(b.Bytes())
	c.Request.Body = body
	if history != nil {
		c.Set(chatPayloadKey, &chatPayload{body: body, messages: history, calls: calls})
	}
	return b.Len(), nil
}

func shareableChatHistory(messages []api.Message) bool {
	size, calls := 0, 0
	for i := range messages {
		m := &messages[i]
		if !utf8.ValidString(m.Content) || !utf8.ValidString(m.Thinking) {
			return false // preserve encoding/json's replacement behavior
		}
		size += len(m.Content) + len(m.Thinking)
		calls += len(m.ToolCalls)
		for _, image := range m.Images {
			size += len(image)
		}
	}
	// Avoid copying long histories of tiny replies. Even short tool calls
	// otherwise require building and decoding ordered JSON objects again.
	if size >= 4096 && size/256 >= len(messages) {
		return true
	}
	if calls > 0 && calls >= (len(messages)+7)/8 {
		for i := range messages {
			if shareableCalls(messages[i].ToolCalls) {
				return true
			}
		}
	}
	return false
}

// Transfer only values whose native JSON round trip is known.
func shareableCalls(src []api.ToolCall) bool {
	for i := range src {
		call := &src[i]
		if !utf8.ValidString(call.ID) || !utf8.ValidString(call.Function.Name) {
			return false
		}
		for k, value := range call.Function.Arguments.All() {
			if !utf8.ValidString(k) || !stableArgument(value, 0) {
				return false
			}
		}
	}
	return len(src) != 0
}

func stableArgument(value any, depth int) bool {
	switch v := value.(type) {
	case string:
		return utf8.ValidString(v)
	case float64:
		// ToolArgumentNumbers can change the type of large IDs,
		// fractions and exponents. Keep only exact, safe integers.
		return v > -(1<<53) && v < 1<<53 && float64(int64(v)) == v
	case int64:
		return v <= -(1<<53) || v >= 1<<53
	case uint64:
		// Values through MaxInt64 would be decoded as float64 or int64.
		return v >= 1<<63
	case json.Number:
		// Validate the literal exactly as on the wire. An empty Number
		// has special encoding/json behavior, so leave it on that path.
		_, err := json.Marshal(v)
		return v != "" && err == nil
	case nil, bool:
		return true
	case []any:
		if v == nil || depth >= 4 {
			return false
		}
		for _, item := range v {
			if !stableArgument(item, depth+1) {
				return false
			}
		}
	case map[string]any:
		if v == nil || depth >= 4 {
			return false
		}
		for key, item := range v {
			if !utf8.ValidString(key) || !stableArgument(item, depth+1) {
				return false
			}
		}
	default:
		return false
	}
	return true
}

// Adapters may retain the original for follow-up searches. Detach all
// mutable storage while borrowing the already decoded strings.
func copyCalls(src []api.ToolCall) []api.ToolCall {
	dst := slices.Clone(src)
	for i := range src {
		args := api.NewToolCallFunctionArguments()
		for key, value := range src[i].Function.Arguments.All() {
			args.Set(key, copyArgument(value))
		}
		dst[i].Function.Arguments = args
	}
	return dst
}

func copyArgument(value any) any {
	switch v := value.(type) {
	case json.Number:
		return api.ToolArgumentNumbers(v)
	case []any:
		items := make([]any, len(v))
		for i, item := range v {
			items[i] = copyArgument(item)
		}
		return items
	case map[string]any:
		fields := make(map[string]any, len(v))
		for k, item := range v {
			fields[k] = copyArgument(item)
		}
		return fields
	}
	return value
}

// RestoreChatPayload consumes the payload only with its matching header.
func RestoreChatPayload(c *gin.Context, messages []api.Message) error {
	value, _ := c.Get(chatPayloadKey)
	shared, _ := value.(*chatPayload)
	if shared == nil || shared.messages == nil {
		return nil
	}
	if c.Request.Body != shared.body || len(messages) != len(shared.messages) {
		return errors.New("converted chat request changed before binding")
	}
	for i := range messages {
		dst, src := &messages[i], &shared.messages[i]
		dst.Content, dst.Thinking = src.Content, src.Thinking
		if len(src.Images) > 0 {
			dst.Images = src.Images
		}
	}
	for _, row := range shared.calls {
		messages[row.index].ToolCalls = row.calls
	}
	*shared = chatPayload{}
	return nil
}
