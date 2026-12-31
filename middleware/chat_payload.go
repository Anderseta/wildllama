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
}

// The adapter has already decoded the text and binary attachments. Keep
// message boundaries, tool arguments, roles and options on the normal wire
// path so numeric conversions, validation and normalization stay identical.
func writeChatBody(c *gin.Context, req *api.ChatRequest) error {
	_, err := writeChatBodySize(c, req)
	return err
}

func writeChatBodySize(c *gin.Context, req *api.ChatRequest) (int, error) {
	var history []api.Message
	if c.GetBool(chatPayloadKey) && shareableChatHistory(req.Messages) {
		// Follow-up web searches retain the original request.
		header := *req
		header.Messages = slices.Clone(req.Messages)
		for i := range header.Messages {
			msg := &header.Messages[i]
			msg.Content, msg.Thinking, msg.Images = "", "", nil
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
		c.Set(chatPayloadKey, &chatPayload{body: body, messages: history})
	}
	return b.Len(), nil
}

func shareableChatHistory(messages []api.Message) bool {
	size := 0
	for i := range messages {
		m := &messages[i]
		if !utf8.ValidString(m.Content) || !utf8.ValidString(m.Thinking) {
			return false // preserve encoding/json's replacement behavior
		}
		size += len(m.Content) + len(m.Thinking)
		for _, image := range m.Images {
			size += len(image)
		}
	}
	// A copy of the message descriptors can outweigh the saved payload
	// in long lists of tiny replies or calls with arguments only.
	return size >= 4096 && size/256 >= len(messages)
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
	*shared = chatPayload{}
	return nil
}
