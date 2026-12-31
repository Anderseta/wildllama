package middleware

import (
	"bytes"
	"encoding/json"
	"errors"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/streamio"
)

// Only carry values already decoded from the original JSON. Keep the newly
// constructed options on the wire so numbers and stop lists are normalized
// exactly like native requests. No data is shared between HTTP requests.
type completionText struct{ prompt, suffix string }

type convertedInput[T any] struct {
	body  *streamio.BufferedBody
	value T
}

func writeInputHeader[T any](c *gin.Context, header any, value T, share bool) error {
	var b bytes.Buffer
	if err := json.NewEncoder(&b).Encode(header); err != nil {
		return err
	}
	body := streamio.NewBufferedBody(b.Bytes())
	c.Request.Body = body
	if share {
		c.Set(chatPayloadKey, &convertedInput[T]{body, value})
	}
	return nil
}

func writeCompletionBody(c *gin.Context, req api.GenerateRequest) error {
	share := len(req.Prompt)+len(req.Suffix) >= 4096 && c.GetBool(chatPayloadKey)
	text := completionText{req.Prompt, req.Suffix}
	if share {
		req.Prompt, req.Suffix = "", ""
	}
	return writeInputHeader(c, &req, text, share)
}

func writeEmbeddingBody(c *gin.Context, req api.EmbedRequest) error {
	input := req.Input
	share := c.GetBool(chatPayloadKey)
	if share {
		req.Input = nil
	}
	return writeInputHeader(c, &req, input, share)
}

func restoreInput[T any](c *gin.Context, apply func(T)) error {
	value, _ := c.Get(chatPayloadKey)
	if value == nil || value == true {
		return nil
	}
	s, ok := value.(*convertedInput[T])
	if !ok || s.body == nil || c.Request.Body != s.body {
		return errors.New("converted input changed before binding")
	}
	apply(s.value)
	*s = convertedInput[T]{}
	return nil
}

// RestoreCompletionPayload attaches the original completion text to its header.
func RestoreCompletionPayload(c *gin.Context, req *api.GenerateRequest) error {
	return restoreInput(c, func(t completionText) { req.Prompt, req.Suffix = t.prompt, t.suffix })
}

// RestoreEmbeddingPayload restores the full input before item and media limits.
func RestoreEmbeddingPayload(c *gin.Context, req *api.EmbedRequest) error {
	return restoreInput(c, func(input any) { req.Input = input })
}
