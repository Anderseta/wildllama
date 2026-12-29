package middleware

import (
	"errors"
	"io"
	"net/http"

	"github.com/gin-gonic/gin"
	"github.com/gin-gonic/gin/binding"
	"github.com/ollama/ollama/internal/streamio"
)

// BindInferenceJSON consumes a single complete document before any model work
// or request conversion. Gin's JSON binding alone stops at the first value.
func BindInferenceJSON(c *gin.Context, dst any) error {
	if err := decodeRequestJSON(c, dst, false); err != nil {
		return err
	}
	if binding.Validator != nil {
		return binding.Validator.ValidateStruct(dst)
	}
	return nil
}

// BindStrictJSONObject requires one non-null object for a media operation.
// Decode through a pointer so JSON null cannot silently retain zero values.
func BindStrictJSONObject[T any](c *gin.Context, dst *T) error {
	if err := decodeRequestJSON(c, &dst, true); err != nil {
		return err
	}
	if dst == nil {
		return errors.New("expected one JSON object")
	}
	return nil
}

func decodeRequestJSON(c *gin.Context, dst any, strict bool) error {
	if err := c.Request.Context().Err(); err != nil {
		return err
	}
	if c.Request.Body == nil {
		return io.EOF
	}
	decoder := streamio.NewDecoder(c.Request.Body)
	if binding.EnableDecoderUseNumber {
		decoder.UseNumber()
	}
	if strict || binding.EnableDecoderDisallowUnknownFields {
		decoder.DisallowUnknownFields()
	}
	return decoder.DecodeOne(c.Request.Context(), dst, "JSON request")
}

func requestDecodeStatus(err error) int {
	var size *http.MaxBytesError
	if errors.As(err, &size) {
		return http.StatusRequestEntityTooLarge
	}
	return http.StatusBadRequest
}
