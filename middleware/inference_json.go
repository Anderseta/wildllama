package middleware

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"

	"github.com/gin-gonic/gin"
	"github.com/gin-gonic/gin/binding"
)

// A reader can deliver the final bytes together with an error, for example a
// gzip checksum failure. Decoder.Decode may successfully parse just those bytes.
type inferenceReader struct {
	io.Reader
	end error
}

func (r *inferenceReader) Read(p []byte) (int, error) {
	if r.end != nil {
		return 0, r.end
	}
	n, err := r.Reader.Read(p)
	r.end = err
	return n, err
}

// BindInferenceJSON consumes a single complete document before any model work
// or request conversion. Gin's JSON binding alone stops at the first value.
func BindInferenceJSON(c *gin.Context, dst any) error {
	if c.Request.Body == nil {
		return io.EOF
	}
	body := &inferenceReader{Reader: c.Request.Body}
	decoder := json.NewDecoder(body)
	if binding.EnableDecoderUseNumber {
		decoder.UseNumber()
	}
	if binding.EnableDecoderDisallowUnknownFields {
		decoder.DisallowUnknownFields()
	}
	if err := decoder.Decode(dst); err != nil {
		return err
	}
	// Don't decode or allocate for a second value, even when the client sends
	// a large amount of trailing whitespace in a chunked request.
	rest := io.MultiReader(decoder.Buffered(), body)
	var block [512]byte
	for {
		if err := c.Request.Context().Err(); err != nil {
			return err
		}
		n, err := rest.Read(block[:])
		if err != nil && err != io.EOF {
			return err
		}
		for _, ch := range block[:n] {
			switch ch {
			case ' ', '\t', '\r', '\n':
			default:
				return errors.New("unexpected data after JSON request")
			}
		}
		if err == io.EOF {
			break
		}
	}
	if binding.Validator != nil {
		return binding.Validator.ValidateStruct(dst)
	}
	return nil
}

func requestDecodeStatus(err error) int {
	var size *http.MaxBytesError
	if errors.As(err, &size) {
		return http.StatusRequestEntityTooLarge
	}
	return http.StatusBadRequest
}
