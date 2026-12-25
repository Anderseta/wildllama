package middleware

import (
	"bytes"
	"compress/gzip"
	"context"
	"errors"
	"io"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
)

func TestBindInferenceJSONChecksEndOfInput(t *testing.T) {
	var buf bytes.Buffer
	zw := gzip.NewWriter(&buf)
	_, _ = zw.Write([]byte(`{"model":"mock"}`))
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	buf.Bytes()[buf.Len()-8] ^= 1
	zr, err := gzip.NewReader(&buf)
	if err != nil {
		t.Fatal(err)
	}
	defer zr.Close()
	for _, tt := range []struct {
		name string
		body io.Reader
		want error
	}{
		{"checksum", zr, gzip.ErrChecksum},
		{"cancel", strings.NewReader("{}"), context.Canceled},
		{"space", strings.NewReader(`{"model":"mock"}` + strings.Repeat(" \t\r\n", 500)), nil},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c, _ := gin.CreateTestContext(httptest.NewRecorder())
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()
			c.Request = httptest.NewRequestWithContext(ctx, "POST", "/", tt.body)
			if tt.want == context.Canceled {
				cancel()
			}
			var v struct {
				Model string `json:"model" binding:"required"`
			}
			if err := BindInferenceJSON(c, &v); !errors.Is(err, tt.want) {
				t.Fatalf("got %v, want %v", err, tt.want)
			}
			if tt.want == nil && v.Model != "mock" {
				t.Fatalf("lost model %q", v.Model)
			}
		})
	}
}
