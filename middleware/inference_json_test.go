package middleware

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/gin-gonic/gin/binding"
	"github.com/ollama/ollama/internal/streamio"
)

func TestBindBufferedInferenceJSON(t *testing.T) {
	type request struct {
		Model  string `json:"model" binding:"required"`
		Option any    `json:"option"`
	}
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	c.Request = httptest.NewRequest("POST", "/", nil)
	bind := func(data string) (request, error) {
		t.Helper()
		b := streamio.NewBufferedBody([]byte(data))
		c.Request.Body = b
		var dst request
		err := BindInferenceJSON(c, &dst)
		if b.Bytes() != nil {
			t.Fatal("request still holds the consumed JSON")
		}
		return dst, err
	}
	for _, bad := range []string{`{}`, `null`, `{"model":`, `{"model":"a"} {}`, `{"model":"a"}null`} {
		if _, err := bind(bad); err == nil {
			t.Fatalf("accepted %q", bad)
		}
	}
	if _, err := bind(" \t\n"); !errors.Is(err, io.EOF) {
		t.Fatal("expected missing body", err)
	}
	got, err := bind(`{"model":"x","model":"last","option":42} `)
	if err != nil || got.Model != "last" || got.Option != float64(42) {
		t.Fatal(got, err)
	}
	previous := binding.EnableDecoderUseNumber
	t.Cleanup(func() { binding.EnableDecoderUseNumber = previous })
	binding.EnableDecoderUseNumber = true
	got, err = bind(`{"model":"x","option":12345678901234567890}`)
	if err != nil || got.Option != json.Number("12345678901234567890") {
		t.Fatal("lost number precision", got, err)
	}
}

func TestStrictBufferedBodyStillRejectsUnknownFields(t *testing.T) {
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	c.Request = httptest.NewRequest("POST", "/", nil)
	c.Request.Body = streamio.NewBufferedBody([]byte(`{"unknown":1}`))
	if err := BindStrictJSONObject(c, &struct{}{}); err == nil {
		t.Fatal("strict JSON accepted an unknown field")
	}
}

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
