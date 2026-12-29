package server

import (
	"context"
	"errors"
	"io"
	"net/http"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/internal/streamio"
)

func limitRequestUpload(c *gin.Context, limit int64) func() {
	body := c.Request.Body
	if body == nil || body == http.NoBody {
		return func() {}
	}
	ctx := c.Request.Context()
	controller := http.NewResponseController(c.Writer)
	src := &uploadReader{ctx: ctx, controller: controller, body: body, remaining: c.Request.ContentLength}
	c.Request.Body = http.MaxBytesReader(c.Writer, struct {
		io.Reader
		io.Closer
	}{src, body}, limit)
	return guardRequestUpload(ctx, controller, body)
}

// Cancel a blocked read before closing a body that might otherwise wait
// for the connection. Join the callback before Gin can reuse the writer.
func guardRequestUpload(ctx context.Context, controller *http.ResponseController, body io.ReadCloser) func() {
	done := make(chan struct{})
	stop := context.AfterFunc(ctx, func() {
		defer close(done)
		now := time.Now()
		_ = controller.SetReadDeadline(now)
		_ = controller.SetWriteDeadline(now)
		_ = body.Close()
	})
	return func() {
		if !stop() {
			<-done
		}
	}
}

var errUploadSize = errors.New("upload byte count exceeds Content-Length")

// Renew an idle deadline while bytes arrive. A stalled client must not
// indefinitely hold a decoder, a disk reservation or the cleanup gate.
type uploadReader struct {
	ctx        context.Context
	controller *http.ResponseController
	body       io.Reader
	remaining  int64 // negative for chunked requests
	renew      time.Time
}

func (r *uploadReader) Read(p []byte) (int, error) {
	now := time.Now()
	if !now.Before(r.renew) {
		_ = r.controller.SetReadDeadline(now.Add(2 * time.Minute))
		r.renew = now.Add(5 * time.Second)
	}
	// Shutdown can race the renewal above.
	if err := r.ctx.Err(); err != nil {
		_ = r.controller.SetReadDeadline(now)
		return 0, err
	}
	n, err := streamio.ReadSome(r.body, p)
	if cancelled := r.ctx.Err(); cancelled != nil {
		return n, cancelled
	}
	if r.remaining >= 0 {
		if int64(n) > r.remaining {
			return 0, errUploadSize
		}
		r.remaining -= int64(n)
		if err == io.EOF && r.remaining != 0 {
			return n, io.ErrUnexpectedEOF
		}
	}
	if err == io.EOF {
		_ = r.controller.SetReadDeadline(time.Time{})
	}
	return n, err
}
