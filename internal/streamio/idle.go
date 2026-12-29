package streamio

import (
	"context"
	"io"
	"time"
)

// IdleReader cancels an HTTP request only while a body read is pending.
// It uses a single timer across reads. Writes, hashing, checkpointing and
// progress callbacks between reads cannot cause a network timeout.
// The caller owns the request's cancel function and must arrange for Close
// on cancellation if the transport doesn't unblock reads on its own.
type IdleReader struct {
	Ctx     context.Context
	Cancel  context.CancelCauseFunc
	Source  io.Reader
	Timeout time.Duration
	Cause   error
	timer   *time.Timer
}

func (r *IdleReader) Read(p []byte) (int, error) {
	if err := context.Cause(r.Ctx); err != nil {
		return 0, err
	}
	if r.Timeout > 0 {
		if r.timer == nil {
			r.timer = time.AfterFunc(r.Timeout, func() { r.Cancel(r.Cause) })
		} else {
			r.timer.Reset(r.Timeout)
		}
	}
	n, err := ReadSome(r.Source, p)
	if r.timer != nil && !r.timer.Stop() {
		// Never rearm a timer once its callback has started.
		<-r.Ctx.Done()
	}
	if cause := context.Cause(r.Ctx); cause != nil {
		return 0, cause
	}
	return n, err
}
