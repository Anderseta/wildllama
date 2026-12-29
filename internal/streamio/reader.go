package streamio

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"io"
	"sync"
)

// CloseOnCancel interrupts a pending read even when a transport stops
// watching its request context after the headers. The caller must defer
// the returned function to join a concurrent Close or close on normal exit.
func CloseOnCancel(ctx context.Context, body io.Closer) func() {
	closeBody := sync.OnceFunc(func() { _ = body.Close() })
	stop := context.AfterFunc(ctx, closeBody)
	return func() {
		stop()
		closeBody()
	}
}

// ReadSome tolerates transient empty reads permitted by io.Reader, but stops
// a broken reader from spinning in json.Decoder or io.Copy. The empty-read
// bound matches bufio.Reader's. Network reads still use their own deadline.
func ReadSome(r io.Reader, p []byte) (int, error) {
	for range 100 {
		n, err := r.Read(p)
		if n != 0 || err != nil || len(p) == 0 {
			return n, err
		}
	}
	return 0, io.ErrNoProgress
}

// ContextReader checks cancellation on both sides of a file read. In
// particular, io.Copy treats a last chunk with io.EOF as a successful write.
type ContextReader struct {
	Ctx context.Context
	R   io.Reader
}

func (r ContextReader) Read(p []byte) (int, error) {
	if err := r.Ctx.Err(); err != nil {
		return 0, err
	}
	n, err := ReadSome(r.R, p)
	if err == nil || err == io.EOF {
		if cancelled := r.Ctx.Err(); cancelled != nil {
			return 0, cancelled
		}
	}
	return n, err
}

// Reader remembers a terminal error reported alongside valid bytes. A JSON or
// multipart decoder can accept those bytes and otherwise lose the error when
// it checks for the end of the body with another Read.
type Reader struct {
	io.Reader
	end error
}

func (r *Reader) Read(p []byte) (int, error) {
	if r.end != nil {
		return 0, r.end
	}
	n, err := ReadSome(r.Reader, p)
	r.end = err
	return n, err
}

// ReadPrefix caps diagnostics and small metadata bodies, including on
// transports which return empty reads without reporting EOF.
func ReadPrefix(r io.Reader, limit int64) ([]byte, error) {
	return io.ReadAll(io.LimitReader(&Reader{Reader: r}, limit))
}

var ErrExcessLength = errors.New("body exceeds Content-Length")

// ReadExact fills the caller's admitted allocation. ReadFull alone can
// discard a transport error that arrived with the last expected byte.
func ReadExact(r io.Reader, dst []byte) error {
	src := &Reader{Reader: r}
	if _, err := io.ReadFull(src, dst); err != nil {
		if err == io.EOF {
			return io.ErrUnexpectedEOF
		}
		return err
	}
	var extra [1]byte
	if n, err := src.Read(extra[:]); err != nil && err != io.EOF {
		return err
	} else if n != 0 {
		return ErrExcessLength
	}
	return nil
}

// NewLineScanner reads complete events, accepting an unterminated last
// line only at a clean end of stream.
func NewLineScanner(body io.Reader, initial, limit int) *bufio.Scanner {
	s := bufio.NewScanner(body)
	s.Buffer(make([]byte, 0, max(0, min(initial, limit))), limit)
	// Scanner retains the whole unfinished record when it refills its
	// buffer. Search only the new bytes, including after a buffer growth.
	scanned := 0
	s.Split(func(data []byte, atEOF bool) (int, []byte, error) {
		if i := bytes.IndexByte(data[scanned:], '\n'); i >= 0 {
			end := scanned + i
			scanned = 0
			return end + 1, bytes.TrimSuffix(data[:end], []byte{'\r'}), nil
		}
		// Keep complete lines returned alongside a transport error, but
		// only let a clean EOF delimit an unterminated final event.
		if atEOF {
			scanned = 0
			if s.Err() == nil && len(data) > 0 {
				return len(data), bytes.TrimSuffix(data, []byte{'\r'}), nil
			}
			return 0, nil, nil
		}
		scanned = len(data)
		return 0, nil, nil
	})
	return s
}
