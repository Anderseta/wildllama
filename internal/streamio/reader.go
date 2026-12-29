package streamio

import (
	"bufio"
	"bytes"
	"context"
	"io"
)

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

// NewLineScanner reads complete events, accepting an unterminated last
// line only at a clean end of stream.
func NewLineScanner(body io.Reader, initial, limit int) *bufio.Scanner {
	s := bufio.NewScanner(body)
	s.Buffer(make([]byte, 0, initial), limit)
	s.Split(func(data []byte, atEOF bool) (int, []byte, error) {
		// ScanLines treats every read error as EOF. Only a clean EOF can
		// delimit an unterminated event, even if it looks like valid JSON.
		// Keep any complete lines returned alongside a transport error.
		if atEOF && s.Err() != nil && bytes.IndexByte(data, '\n') < 0 {
			return 0, nil, nil
		}
		return bufio.ScanLines(data, atEOF)
	})
	return s
}
