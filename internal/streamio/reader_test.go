package streamio

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"testing"
)

type heldClose struct {
	started chan struct{}
	release chan struct{}
	closed  chan struct{}
}

func (b heldClose) Close() error {
	close(b.started) // calling Close twice is a test failure
	<-b.release
	close(b.closed)
	return nil
}

func TestCloseOnCancelJoinsTransport(t *testing.T) {
	body := heldClose{make(chan struct{}), make(chan struct{}), make(chan struct{})}
	ctx, cancel := context.WithCancel(t.Context())
	finish := CloseOnCancel(ctx, body)
	cancel()
	<-body.started
	// Race request completion with the transport returning from Close.
	// synctest.Wait cannot wait on sync.Once's internal mutex.
	joining := make(chan struct{})
	go func() {
		<-joining
		close(body.release)
	}()
	close(joining)
	finish()
	select {
	case <-body.closed:
	default:
		t.Fatal("request returned before the transport finished closing")
	}
	finish()
}

func TestCloseOnCancelNormalExit(t *testing.T) {
	body := heldClose{make(chan struct{}), make(chan struct{}), make(chan struct{})}
	close(body.release)
	ctx, cancel := context.WithCancel(t.Context())
	finish := CloseOnCancel(ctx, body)
	finish()
	cancel()
	finish()
	select {
	case <-body.started:
	default:
		t.Fatal("body leaked after request completed")
	}
}

type fragmentReader struct {
	data  []byte
	chunk int
	end   error
}

func (r *fragmentReader) Read(p []byte) (int, error) {
	n := copy(p, r.data[:min(r.chunk, len(r.data))])
	r.data = r.data[n:]
	if len(r.data) == 0 {
		return n, r.end
	}
	return n, nil
}

func TestExactReadConfirmsLastChunk(t *testing.T) {
	tail := errors.New("interrupted")
	for _, tc := range []struct {
		data      string
		end, want error
	}{
		{"", io.EOF, io.ErrUnexpectedEOF},
		{"abc", io.EOF, nil},
		{"abc", tail, tail},
		{"ab", io.EOF, io.ErrUnexpectedEOF},
		{"abcd", io.EOF, ErrExcessLength},
	} {
		for chunk := 1; chunk <= 3; chunk++ {
			reader := &fragmentReader{data: []byte(tc.data), chunk: chunk, end: tc.end}
			buf := make([]byte, 3)
			if err := ReadExact(reader, buf); !errors.Is(err, tc.want) || tc.want == nil && string(buf) != tc.data {
				t.Fatalf("data=%q chunk=%d end=%v got %q %v, want %v", tc.data, chunk, tc.end, buf, err, tc.want)
			}
		}
	}
}

func TestBufferedReplyBounds(t *testing.T) {
	for _, size := range []int64{-1, 0, 3, 8<<20 + 1, 1<<63 - 1} {
		for _, tail := range []bool{false, true} {
			got, err := ReadReply(&fragmentReader{data: []byte("abc"), chunk: 1, end: io.EOF}, size, tail)
			if size > 3 {
				if err != io.ErrUnexpectedEOF {
					t.Fatalf("length %d: %v", size, err)
				}
			} else if err != nil || string(got) != "abc" || size == 3 && tail && cap(got) == len(got) {
				t.Fatalf("length %d, tail %v: %q, %v", size, tail, got, err)
			}
			stuck := &fragmentReader{data: []byte("abc"), chunk: 0}
			if _, err := ReadReply(stuck, size, tail); err != io.ErrNoProgress {
				t.Fatalf("stuck length %d: %v", size, err)
			}
		}
	}
}

func TestPrefixStopsOnLimitOrEmptyReads(t *testing.T) {
	src := bytes.NewBufferString("1234")
	got, err := ReadPrefix(src, 3)
	if err != nil || string(got) != "123" || src.String() != "4" {
		t.Fatalf("read %q, remaining %q: %v", got, src.String(), err)
	}
	if _, err = ReadPrefix(&pausingReader{pause: 1000, src: src}, 4); !errors.Is(err, io.ErrNoProgress) {
		t.Fatalf("unbounded read: %v", err)
	}
}

func TestLineScannerAcrossBoundaries(t *testing.T) {
	tail := errors.New("interrupted")
	for _, end := range []error{io.EOF, tail} {
		for _, text := range []string{"", "\r", "\r\n", "\n\n\r\n", "1\n2\r\n3\r", "a\r\rb\n\t  \n  ", "\n\r2\nlast", "lead\n" + string(bytes.Repeat([]byte("long"), 80)) + "\r\npartial"} {
			full := text
			if end != io.EOF {
				full = full[:bytes.LastIndexByte([]byte(full), '\n')+1]
			}
			want := bufio.NewScanner(bytes.NewBufferString(full))
			var lines []string
			for want.Scan() {
				lines = append(lines, want.Text())
			}
			for chunk := 1; chunk <= 17; chunk++ {
				s := NewLineScanner(&fragmentReader{[]byte(text), chunk, end}, 7, 1024)
				var got []string
				for s.Scan() {
					got = append(got, s.Text())
				}
				if !slices.Equal(got, lines) || (end == io.EOF && s.Err() != nil) || (end == tail && s.Err() != tail) {
					t.Fatalf("input %q, chunk=%d, end=%v: got %q %v, want %q", text, chunk, end, got, s.Err(), lines)
				}
			}
		}
	}
}

func TestLineScannerLimitIsIndependentOfInitialCapacity(t *testing.T) {
	s := NewLineScanner(bytes.NewBufferString("01234567890123456789\n"), 64, 8)
	if s.Scan() || !errors.Is(s.Err(), bufio.ErrTooLong) {
		t.Fatalf("oversize record passed, err=%v", s.Err())
	}
}

func BenchmarkLineScanner(b *testing.B) {
	for _, n := range []int{64, 512 << 10} {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			data := bytes.Repeat([]byte("x"), n)
			data[len(data)-1] = '\n'
			b.ReportAllocs()
			b.SetBytes(int64(n))
			for b.Loop() {
				s := NewLineScanner(&fragmentReader{data, 1024, io.EOF}, 4096, 1<<20)
				if !s.Scan() || len(s.Bytes()) != n-1 || s.Scan() || s.Err() != nil {
					b.Fatal(s.Err())
				}
			}
		})
	}
}
