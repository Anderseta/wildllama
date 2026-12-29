package streamio

import (
	"context"
	"errors"
	"io"
	"strings"
	"testing"
)

type finalChunk string

func (c *finalChunk) Read(p []byte) (int, error) {
	if *c == "" {
		return 0, io.EOF
	}
	n := copy(p, *c)
	*c = (*c)[n:]
	return n, io.ErrUnexpectedEOF
}

type pausingReader struct {
	pause int
	src   io.Reader
}

func (r *pausingReader) Read(p []byte) (int, error) {
	if r.pause > 0 {
		r.pause--
		return 0, nil
	}
	return r.src.Read(p)
}

func TestDecodeOneToleratesAPauseButStopsOnNoProgress(t *testing.T) {
	for _, count := range []int{1, 1000} {
		for _, after := range []bool{false, true} {
			pause := &pausingReader{pause: count, src: strings.NewReader(" ")}
			var body io.Reader = io.MultiReader(pause, strings.NewReader("{}"))
			if after {
				body = io.MultiReader(strings.NewReader("{}"), pause)
			}
			err := NewDecoder(body).DecodeOne(t.Context(), new(any), "input")
			if count == 1 && err != nil || count > 1 && !errors.Is(err, io.ErrNoProgress) {
				t.Errorf("count=%d after=%v: %v", count, after, err)
			}
		}
	}
}

func TestDecodeOne(t *testing.T) {
	for _, test := range []struct {
		in    string
		valid bool
	}{
		{"{} \r\n\t", true}, {"{}" + strings.Repeat(" ", 10000), true}, {"{} {}", false}, {"{}\v", false}, {"", false},
	} {
		var value struct{}
		err := NewDecoder(strings.NewReader(test.in)).DecodeOne(t.Context(), &value, "input")
		if (err == nil) != test.valid {
			t.Fatalf("length %d: %v", len(test.in), err)
		}
	}
	for _, trailing := range []string{"{}", " \n"} {
		last := finalChunk(trailing)
		var src io.Reader = &last
		if trailing != "{}" {
			src = io.MultiReader(strings.NewReader("{}"), src)
		}
		var value any
		if err := NewDecoder(src).DecodeOne(t.Context(), &value, "input"); !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Fatal(err)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := NewDecoder(strings.NewReader("{}")).DecodeOne(ctx, new(any), "input"); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
