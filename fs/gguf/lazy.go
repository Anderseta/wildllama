package gguf

import (
	"encoding/binary"
	"fmt"
	"iter"
)

type lazy[T any] struct {
	count  uint64
	read   func() (T, error)
	values []T
	err    error

	// successFunc is called when all values have been successfully read.
	successFunc func() error
}

func newLazy[T any](f *File, fn func() (T, error)) (*lazy[T], error) {
	it := lazy[T]{read: fn}
	if f.Version == 1 {
		var count uint32
		if err := binary.Read(f.reader, f.byteOrder, &count); err != nil {
			return nil, err
		}
		it.count = uint64(count)
	} else if err := binary.Read(f.reader, f.byteOrder, &it.count); err != nil {
		return nil, err
	}
	if it.count > uint64(maxInt()) {
		return nil, fmt.Errorf("%w GGUF item count %d exceeds maximum %d", ErrUnsupported, it.count, maxInt())
	}

	return &it, nil
}

func (g *lazy[T]) next() (T, bool) {
	var zero T
	if g.read == nil {
		return zero, false
	}
	index := len(g.values)
	if uint64(index) == g.count {
		g.read = nil
		if g.successFunc != nil {
			g.err = g.successFunc()
		}
		return zero, false
	}
	value, err := g.read()
	if err != nil {
		g.err = fmt.Errorf("error reading GGUF item %d: %w", index, err)
		g.read = nil
		return zero, false
	}
	// Large expert tables otherwise copy the parsed descriptors through
	// many intermediate slices. Grow only after another successful read,
	// at most doubling the proven prefix, and stop at the declared count.
	if index == cap(g.values) && index >= 128 {
		next := make([]T, index, min(g.count, 2*uint64(index)))
		copy(next, g.values)
		g.values = next
	}
	g.values = append(g.values, value)
	return value, true
}

func (g *lazy[T]) All() iter.Seq2[int, T] {
	return func(yield func(int, T) bool) {
		for i := range g.count {
			n := int(i)
			if n < len(g.values) {
				if !yield(n, g.values[n]) {
					return
				}
			} else {
				t, ok := g.next()
				if !ok {
					return
				}

				if !yield(n, t) {
					return
				}
			}
		}

		// Finish even empty sections so their derived file offsets are valid.
		g.next()
	}
}

func (g *lazy[T]) rest() {
	for {
		if _, ok := g.next(); !ok {
			return
		}
	}
}

func (g *lazy[T]) Err() error {
	return g.err
}
