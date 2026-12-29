// Package streamio handles complete request and response bodies shared by runners.
package streamio

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
)

type Decoder struct {
	*json.Decoder
	body *Reader
}

func NewDecoder(r io.Reader) Decoder {
	body := &Reader{Reader: r}
	return Decoder{Decoder: json.NewDecoder(body), body: body}
}

// DecodeOne accepts a single JSON document and trailing JSON whitespace.
// Check the rest in fixed blocks, without decoding or buffering another value.
func (d Decoder) DecodeOne(ctx context.Context, dst any, kind string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := d.Decode(dst); err != nil {
		return err
	}
	rest := io.MultiReader(d.Buffered(), d.body)
	var block [512]byte
	for {
		if err := ctx.Err(); err != nil {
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
				return fmt.Errorf("unexpected data after %s", kind)
			}
		}
		if err == io.EOF {
			return ctx.Err()
		}
	}
}
