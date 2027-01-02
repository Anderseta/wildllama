package middleware

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"math"
	"net/http"
	"strconv"
	"strings"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/openai"
)

// WriteEmbeddingBatch bounds the extra encoding space for validated, finite
// local vectors of equal width. Other inputs must use the normal JSON encoder.
// Only write to a known final response writer. Other adapters may need the
// whole JSON document in a single Write. False leaves the original path intact.
func WriteEmbeddingBatch(c *gin.Context, resp api.EmbedResponse) bool {
	rows := resp.Embeddings
	const minValues = 4096
	if len(rows) == 0 || len(rows[0]) <= (minValues-1)/len(rows) || c.Writer.Status() != http.StatusOK {
		return false
	}
	w := c.Writer
	adapter, compat := w.(*EmbedWriter)
	asBase64 := false
	var metadata any
	var marker string
	if compat {
		w = adapter.ResponseWriter
		asBase64 = strings.EqualFold(adapter.encodingFormat, "base64")
		resp.Embeddings = rows[:0]
		metadata = openai.ToEmbeddingList(adapter.model, resp, adapter.encodingFormat)
		marker = `"data":null`
	} else if c.FullPath() == "/api/embed" {
		resp.Embeddings = nil
		metadata = resp
		marker = `"embeddings":null`
	} else {
		return false
	}
	// Preserve the API structs' metadata, escaping and optional fields. A
	// quoted field name can't match an escaped string inside a JSON value.
	header, err := json.Marshal(metadata)
	if err != nil {
		return false
	}
	before, after, ok := bytes.Cut(header, []byte(marker))
	if !ok {
		return false
	}
	if compat {
		w.Header().Set("Content-Type", "application/json")
	} else if len(w.Header()["Content-Type"]) == 0 {
		w.Header().Set("Content-Type", "application/json; charset=utf-8")
	}
	prefix := header[:len(before)+len(marker)-len("null")]
	if err := writeEmbeddingRows(c.Request.Context(), w, prefix, after, rows, compat, asBase64); err != nil {
		_ = c.Error(err)
		c.Abort()
	}
	return true
}

// Keep one clean block across requests. Concurrent encoders never wait on
// another response (the client may be reading over a slow connection).
const embeddingBlockSize = 32 << 10

var embeddingBlock = make(chan *[embeddingBlockSize]byte, 1)

// Borrow completed float rows from the response block. No vectors or encoded
// data are retained beyond this write. Bitwise equality preserves signed zero.
type embeddingWireRow struct {
	values []float32
	wire   []byte
}

func (r embeddingWireRow) matches(row []float32) bool {
	if len(r.values) != len(row) {
		return false
	}
	for i, v := range row {
		if math.Float32bits(v) != math.Float32bits(r.values[i]) {
			return false
		}
	}
	return true
}

// The local runner's vectors have already passed finite-value validation
// during normalization. Keep only a small chunk of the encoded batch live.
func writeEmbeddingRows(ctx context.Context, w io.Writer, prefix, suffix []byte, rows [][]float32, compat, asBase64 bool) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	var block *[embeddingBlockSize]byte
	select {
	case block = <-embeddingBlock:
	default:
		block = new([embeddingBlockSize]byte)
	}
	defer func() {
		clear(block[:])
		select {
		case embeddingBlock <- block:
		default:
		}
	}()
	buf := block[:0]
	var recent [4]embeddingWireRow
	used := 0
	flush := func() error {
		if err := ctx.Err(); err != nil {
			return err
		}
		n, err := w.Write(buf)
		if err == nil && n != len(buf) {
			err = io.ErrShortWrite
		}
		buf = buf[:0]
		used = 0
		return err
	}
	buf = append(buf, prefix...)
	buf = append(buf, '[')
	for index, row := range rows {
		if cap(buf)-len(buf) < 128 {
			if err := flush(); err != nil {
				return err
			}
		}
		if index > 0 {
			buf = append(buf, ',')
		}
		if compat {
			buf = append(buf, `{"object":"embedding","embedding":`...)
		}
		switch {
		case asBase64:
			buf = append(buf, '"')
			for len(row) > 0 {
				if cap(buf)-len(buf) < 1024+64 {
					if err := flush(); err != nil {
						return err
					}
				}
				n := min(len(row), (cap(buf)-len(buf)-64)/16*3)
				buf = openai.AppendEmbeddingBase64(buf, row[:n])
				row = row[n:]
			}
			buf = append(buf, '"')
		case row == nil:
			buf = append(buf, "null"...)
		default:
			var hit []byte
			for i := 0; i < min(used, len(recent)); i++ {
				if recent[i].matches(row) {
					hit = recent[i].wire
					break
				}
			}
			start := len(buf)
			if hit != nil {
				if cap(buf)-len(buf) < len(hit)+64 {
					if err := flush(); err != nil {
						return err
					}
					start = 0
				}
				// Write cannot change the block, and append permits overlap
				// when a flush moved the destination back to the start.
				buf = append(buf, hit...)
			} else {
				buf = append(buf, '[')
				for j, v := range row {
					if cap(buf)-len(buf) < 96 {
						if err := flush(); err != nil {
							return err
						}
						start = -1 // the row spans multiple blocks
					}
					if j != 0 {
						buf = append(buf, ',')
					}
					buf = appendEmbeddingFloat(buf, v)
				}
				buf = append(buf, ']')
			}
			if start >= 0 && len(row) >= 16 && (hit == nil || used == 0) {
				recent[used%len(recent)] = embeddingWireRow{row, buf[start:]}
				used++
			}
		}
		if compat {
			buf = append(buf, `,"index":`...)
			buf = strconv.AppendInt(buf, int64(index), 10)
			buf = append(buf, '}')
		}
	}
	buf = append(buf, ']')
	if cap(buf)-len(buf) < len(suffix)+1 {
		if err := flush(); err != nil {
			return err
		}
	}
	buf = append(buf, suffix...)
	if compat {
		buf = append(buf, '\n')
	}
	return flush()
}

// Match encoding/json's float32 exponent boundaries and unpadded exponents.
func appendEmbeddingFloat(dst []byte, v float32) []byte {
	abs := float32(math.Abs(float64(v)))
	if abs == 0 {
		if math.Float32bits(v) != 0 {
			dst = append(dst, '-')
		}
		return append(dst, '0')
	}
	if abs >= 1e-6 && abs < 1e21 {
		return strconv.AppendFloat(dst, float64(v), 'f', -1, 32)
	}
	dst = strconv.AppendFloat(dst, float64(v), 'e', -1, 32)
	n := len(dst)
	if dst[n-4] == 'e' && dst[n-3] == '-' && dst[n-2] == '0' {
		dst[n-2] = dst[n-1]
		dst = dst[:n-1]
	}
	return dst
}
