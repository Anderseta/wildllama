package compatmigrate

// Minimal serial GGUF writer for one-shot compatibility migrations; kept
// unexported so GGUF writing stays local to this package.

import (
	"bufio"
	"cmp"
	"encoding/binary"
	"fmt"
	"io"
	"maps"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/fs/gguf"
)

// outKV is the metadata of the GGUF file a migration is writing.
type outKV map[string]any

func (kv outKV) Len() int {
	return len(kv)
}

// Keys returns the metadata keys in sorted order, matching what the reader
// expects of well-formed GGUF files.
func (kv outKV) Keys() []string {
	return slices.Sorted(maps.Keys(kv))
}

func (kv outKV) Value(key string) any {
	return kv[key]
}

func (kv outKV) String(key string) string {
	v, _ := kv[key].(string)
	return v
}

// outTensor is one tensor of the GGUF file a migration is writing. WriterTo
// provides the tensor payload.
type outTensor struct {
	Name   string
	Kind   uint32
	Offset uint64

	// Shape is the number of elements in each dimension
	Shape []uint64

	io.WriterTo
}

// block returns the tensor's layer index, so tensors sort with their layer.
// Tensors outside any layer sort after them.
func (t *outTensor) block() int {
	// This is called on both sides of every comparison during sorting.
	name, ok := strings.CutPrefix(t.Name, "blk.")
	if !ok {
		return math.MaxInt
	}
	token, _, ok := strings.Cut(name, ".")
	if !ok {
		return math.MaxInt
	}
	n, err := strconv.Atoi(token)
	if err != nil {
		return math.MaxInt
	}

	return n
}

func (t *outTensor) size() int64 {
	return gguf.TensorInfo{Type: gguf.TensorType(t.Kind), Shape: t.Shape}.NumBytes()
}

// writeGGUF writes kv and tensors to f as a GGUF v3 file.
func writeGGUF(f *os.File, kv outKV, ts []*outTensor) error {
	arch := kv.String("general.architecture")
	if arch == "" {
		return fmt.Errorf("architecture not set")
	}
	if slices.Contains(ts, nil) {
		return fmt.Errorf("missing GGUF tensor")
	}

	if err := binary.Write(f, binary.LittleEndian, []byte("GGUF")); err != nil {
		return err
	}

	if err := binary.Write(f, binary.LittleEndian, uint32(3)); err != nil {
		return err
	}

	if err := binary.Write(f, binary.LittleEndian, uint64(len(ts))); err != nil {
		return err
	}

	if err := binary.Write(f, binary.LittleEndian, uint64(kv.Len())); err != nil {
		return err
	}

	// A tokenizer can have hundreds of thousands of short tokens. Batch
	// header writes, then flush before seeking to the tensor payloads.
	header := bufio.NewWriterSize(f, 64<<10)
	for _, key := range kv.Keys() {
		k := key
		if !strings.HasPrefix(k, arch+".") &&
			!strings.HasPrefix(k, "general.") &&
			!strings.HasPrefix(k, "adapter.") &&
			!strings.HasPrefix(k, "tokenizer.") {
			k = arch + "." + k
			if _, ok := kv[k]; ok {
				return fmt.Errorf("duplicate GGUF metadata key %q", k)
			}
		}
		if err := writeKV(header, k, kv.Value(key)); err != nil {
			return err
		}
	}

	slices.SortStableFunc(
		ts,
		func(a, b *outTensor) int {
			return cmp.Or(
				cmp.Compare(a.block(), b.block()),
				cmp.Compare(a.Name, b.Name),
			)
		},
	)

	alignment := uint32(32)
	if raw, ok := kv["general.alignment"]; ok {
		n, ok := raw.(uint32)
		if !ok || n == 0 || n&(n-1) != 0 {
			return fmt.Errorf("invalid GGUF alignment %v", raw)
		}
		alignment = n
	}

	var s int64
	for i := range ts {
		t := ts[i]
		size := t.size()
		if size <= 0 || len(t.Shape) > gguf.MaxTensorDims || size > math.MaxInt64-s ||
			t.Name == "" || strings.ContainsRune(t.Name, 0) || t.WriterTo == nil {
			return fmt.Errorf("invalid tensor %q with shape %v and type %d", t.Name, t.Shape, t.Kind)
		}
		if i > 0 && ts[i-1].Name == t.Name {
			return fmt.Errorf("duplicate tensor %q", t.Name)
		}
		t.Offset = uint64(s)
		if err := writeTensorInfo(header, t); err != nil {
			return err
		}
		s += size
		pad := padding(s, int64(alignment))
		if pad > math.MaxInt64-s {
			return fmt.Errorf("tensor %q alignment overflows", t.Name)
		}
		s += pad
	}

	if err := header.Flush(); err != nil {
		return err
	}
	offset, err := f.Seek(0, io.SeekCurrent)
	if err != nil {
		return err
	}
	offset += padding(offset, int64(alignment))
	if offset < 0 || s > math.MaxInt64-offset {
		return fmt.Errorf("GGUF file size overflows")
	}

	for _, t := range ts {
		// A later offset write can hide an incomplete payload behind a
		// zero-filled hole. Check each tensor before publishing the blob.
		w := io.NewOffsetWriter(f, offset+int64(t.Offset))
		n, err := t.WriteTo(w)
		if err != nil {
			return fmt.Errorf("write tensor %q: %w", t.Name, err)
		}
		written, err := w.Seek(0, io.SeekCurrent)
		if err != nil {
			return err
		}
		if want := t.size(); n != want || written != want {
			return fmt.Errorf("tensor %q wrote %d bytes (reported %d), expected %d", t.Name, written, n, want)
		}
	}

	return nil
}

const (
	ggufTypeUint8 uint32 = iota
	ggufTypeInt8
	ggufTypeUint16
	ggufTypeInt16
	ggufTypeUint32
	ggufTypeInt32
	ggufTypeFloat32
	ggufTypeBool
	ggufTypeString
	ggufTypeArray
	ggufTypeUint64
	ggufTypeInt64
	ggufTypeFloat64
)

func writeKV(w io.Writer, k string, v any) error {
	if err := binary.Write(w, binary.LittleEndian, uint64(len(k))); err != nil {
		return err
	}

	if err := binary.Write(w, binary.LittleEndian, []byte(k)); err != nil {
		return err
	}

	switch v := v.(type) {
	case int32:
		return writeValue(w, ggufTypeInt32, v)
	case int64:
		return writeValue(w, ggufTypeInt64, v)
	case uint32:
		return writeValue(w, ggufTypeUint32, v)
	case uint64:
		return writeValue(w, ggufTypeUint64, v)
	case float32:
		return writeValue(w, ggufTypeFloat32, v)
	case float64:
		return writeValue(w, ggufTypeFloat64, v)
	case bool:
		return writeValue(w, ggufTypeBool, v)
	case string:
		return writeString(w, v)
	case []int8:
		return writeArray(w, ggufTypeInt8, v)
	case []uint8:
		return writeArray(w, ggufTypeUint8, v)
	case []int32:
		return writeArray(w, ggufTypeInt32, v)
	case []int64:
		return writeArray(w, ggufTypeInt64, v)
	case []uint32:
		return writeArray(w, ggufTypeUint32, v)
	case []uint64:
		return writeArray(w, ggufTypeUint64, v)
	case []float32:
		return writeArray(w, ggufTypeFloat32, v)
	case []string:
		return writeArray(w, ggufTypeString, v)
	case []bool:
		return writeArray(w, ggufTypeBool, v)
	default:
		return fmt.Errorf("improper type for '%s'", k)
	}
}

func writeTensorInfo(w io.Writer, t *outTensor) error {
	if err := binary.Write(w, binary.LittleEndian, uint64(len(t.Name))); err != nil {
		return err
	}

	if err := binary.Write(w, binary.LittleEndian, []byte(t.Name)); err != nil {
		return err
	}

	if err := binary.Write(w, binary.LittleEndian, uint32(len(t.Shape))); err != nil {
		return err
	}

	for _, n := range t.Shape {
		if err := binary.Write(w, binary.LittleEndian, n); err != nil {
			return err
		}
	}

	if err := binary.Write(w, binary.LittleEndian, t.Kind); err != nil {
		return err
	}

	return binary.Write(w, binary.LittleEndian, t.Offset)
}

func writeValue[V any](w io.Writer, t uint32, v V) error {
	if err := binary.Write(w, binary.LittleEndian, t); err != nil {
		return err
	}

	return binary.Write(w, binary.LittleEndian, v)
}

func writeString(w io.Writer, s string) error {
	if err := binary.Write(w, binary.LittleEndian, ggufTypeString); err != nil {
		return err
	}

	if err := binary.Write(w, binary.LittleEndian, uint64(len(s))); err != nil {
		return err
	}

	_, err := io.Copy(w, strings.NewReader(s))
	return err
}

func writeArray[S ~[]E, E any](w io.Writer, t uint32, s S) error {
	if err := binary.Write(w, binary.LittleEndian, ggufTypeArray); err != nil {
		return err
	}

	if err := binary.Write(w, binary.LittleEndian, t); err != nil {
		return err
	}

	if err := binary.Write(w, binary.LittleEndian, uint64(len(s))); err != nil {
		return err
	}

	if t == ggufTypeString {
		var length [8]byte
		for _, e := range any(s).([]string) {
			binary.LittleEndian.PutUint64(length[:], uint64(len(e)))
			if _, err := w.Write(length[:]); err != nil {
				return err
			}

			if _, err := io.WriteString(w, e); err != nil {
				return err
			}
		}
		return nil
	}

	return binary.Write(w, binary.LittleEndian, s)
}

func padding(offset, align int64) int64 {
	return (align - offset%align) % align
}
