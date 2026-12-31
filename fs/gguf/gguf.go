package gguf

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/maphash"
	"io"
	"iter"
	"math/bits"
	"os"
	"slices"
	"strings"
	"sync"
	"unicode/utf8"
)

const (
	MaxStringLength = 16 << 20
	MaxArraySize    = 64 << 20

	MaxTensorDims = 4
	// Video and image checkpoints can store 3D convolutions as five
	// separate axes. Never pass those descriptors to the text backend.
	maxMediaTensorDims = 5
)

const (
	typeUint8 uint32 = iota
	typeInt8
	typeUint16
	typeInt16
	typeUint32
	typeInt32
	typeFloat32
	typeBool
	typeString
	typeArray
	typeUint64
	typeInt64
	typeFloat64
)

var ErrUnsupported = errors.New("unsupported")

type File struct {
	Magic   [4]byte
	Version uint32

	keyValues     *lazy[KeyValue]
	tensors       *lazy[TensorInfo]
	offset        int64
	dataAlignment uint64
	checkedSize   int64

	file         *os.File
	reader       *bufferedReader
	tensorFields [maxMediaTensorDims*8 + 12]byte
	media        bool
	shapeBuf     []uint64
	nameBuf      strings.Builder
	indexOnce    sync.Once
	tensorIndex  map[string]int
	fullIndex    tensorNameIndex

	maxArraySize int
	byteOrder    binary.ByteOrder
}

func Open(path string) (*File, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	f := &File{file: file, maxArraySize: -1}
	if err := f.readHeader(); err != nil {
		if closeErr := f.Close(); closeErr != nil {
			return nil, errors.Join(err, closeErr)
		}
		return nil, err
	}
	f.tensors.successFunc = func() error {
		return f.finishTensorData(f.KeyValue("general.alignment"))
	}
	return f, nil
}

func (f *File) readHeader() (err error) {
	if f.reader == nil {
		f.reader = newBufferedReader(f.file, 32<<10)
	} else {
		f.reader.Reset(f.file)
		f.reader.offset = 0
	}

	if _, err := io.ReadFull(f.reader, f.Magic[:]); err != nil {
		return err
	}

	switch {
	case bytes.Equal(f.Magic[:], []byte("GGUF")):
		f.byteOrder = binary.LittleEndian
	case bytes.Equal(f.Magic[:], []byte("FUGG")):
		f.byteOrder = binary.BigEndian
	default:
		return fmt.Errorf("%w file type %v", ErrUnsupported, f.Magic)
	}

	if err := binary.Read(f.reader, f.byteOrder, &f.Version); err != nil {
		return err
	}

	if f.Version < 1 || f.Version > 3 {
		return fmt.Errorf("%w version %v", ErrUnsupported, f.Version)
	}

	f.tensors, err = newLazy(f, f.readTensor)
	if err != nil {
		return err
	}

	f.keyValues, err = newLazy(f, f.readKeyValue)
	if err != nil {
		return err
	}

	return nil
}

func (f *File) finishTensorData(value KeyValue) error {
	offset := f.reader.offset
	alignment, err := tensorAlignment(value)
	if err != nil {
		return err
	}
	padding := (alignment - offset%alignment) % alignment
	if offset < 0 || uint64(padding) > maxInt64()-uint64(offset) {
		return fmt.Errorf("%w tensor data alignment overflows", ErrUnsupported)
	}
	f.offset = offset + padding
	f.dataAlignment = uint64(alignment)
	return nil
}

func tensorAlignment(value KeyValue) (int64, error) {
	if !value.Valid() {
		return 32, nil
	}
	// Native GGUF offsets use power-of-two padding and a uint32 field.
	n, ok := value.Any().(uint32)
	if !ok {
		return 0, fmt.Errorf("%w general.alignment must be uint32", ErrUnsupported)
	}
	if n == 0 || n&(n-1) != 0 {
		return 0, fmt.Errorf("%w alignment %d is not a power of two", ErrUnsupported, n)
	}
	return int64(n), nil
}

func (f *File) readTensor() (TensorInfo, error) {
	limit := uint32(MaxTensorDims)
	if f.media {
		limit = maxMediaTensorDims
	}
	// Most expert descriptors fit entirely in the current input window.
	// Keep the scalar reader for refill boundaries and legacy terminators.
	if f.Version > 1 && f.reader.Buffered() >= 24 {
		buf, _ := f.reader.Peek(f.reader.Buffered())
		n := f.byteOrder.Uint64(buf)
		if n <= MaxStringLength && n <= uint64(len(buf)-24) {
			start := 12 + int(n)
			dims := f.byteOrder.Uint32(buf[start-4:])
			if dims <= limit {
				end := start + 8*int(dims) + 12
				if end <= len(buf) {
					tensor, err := f.decodeTensor(f.tensorName(buf[8:start-4]), dims, buf[start:end])
					_ = f.reader.discard(end)
					return tensor, err
				}
			}
		}
	}
	name, err := readString(f)
	if err != nil {
		return TensorInfo{}, err
	}

	dims, err := f.reader.uint32(f.byteOrder)
	if err != nil {
		return TensorInfo{}, err
	}
	if dims > limit {
		return TensorInfo{}, fmt.Errorf("%w tensor dimensions %d exceeds maximum %d", ErrUnsupported, dims, limit)
	}

	// The remaining fields have a bounded length. Decode them together
	// even when the record straddles a buffered read.
	fields := f.tensorFields[:int(dims)*8+12]
	if _, err := io.ReadFull(f.reader, fields); err != nil {
		return TensorInfo{}, err
	}
	return f.decodeTensor(name, dims, fields)
}

// Pack the common short names in bounded, immutable chunks. A single
// returned expert name can keep at most one chunk alive after Close.
func (f *File) tensorName(raw []byte) string {
	const chunk = 4096
	if f.tensors.count < 128 || len(raw) == 0 || len(raw) > chunk {
		return string(raw)
	}
	if f.nameBuf.Cap()-f.nameBuf.Len() < len(raw) {
		f.nameBuf.Reset()
		f.nameBuf.Grow(chunk)
	}
	first := f.nameBuf.Len()
	f.nameBuf.Write(raw)
	return f.nameBuf.String()[first:]
}

// Names must survive both the native C string boundary and JSON metadata
// round trips. Tokenizer values, in contrast, can contain arbitrary bytes.
func validGGUFName(name string) bool {
	return name != "" && strings.IndexByte(name, 0) < 0 && utf8.ValidString(name)
}

func (f *File) decodeTensor(name string, dims uint32, fields []byte) (TensorInfo, error) {
	if !validGGUFName(name) {
		return TensorInfo{}, fmt.Errorf("%w invalid GGUF tensor name", ErrUnsupported)
	}
	width := int(dims) * 8
	// Small, independent slabs avoid a heap object per expert tensor.
	// Cap each slice so appending to a shape cannot change the next one.
	if len(f.shapeBuf) < int(dims) {
		f.shapeBuf = make([]uint64, max(uint64(dims), min(f.tensors.count, 256)*MaxTensorDims))
	}
	shape := f.shapeBuf[:dims:dims]
	f.shapeBuf = f.shapeBuf[dims:]
	// Pick the wire order once for the complete descriptor. Direct loads
	// avoid an interface dispatch for every axis of every expert.
	var kind uint32
	var offset uint64
	if f.byteOrder == binary.LittleEndian {
		for i := range dims {
			shape[i] = binary.LittleEndian.Uint64(fields[i*8:])
		}
		kind = binary.LittleEndian.Uint32(fields[width:])
		offset = binary.LittleEndian.Uint64(fields[width+4:])
	} else {
		for i := range dims {
			shape[i] = binary.BigEndian.Uint64(fields[i*8:])
		}
		kind = binary.BigEndian.Uint32(fields[width:])
		offset = binary.BigEndian.Uint64(fields[width+4:])
	}

	ti := TensorInfo{
		Name:   name,
		Offset: offset,
		Shape:  shape,
		Type:   TensorType(kind),
	}
	if _, ok := ti.numValues(); !ok {
		return TensorInfo{}, fmt.Errorf("%w tensor %q element count overflows", ErrUnsupported, ti.Name)
	}
	if f.tensorIndex != nil {
		// The lazy reader appends this descriptor immediately after return.
		if _, found := f.tensorIndex[name]; !found {
			f.tensorIndex[name] = len(f.tensors.values)
		}
	}
	return ti, nil
}

func (f *File) readKeyValue() (KeyValue, error) {
	key, err := readString(f)
	if err != nil {
		return KeyValue{}, err
	}
	if !validGGUFName(key) {
		return KeyValue{}, fmt.Errorf("%w invalid GGUF metadata key", ErrUnsupported)
	}

	t, err := f.reader.uint32(f.byteOrder)
	if err != nil {
		return KeyValue{}, err
	}

	value, err := func() (any, error) {
		switch t {
		case typeUint8:
			return read[uint8](f)
		case typeInt8:
			return read[int8](f)
		case typeUint16:
			return read[uint16](f)
		case typeInt16:
			return read[int16](f)
		case typeUint32:
			return f.reader.uint32(f.byteOrder)
		case typeInt32:
			return read[int32](f)
		case typeUint64:
			return f.reader.uint64(f.byteOrder)
		case typeInt64:
			return read[int64](f)
		case typeFloat32:
			return read[float32](f)
		case typeFloat64:
			return read[float64](f)
		case typeBool:
			return read[bool](f)
		case typeString:
			return readString(f)
		case typeArray:
			return readArray(f, key)
		default:
			return nil, fmt.Errorf("%w type %d", ErrUnsupported, t)
		}
	}()
	if err != nil {
		return KeyValue{}, err
	}
	// The architecture becomes the prefix of model-specific metadata keys.
	// It must identify the same keys in Go, JSON and the native loader.
	if key == "general.architecture" {
		if arch, ok := value.(string); !ok || !validGGUFName(arch) {
			return KeyValue{}, fmt.Errorf("%w invalid GGUF general.architecture", ErrUnsupported)
		}
	}

	return KeyValue{
		Key:   key,
		Value: Value{value},
	}, nil
}

func read[T uint8 | int8 | uint16 | int16 | int32 | int64 | float32 | float64 | bool](f *File) (t T, err error) {
	// Use the same bounded scratch as the length and tag readers.
	raw := f.reader.word[:binary.Size(t)]
	if _, err = io.ReadFull(f.reader, raw); err != nil {
		return t, err
	}
	_, err = binary.Decode(raw, f.byteOrder, &t)
	return t, err
}

func readString(f *File) (string, error) {
	n, err := f.reader.uint64(f.byteOrder)
	if err != nil {
		return "", err
	}

	length, err := checkedLength(n, "string", MaxStringLength)
	if err != nil {
		return "", err
	}

	if f.Version == 1 && length == 0 {
		return "", fmt.Errorf("%w version 1 string has zero length", ErrUnsupported)
	}
	// Copy directly out of the input window. A long chat template should
	// neither enlarge the file's scratch space nor need a second full copy.
	var value string
	var long strings.Builder
	for left := length; left > 0; {
		take := min(left, f.reader.Size())
		raw, err := f.reader.Peek(take)
		if err != nil {
			_ = f.reader.discard(len(raw))
			if err == io.EOF && (left < length || len(raw) > 0) {
				err = io.ErrUnexpectedEOF
			}
			return "", err
		}
		if take == length {
			value = string(raw)
		} else {
			if left == length && f.file != nil {
				if info, err := f.file.Stat(); err == nil && int64(length) <= info.Size()-f.reader.offset {
					long.Grow(length)
				}
			}
			long.Write(raw)
			value = long.String()
		}
		_ = f.reader.discard(take)
		left -= take
	}
	if f.Version == 1 {
		if value[length-1] != 0 {
			return "", fmt.Errorf("%w version 1 string is not null terminated", ErrUnsupported)
		}
		value = value[:length-1]
	}

	return value, nil
}

func readArray(f *File, key string) (any, error) {
	t, err := f.reader.uint32(f.byteOrder)
	if err != nil {
		return nil, err
	}

	n, err := f.reader.uint64(f.byteOrder)
	if err != nil {
		return nil, err
	}

	// Metadata-only imports and secondary shards normally skip all tables
	// longer than one element. Keep a bounded signature of layer layout
	// tables so SplitLayout can compare them without retaining the arrays.
	if f.maxArraySize >= 0 && n > uint64(f.maxArraySize) && n <= maxSignatureLayers &&
		(t <= typeInt32 || t == typeUint64 || t == typeInt64 || t == typeBool) && needsLayerSignature(key) {
		limit := f.maxArraySize
		f.maxArraySize = int(n)
		raw, err := readArrayElements(f, t, n)
		f.maxArraySize = limit
		if err != nil {
			return nil, err
		}
		return skippedArray{size: int(n), signature: summarizeLayers(Value{raw}, key)}, nil
	}
	return readArrayElements(f, t, n)
}

func readArrayElements(f *File, t uint32, n uint64) (any, error) {
	switch t {
	case typeUint8:
		return readArrayData[uint8](f, n)
	case typeInt8:
		return readArrayData[int8](f, n)
	case typeUint16:
		return readArrayData[uint16](f, n)
	case typeInt16:
		return readArrayData[int16](f, n)
	case typeUint32:
		return readArrayData[uint32](f, n)
	case typeInt32:
		return readArrayData[int32](f, n)
	case typeUint64:
		return readArrayData[uint64](f, n)
	case typeInt64:
		return readArrayData[int64](f, n)
	case typeFloat32:
		return readArrayData[float32](f, n)
	case typeFloat64:
		return readArrayData[float64](f, n)
	case typeBool:
		return readArrayData[bool](f, n)
	case typeString:
		return readArrayString(f, n)
	default:
		return nil, fmt.Errorf("%w type %d", ErrUnsupported, t)
	}
}

type skippedArray struct {
	size      int
	signature *layerSignature
}

func readArrayData[T any](f *File, n uint64) (any, error) {
	size, err := checkedLength(n, "array size", MaxArraySize)
	if err != nil {
		return nil, err
	}
	var value T
	width := binary.Size(value)
	if width <= 0 || size > maxInt()/width {
		return nil, fmt.Errorf("%w array byte size overflows", ErrUnsupported)
	}
	if f.maxArraySize >= 0 && size > f.maxArraySize {
		if err := f.skipPayload(size * width); err != nil {
			return nil, err
		}
		return skippedArray{size: size}, nil
	}

	capacity := min(size, 4096)
	if size > capacity && f.file != nil {
		// Most numeric vocabulary tables fit in one MiB. Reserve that space
		// only when the actual file can supply every declared element.
		if info, err := f.file.Stat(); err == nil && int64(size*width) <= info.Size()-f.reader.offset {
			capacity = min(size, (1<<20)/width)
		}
	}
	s := make([]T, 0, capacity)
	for len(s) < size {
		start := len(s)
		count := min(4096, size-start)
		s = slices.Grow(s, count)[:start+count]
		nbytes := count * width
		if nbytes > f.reader.Size() {
			if err := binary.Read(f.reader, f.byteOrder, s[start:]); err != nil {
				return nil, err
			}
			continue
		}
		// Decode directly from the shared input buffer. binary.Read allocates
		// another byte slice for each chunk before converting its elements.
		raw, err := f.reader.Peek(nbytes)
		if err != nil {
			_ = f.reader.discard(len(raw))
			if err == io.EOF && len(raw) > 0 {
				err = io.ErrUnexpectedEOF
			}
			return nil, err
		}
		if _, err := binary.Decode(raw, f.byteOrder, s[start:]); err != nil {
			return nil, err
		}
		_ = f.reader.discard(nbytes)
	}

	return s, nil
}

// Omitted score/type arrays may span megabytes. A regular file can skip
// them without pulling each page from storage. Seek is allowed past EOF,
// so prove the whole range exists first, and keep the original read/EOF
// behavior for short inputs. The OS file cursor includes bufio read-ahead.
func (f *File) skipPayload(n int) error {
	r := f.reader
	if f.file != nil && n-r.Buffered() >= 2*r.Size() {
		if info, err := f.file.Stat(); err == nil && info.Mode().IsRegular() && int64(n) <= info.Size()-r.offset {
			end := r.offset + int64(n)
			if _, err := f.file.Seek(end, io.SeekStart); err != nil {
				return err
			}
			r.Reset(f.file)
			r.offset = end
			return nil
		}
	}
	return r.discard(n)
}

func readArrayString(f *File, n uint64) (any, error) {
	size, err := checkedLength(n, "array size", MaxArraySize)
	if err != nil {
		return nil, err
	}
	keep := f.maxArraySize < 0 || size <= f.maxArraySize
	var values []string
	var packed strings.Builder
	if keep {
		capacity := min(size, 4096)
		// A string needs at least its length prefix. Avoid repeatedly
		// growing a vocabulary, but cap upfront storage even on large files.
		if size > capacity && f.file != nil {
			if info, err := f.file.Stat(); err == nil && int64(size)*8 <= info.Size()-f.reader.offset {
				capacity = min(size, 256<<10)
			}
		}
		values = make([]string, 0, capacity)
	}

	little := f.byteOrder == binary.LittleEndian
	if !keep && little && f.Version > 1 && f.reader.Size() <= MaxStringLength {
		return skipStringArrayLE(f, size)
	}
	for left := size; left > 0; {
		// Tokenizer vocabularies contain many short strings. Consume complete
		// records from the existing buffer together, without reading ahead of
		// the array. Boundary records use the normal length and EOF checks.
		buf, _ := f.reader.Peek(f.reader.Buffered())
		used := 0
		for left > 0 && len(buf)-used >= 8 {
			length := binary.LittleEndian.Uint64(buf[used : used+8])
			if !little {
				length = binary.BigEndian.Uint64(buf[used : used+8])
			}
			start := used + 8
			if length > MaxStringLength || length > uint64(len(buf)-start) {
				break
			}
			end := start + int(length)
			valueEnd := end
			if f.Version == 1 {
				if length == 0 || buf[end-1] != 0 {
					break // let the scalar reader report the precise format error
				}
				valueEnd--
			}
			if keep {
				// Keep short vocabulary entries in bounded, immutable chunks.
				// No returned string can reference the reusable reader buffer.
				const chunk = 16 << 10
				token := buf[start:valueEnd]
				if size > 4096 && len(token) > 0 && len(token) <= chunk {
					if packed.Cap()-packed.Len() < len(token) {
						packed.Reset()
						packed.Grow(chunk)
					}
					at := packed.Len()
					packed.Write(token)
					values = append(values, packed.String()[at:])
				} else {
					values = append(values, string(token))
				}
			}
			used = end
			left--
		}
		if used > 0 {
			// Peek returned all of these bytes, so Discard cannot refill or fail.
			_ = f.reader.discard(used)
		}
		if left == 0 {
			break
		}
		if keep {
			value, err := readString(f)
			if err != nil {
				return nil, err
			}
			values = append(values, value)
		} else if err := skipString(f); err != nil {
			return nil, err
		}
		left--
	}

	if !keep {
		return skippedArray{size: size}, nil
	}
	return values, nil
}

// The scheduler normally omits the tokenizer. Walk only complete
// length-prefixed records in the window, which fits MaxStringLength.
// Use the checked scalar path at boundaries, including oversized values.
func skipStringArrayLE(f *File, size int) (any, error) {
	for left := size; left > 0; {
		buf, _ := f.reader.Peek(f.reader.Buffered())
		used := 0
		for left > 0 && used <= len(buf)-8 {
			n := binary.LittleEndian.Uint64(buf[used:])
			if n > uint64(len(buf)-used-8) {
				break
			}
			used += 8 + int(n)
			left--
		}
		if used != 0 {
			_ = f.reader.discard(used)
		}
		if left > 0 {
			if err := skipString(f); err != nil {
				return nil, err
			}
			left--
		}
	}
	return skippedArray{size: size}, nil
}

func skipString(f *File) error {
	length, err := f.reader.uint64(f.byteOrder)
	if err != nil {
		return err
	}
	n, err := checkedLength(length, "string length", MaxStringLength)
	if err != nil {
		return err
	}
	if f.Version == 1 {
		if n == 0 {
			return fmt.Errorf("%w version 1 string has zero length", ErrUnsupported)
		}
		if err := f.reader.discard(n - 1); err != nil {
			return err
		}
		terminator, err := read[uint8](f)
		if err != nil {
			return err
		}
		if terminator != 0 {
			return fmt.Errorf("%w version 1 string is not null terminated", ErrUnsupported)
		}
		return nil
	}
	return f.skipPayload(n)
}

func checkedLength(n uint64, kind string, max uint64) (int, error) {
	if n > uint64(maxInt()) {
		return 0, fmt.Errorf("%w %s %d exceeds maximum %d", ErrUnsupported, kind, n, maxInt())
	}
	if n > max {
		return 0, fmt.Errorf("%w %s %d exceeds maximum %d", ErrUnsupported, kind, n, max)
	}
	return int(n), nil
}

func maxInt() int {
	return int(^uint(0) >> 1)
}

func maxInt64() uint64 {
	return 1<<63 - 1
}

func (f *File) stopReading() {
	if f.keyValues != nil {
		f.keyValues.read = nil
	}
	if f.tensors != nil {
		f.tensors.read = nil
	}
}

func (f *File) Close() error {
	f.stopReading()
	if f.file == nil {
		return nil
	}
	return f.file.Close()
}

func (f *File) KeyValue(key string) KeyValue {
	if strings.HasPrefix(key, "split.") || strings.HasPrefix(key, "adapter.") {
		if v := f.exactKeyValue(key); v.Valid() {
			return v
		}
	}
	if !strings.HasPrefix(key, "general.") && !strings.HasPrefix(key, "tokenizer.") {
		key = f.KeyValue("general.architecture").String() + "." + key
	}
	return f.exactKeyValue(key)
}

func (f *File) exactKeyValue(key string) KeyValue {
	if index := slices.IndexFunc(f.keyValues.values, func(kv KeyValue) bool {
		return kv.Key == key
	}); index >= 0 {
		return f.keyValues.values[index]
	}

	for keyValue, ok := f.keyValues.next(); ok; keyValue, ok = f.keyValues.next() {
		if keyValue.Key == key {
			return keyValue
		}
	}

	return KeyValue{}
}

func (f *File) NumKeyValues() int {
	return int(f.keyValues.count)
}

func (f *File) KeyValues() iter.Seq2[int, KeyValue] {
	return f.keyValues.All()
}

func (f *File) finishKeyValues() {
	f.keyValues.rest()
	if f.keyValues.Err() != nil {
		// The tensor table starts after the complete metadata section. Bytes
		// following an invalid key/value have no known record boundary.
		f.tensors.read = nil
	}
}

func (f *File) TensorInfo(name string) TensorInfo {
	if i := f.tensorPosition(name); i >= 0 {
		return cloneTensorInfo(f.tensors.values[i])
	}
	return TensorInfo{}
}

// HasTensor avoids copying the shape for migration capability checks.
func (f *File) HasTensor(name string) bool {
	i := f.tensorPosition(name)
	return i >= 0 && f.tensors.values[i].Valid()
}

// HasTensorPrefix scans only names, without copying descriptor shapes.
func (f *File) HasTensorPrefix(prefix string) bool {
	f.finishKeyValues()
	for _, t := range f.tensors.All() {
		if strings.HasPrefix(t.Name, prefix) {
			return true
		}
	}
	return false
}

// For a complete table, index the existing names without copying string
// headers into a second map. Each slot stores the descriptor number plus
// one, with zero for empty. At most half the slots are occupied.
type tensorNameIndex struct {
	seed      maphash.Seed
	slots     []uint32
	mask      uint32
	duplicate int
}

func (idx *tensorNameIndex) slot(items []TensorInfo, name string) (int, uint32) {
	// Scale the hash into the exact slot range without rounding the
	// allocation up to a power of two. Use spare bits in the slot for
	// a fingerprint to avoid fetching unrelated names on collisions.
	hash := maphash.String(idx.seed, name)
	high, _ := bits.Mul64(hash, uint64(len(idx.slots)))
	tag := uint32(hash) &^ idx.mask
	pos := int(high)
	for {
		n := idx.slots[pos]
		if n == 0 || (n&^idx.mask == tag && items[(n&idx.mask)-1].Name == name) {
			return pos, tag
		}
		pos++
		if pos == len(idx.slots) {
			pos = 0
		}
	}
}

const tensorIndexThreshold = 128

func (f *File) indexCompleteTable() {
	items := f.tensors.values
	if !f.fullIndex.extend(items, 0, len(items)) {
		f.indexLazyTable()
	}
}

// Descriptor numbers survive relocation of the combined shard table. Only
// rehash the prefix when the slot count or the fingerprint mask must grow.
func (idx *tensorNameIndex) extend(items []TensorInfo, start, capacity int) bool {
	if capacity > maxInt()/2 || uint64(capacity) > 1<<32-1 {
		return false
	}
	if len(items) > len(idx.slots)/2 {
		idx.seed = maphash.MakeSeed()
		idx.mask = 1<<bits.Len(uint(capacity)) - 1
		idx.slots = make([]uint32, 2*capacity)
		start = 0
	}
	for i := start; i < len(items); i++ {
		name := items[i].Name
		pos, tag := idx.slot(items, name)
		if idx.slots[pos] == 0 {
			idx.slots[pos] = tag | uint32(i+1)
		} else if idx.duplicate == 0 {
			idx.duplicate = i
		}
	}
	return true
}

// Unchecked lookup can precede the end of the table. Use a growable
// map, sized only from descriptors that have been decoded.
func (f *File) indexLazyTable() {
	items := f.tensors.values
	f.tensorIndex = make(map[string]int, len(items))
	for i, t := range items {
		if _, found := f.tensorIndex[t.Name]; !found {
			f.tensorIndex[t.Name] = i
		}
	}
}

func (f *File) tensorPosition(name string) int {
	if len(f.tensors.values) >= tensorIndexThreshold {
		f.indexOnce.Do(f.indexLazyTable)
		if idx := &f.fullIndex; idx.slots != nil {
			pos, _ := idx.slot(f.tensors.values, name)
			return int(idx.slots[pos]&idx.mask) - 1
		}
		if i, ok := f.tensorIndex[name]; ok {
			return i
		}
	} else {
		for i := range f.tensors.values {
			if f.tensors.values[i].Name == name {
				return i
			}
		}
	}

	f.finishKeyValues()
	for tensor, ok := f.tensors.next(); ok; tensor, ok = f.tensors.next() {
		if tensor.Name == name {
			return len(f.tensors.values) - 1
		}
	}

	return -1
}

func (f *File) NumTensors() int {
	return int(f.tensors.count)
}

// TensorDataOffset returns the byte offset at which tensor data begins. The
// offset is only known after all tensor metadata has been read because GGUF
// stores it after the tensor-info table.
func (f *File) TensorDataOffset() int64 {
	f.finishKeyValues()
	f.finishTensors()
	return f.offset
}

// Reserve only for callers that require the entire table. Early lookups
// and partial iteration can still stop after the first descriptor.
func (f *File) finishTensors() {
	t := f.tensors
	if t.read != nil && t.count >= 128 && cap(t.values) < min(f.NumTensors(), 4096) {
		if info, err := f.file.Stat(); err == nil {
			if capacity := f.tensorCapacity(info.Size()); capacity > cap(t.values) {
				values := make([]TensorInfo, len(t.values), capacity)
				copy(values, t.values)
				t.values = values
			}
		}
	}
	t.rest()
}

// Even the shortest descriptor requires a name length, rank, type and
// offset. Never reserve from an impossible or unbounded header count.
func (f *File) tensorCapacity(size int64) int {
	remaining := size - f.reader.offset
	if remaining < 0 || f.tensors.count-uint64(len(f.tensors.values)) > uint64(remaining)/24 {
		return 0
	}
	return min(f.NumTensors(), 4096)
}

// ReaderAt returns a re-readable reader over the whole file. Together with
// TensorDataOffset it lets callers build section readers for individual
// tensor payloads.
func (f *File) ReaderAt() io.ReaderAt {
	return f.file
}

func (f *File) TensorInfos() iter.Seq2[int, TensorInfo] {
	f.finishKeyValues()
	return func(yield func(int, TensorInfo) bool) {
		// Do not let a caller mutate the validated table through Shape.
		var shapes []uint64
		for i, t := range f.tensors.All() {
			if n := len(t.Shape); n > 0 {
				if len(shapes) < n {
					shapes = make([]uint64, min(64, f.tensors.count)*MaxTensorDims)
				}
				copy(shapes, t.Shape)
				t.Shape, shapes = shapes[:n:n], shapes[n:]
			}
			if !yield(i, t) {
				return
			}
		}
	}
}

// CheckedTensorDataOffset validates all descriptor ranges for clients that
// stream weight data through ReaderAt instead of calling TensorReader.
func (f *File) CheckedTensorDataOffset() (int64, error) {
	offset := f.TensorDataOffset()
	if err := f.Err(); err != nil {
		return 0, err
	}
	stat, err := f.file.Stat()
	if err != nil {
		return 0, err
	}
	if err := f.checkTable(stat.Size()); err != nil {
		return 0, err
	}
	return offset, nil
}

func (f *File) checkTable(size int64) error {
	// A previously validated file may have been truncated between reads.
	if size > 0 && f.checkedSize == size {
		return nil
	}
	keys := make(map[string]struct{}, len(f.keyValues.values))
	for _, kv := range f.keyValues.values {
		if _, found := keys[kv.Key]; found {
			return fmt.Errorf("%w duplicate GGUF metadata key %q", ErrUnsupported, kv.Key)
		}
		keys[kv.Key] = struct{}{}
	}
	if _, _, err := f.validateTensorTable(size, nil); err != nil {
		return err
	}
	f.checkedSize = size
	return nil
}

func (f *File) TensorReader(name string) (TensorInfo, io.Reader, error) {
	t := f.TensorInfo(name)
	if err := f.Err(); err != nil {
		return TensorInfo{}, nil, err
	}
	if t.Name == "" {
		return TensorInfo{}, nil, fmt.Errorf("tensor %s not found", name)
	}
	// fast forward through tensor info if we haven't already
	f.finishTensors()
	if err := f.Err(); err != nil {
		return TensorInfo{}, nil, err
	}

	fileInfo, err := f.file.Stat()
	if err != nil {
		return TensorInfo{}, nil, err
	}
	if err := f.checkTable(fileInfo.Size()); err != nil {
		return TensorInfo{}, nil, err
	}
	offset, numBytes, err := f.tensorRange(t, t.NumValues(), fileInfo.Size())
	if err != nil {
		return TensorInfo{}, nil, err
	}

	return t, io.NewSectionReader(tensorPayload{f.file}, offset, numBytes), nil
}

// SectionReader supplies EOF at the validated end of the tensor. EOF from
// the underlying file inside that section means the payload was truncated.
type tensorPayload struct{ file *os.File }

func (r tensorPayload) ReadAt(p []byte, off int64) (int, error) {
	n, err := r.file.ReadAt(p, off)
	if n < len(p) && err == io.EOF {
		err = io.ErrUnexpectedEOF
	}
	return n, err
}

func (f *File) tensorRange(tensor TensorInfo, values, fileSize int64) (int64, int64, error) {
	numBytes, ok := tensor.bytesForValues(values)
	if values <= 0 || !ok || numBytes == 0 {
		return 0, 0, fmt.Errorf("%w tensor %q size overflows", ErrUnsupported, tensor.Name)
	}
	if tensor.Offset > maxInt64() {
		return 0, 0, fmt.Errorf("%w tensor %q offset %d exceeds maximum %d", ErrUnsupported, tensor.Name, tensor.Offset, maxInt64())
	}
	offset := f.offset + int64(tensor.Offset)
	if offset < f.offset || offset > fileSize || numBytes > fileSize-offset {
		return 0, 0, fmt.Errorf("%w tensor %q offset+size exceeds file size", ErrUnsupported, tensor.Name)
	}
	return offset, numBytes, nil
}

func (f *File) Err() error {
	// Key/value and tensor metadata are read lazily, so parse errors can surface
	// after Open succeeds.
	if f.keyValues != nil {
		if err := f.keyValues.Err(); err != nil {
			return err
		}
	}
	if f.tensors != nil {
		if err := f.tensors.Err(); err != nil {
			return err
		}
	}
	return nil
}
