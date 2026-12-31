package safetensors

import (
	"bytes"
	"cmp"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/buger/jsonparser"
)

const maxSafetensorsHeaderSize = 100 << 20

// TensorInfo holds tensor metadata from safetensors headers.
type TensorInfo struct {
	Dtype       string  `json:"dtype"`
	Shape       []int32 `json:"shape"`
	DataOffsets []int64 `json:"data_offsets"`
}

// TensorExtractor extracts individual tensors from a safetensors file.
// It provides io.Reader interfaces for each tensor's raw data, enabling
// streaming writes to blobs without loading entire tensors into memory.
type TensorExtractor struct {
	file       *os.File
	fileSize   int64
	dataOffset int64 // Start of tensor data region
	header     map[string]TensorInfo
}

// TensorData holds tensor metadata and a reader for its raw bytes.
type TensorData struct {
	Name   string
	Dtype  string
	Shape  []int32
	Size   int64
	source tensorSource
}

// Keep the validated file extent separate from the mutable public metadata.
// Stacking can join adjacent extents without opening each reader first.
type tensorSource interface {
	Reader() io.Reader
}

type fileSpan struct {
	file       *os.File
	start, end int64
}

func (s fileSpan) Reader() io.Reader {
	return io.NewSectionReader(tensorFile{s.file}, s.start, s.end-s.start)
}

type tensorBytes []byte

func (b tensorBytes) Reader() io.Reader { return bytes.NewReader(b) }

type tensorStack []tensorSource

func (s tensorStack) Reader() io.Reader {
	return &stackReader{parts: s}
}

// Interleaved weights can still need hundreds of sections. Keep just
// the current reader live and stop at the first incomplete section.
type stackReader struct {
	parts   tensorStack
	current io.Reader
}

func (r *stackReader) Read(p []byte) (int, error) {
	for {
		if r.current == nil {
			if len(r.parts) == 0 {
				return 0, io.EOF
			}
			r.current, r.parts = r.parts[0].Reader(), r.parts[1:]
		}
		n, err := r.current.Read(p)
		if err != io.EOF || len(r.parts) == 0 {
			return n, err
		}
		r.current = nil
		if n > 0 {
			return n, nil
		}
	}
}

// WithName returns a shallow copy of TensorData with a different logical tensor
// name and the same underlying data.
func (td *TensorData) WithName(name string) *TensorData {
	if td == nil {
		return nil
	}
	shape := make([]int32, len(td.Shape))
	copy(shape, td.Shape)
	return &TensorData{
		Name:   name,
		Dtype:  td.Dtype,
		Shape:  shape,
		Size:   td.Size,
		source: td.source,
	}
}

// Reader returns an independent reader positioned at the first tensor byte.
func (td *TensorData) Reader() io.Reader {
	return td.source.Reader()
}

// SafetensorsReader returns a reader that outputs a single tensor in the same
// format used by packed expert banks, including scalar shape encoding.
func (td *TensorData) SafetensorsReader() io.Reader {
	return BuildPackedSafetensorsReader([]*TensorData{td})
}

// SafetensorsSize returns the total wrapped size, or zero for invalid input.
func (td *TensorData) SafetensorsSize() int64 {
	header, err := packedHeader([]*TensorData{td}, nil)
	if err != nil {
		return 0
	}
	return int64(len(header)) + td.Size
}

// NewTensorDataFromBytes creates a TensorData from raw tensor bytes.
// This is useful for constructing packed blobs from already-extracted data.
func NewTensorDataFromBytes(name, dtype string, shape []int32, rawData []byte) *TensorData {
	return &TensorData{
		Name:   name,
		Dtype:  dtype,
		Shape:  shape,
		Size:   int64(len(rawData)),
		source: tensorBytes(rawData),
	}
}

// StackTensorData concatenates tensors in source order without materializing
// the weights. File-backed sources must stay open until reading completes.
func StackTensorData(name, dtype string, shape []int32, sources []*TensorData) (*TensorData, error) {
	if len(sources) == 0 {
		return nil, fmt.Errorf("stack_experts expects at least one source")
	}
	var size int64
	for i, s := range sources {
		if s == nil || s.source == nil {
			return nil, fmt.Errorf("stack_experts source %d has no data", i)
		}
		if s.Dtype != sources[0].Dtype {
			return nil, fmt.Errorf("stack_experts source %d dtype %s != %s", i, s.Dtype, sources[0].Dtype)
		}
		if s.Size < 0 || s.Size > maxInt64-size {
			return nil, fmt.Errorf("stack_experts invalid total size at source %d", i)
		}
		size += s.Size
	}
	expected, err := tensorByteSize(dtype, shape)
	if err != nil {
		return nil, err
	}
	if size != expected {
		return nil, fmt.Errorf("stack_experts sources contain %d bytes, output shape requires %d", size, expected)
	}
	return &TensorData{
		Name: name, Dtype: dtype, Shape: slices.Clone(shape), Size: size,
		source: stackSources(sources),
	}, nil
}

// Never sort by offset: source order determines the expert index. Gaps,
// repeated tensors, and shard boundaries must remain separate reads.
func takeTensorSpan(sources []*TensorData) (tensorSource, []*TensorData) {
	part, sources := sources[0].source, sources[1:]
	if span, ok := part.(fileSpan); ok {
		end := span.end
		for len(sources) > 0 {
			next, ok := sources[0].source.(fileSpan)
			if !ok || next.file != span.file || next.start != end {
				break
			}
			end = next.end
			sources = sources[1:]
		}
		if end != span.end {
			span.end = end
			part = span
		}
	}
	return part, sources
}

func stackSources(sources []*TensorData) tensorSource {
	var parts tensorStack
	for len(sources) > 0 {
		var part tensorSource
		part, sources = takeTensorSpan(sources)
		if parts == nil {
			if len(sources) == 0 {
				return part
			}
			parts = make(tensorStack, 0, 1+len(sources))
		}
		parts = append(parts, part)
	}
	return parts
}

// ExtractRawFromSafetensors reads a safetensors-wrapped reader and extracts
// the raw tensor data bytes (stripping the header).
func ExtractRawFromSafetensors(r io.Reader) ([]byte, error) {
	// Read header size (8 bytes, little endian)
	var headerSize uint64
	if err := binary.Read(r, binary.LittleEndian, &headerSize); err != nil {
		return nil, fmt.Errorf("failed to read header size: %w", err)
	}

	if err := validateHeaderSize(headerSize); err != nil {
		return nil, err
	}

	// Skip header
	if _, err := io.CopyN(io.Discard, r, int64(headerSize)); err != nil {
		return nil, fmt.Errorf("failed to skip header: %w", err)
	}

	// Read remaining bytes (the raw tensor data)
	return io.ReadAll(r)
}

// BuildPackedSafetensorsReader builds a streaming io.Reader that outputs a valid
// safetensors file containing multiple tensors. Used for packing expert tensors
// into a single blob without loading all data into memory.
// Each TensorData must have been obtained from GetTensor.
func BuildPackedSafetensorsReader(tensors []*TensorData) io.Reader {
	return BuildPackedSafetensorsReaderWithMetadata(tensors, nil)
}

func readHeaderBytes(f *os.File) ([]byte, int64, int64, error) {
	fileInfo, err := f.Stat()
	if err != nil {
		return nil, 0, 0, fmt.Errorf("failed to stat file: %w", err)
	}
	fileSize := fileInfo.Size()
	if fileSize < 8 {
		return nil, 0, 0, fmt.Errorf("safetensors file is too small: %d bytes", fileSize)
	}

	var headerSize uint64
	if err := binary.Read(f, binary.LittleEndian, &headerSize); err != nil {
		return nil, 0, 0, fmt.Errorf("failed to read header size: %w", err)
	}
	if err := validateHeaderSize(headerSize); err != nil {
		return nil, 0, 0, err
	}
	if headerSize > uint64(fileSize-8) {
		return nil, 0, 0, fmt.Errorf("header size %d exceeds file payload size %d", headerSize, fileSize-8)
	}

	headerBytes := make([]byte, int(headerSize))
	if _, err := io.ReadFull(f, headerBytes); err != nil {
		return nil, 0, 0, fmt.Errorf("failed to read header: %w", err)
	}

	dataOffset := 8 + int64(headerSize)
	return headerBytes, dataOffset, fileSize - dataOffset, nil
}

func validateHeaderSize(headerSize uint64) error {
	if headerSize == 0 {
		return fmt.Errorf("invalid header size: 0")
	}
	if headerSize > maxSafetensorsHeaderSize {
		return fmt.Errorf("header size %d exceeds maximum %d", headerSize, maxSafetensorsHeaderSize)
	}
	return nil
}

// BuildPackedSafetensorsReaderWithMetadata builds a streaming io.Reader that
// outputs a valid safetensors file containing multiple tensors and optional
// metadata.
func BuildPackedSafetensorsReaderWithMetadata(tensors []*TensorData, metadata map[string]string) io.Reader {
	raw, err := packedHeader(tensors, metadata)
	if err != nil {
		return invalidTensorReader{err}
	}
	if len(tensors) == 0 {
		return bytes.NewReader(raw)
	}
	// Header entries remain independent. Coalesce adjacent extents without
	// wrapping interleaved sources in a second level of reader dispatch.
	first, rest := takeTensorSpan(tensors)
	if len(rest) == 0 {
		return io.MultiReader(bytes.NewReader(raw), first.Reader())
	}
	readers := make([]io.Reader, 2, 2+len(rest))
	readers[0], readers[1] = bytes.NewReader(raw), first.Reader()
	for len(rest) != 0 {
		var part tensorSource
		part, rest = takeTensorSpan(rest)
		readers = append(readers, part.Reader())
	}
	return io.MultiReader(readers...)
}

type invalidTensorReader struct{ err error }

func (r invalidTensorReader) Read([]byte) (int, error) { return 0, r.err }

// Validate transformed layouts before emitting any bytes. In particular,
// duplicate keys used to overwrite an offset but leave both payloads behind.
func packedHeader(tensors []*TensorData, metadata map[string]string) ([]byte, error) {
	// Content-addressed blobs must keep encoding/json's lexical key order
	// while their payload offsets follow the original tensor order.
	type field struct {
		name   string
		tensor *TensorData
		offset int64
	}
	// A single weight or an FP8 weight/scale pair, plus optional metadata.
	fields := make([]field, 0, 3)
	if len(tensors) > 2 {
		fields = make([]field, 0, len(tensors)+1)
	}
	var seen map[string]struct{}
	capacity := int64(8 + 2 + 7) // length, braces and up to seven spaces
	var offset int64
	for i, td := range tensors {
		if td == nil || td.source == nil {
			return nil, fmt.Errorf("packed tensor %d has no data source", i)
		}
		if td.Name == "" || td.Name == "__metadata__" || !utf8.ValidString(td.Name) {
			return nil, fmt.Errorf("invalid packed tensor name %q", td.Name)
		}
		// Strictly increasing keys already prove uniqueness. Only build
		// an index if the payload order differs from JSON key order.
		if seen == nil && i > 0 && tensors[i-1].Name >= td.Name {
			seen = make(map[string]struct{}, len(tensors))
			for _, prev := range tensors[:i] {
				seen[prev.Name] = struct{}{}
			}
		}
		if seen != nil {
			if _, exists := seen[td.Name]; exists {
				return nil, fmt.Errorf("duplicate packed tensor %q", td.Name)
			}
			seen[td.Name] = struct{}{}
		}
		size, err := tensorByteSize(td.Dtype, td.Shape)
		if err != nil {
			return nil, fmt.Errorf("packed tensor %q: %w", td.Name, err)
		}
		if td.Size != size || size > maxInt64-offset {
			return nil, fmt.Errorf("packed tensor %q has invalid extent: %d bytes at %d, layout requires %d", td.Name, td.Size, offset, size)
		}
		fields = append(fields, field{td.Name, td, offset})
		// Reserve typical decimal offsets and dimensions. Longer fields
		// and escaped names grow normally, with the exact limit checked below.
		capacity += 64 + int64(len(td.Name)) + int64(len(td.Dtype)) + 6*int64(len(td.Shape))
		offset += size
	}
	var meta []byte
	if len(metadata) > 0 {
		var err error
		meta, err = json.Marshal(metadata)
		if err != nil {
			return nil, err
		}
		fields = append(fields, field{name: "__metadata__"})
		capacity += int64(len(meta)) + 16
	}
	if seen != nil || len(meta) > 0 {
		slices.SortFunc(fields, func(a, b field) int { return strings.Compare(a.name, b.name) })
	}
	// Write directly after the length prefix. Avoid interface boxing and
	// a separate two-element offsets slice for every tensor in a bank.
	b := make([]byte, 8, min(capacity, 8+maxSafetensorsHeaderSize))
	b = append(b, '{')
	for i, f := range fields {
		if i != 0 {
			b = append(b, ',')
		}
		b = appendPackedString(b, f.name)
		b = append(b, ':')
		if f.tensor == nil {
			b = append(b, meta...)
			continue
		}
		b = append(b, `{"dtype":`...)
		b = appendPackedString(b, f.tensor.Dtype)
		b = append(b, `,"shape":[`...)
		for j, dim := range f.tensor.Shape {
			if j != 0 {
				b = append(b, ',')
			}
			b = strconv.AppendInt(b, int64(dim), 10)
		}
		b = append(b, `],"data_offsets":[`...)
		b = strconv.AppendInt(b, f.offset, 10)
		b = append(b, ',')
		b = strconv.AppendInt(b, f.offset+f.tensor.Size, 10)
		b = append(b, ']', '}')
	}
	b = append(b, '}')
	for len(b)%8 != 0 {
		b = append(b, ' ')
	}
	n := len(b) - 8
	if err := validateHeaderSize(uint64(n)); err != nil {
		return nil, err
	}
	if offset > maxInt64-int64(8+n) {
		return nil, fmt.Errorf("packed tensor file exceeds maximum size")
	}
	binary.LittleEndian.PutUint64(b, uint64(n))
	return b, nil
}

// Model keys and dtypes are usually plain ASCII. Delegate all escaping,
// including HTML-sensitive characters and Unicode separators, to encoding/json.
func appendPackedString(dst []byte, s string) []byte {
	for i := 0; i < len(s); i++ {
		c := s[i]
		if c < ' ' || c >= utf8.RuneSelf || c == '"' || c == '\\' || c == '<' || c == '>' || c == '&' {
			quoted, _ := json.Marshal(s)
			return append(dst, quoted...)
		}
	}
	dst = append(dst, '"')
	dst = append(dst, s...)
	return append(dst, '"')
}

// OpenForExtraction opens a safetensors file for tensor extraction.
// The caller must call Close() when done.
func OpenForExtraction(path string) (*TensorExtractor, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("failed to open file: %w", err)
	}

	header, dataOffset, dataSize, err := ReadHeaderFromFile(f)
	if err != nil {
		f.Close()
		return nil, err
	}

	return &TensorExtractor{
		file:       f,
		fileSize:   dataOffset + dataSize,
		dataOffset: dataOffset,
		header:     header,
	}, nil
}

// ReadHeaderFromFile validates a safetensors header on an already open file
// positioned at its start. It returns the tensor index, data offset and
// payload size. The caller retains ownership of the file.
func ReadHeaderFromFile(f *os.File) (map[string]TensorInfo, int64, int64, error) {
	data, offset, size, err := readHeaderBytes(f)
	if err != nil {
		return nil, 0, 0, err
	}
	header, err := DecodeHeader(data, size)
	if err != nil {
		return nil, 0, 0, err
	}
	return header, offset, size, nil
}

// DecodeHeader validates a safetensors JSON header against its payload length.
// It leaves the supplied bytes unchanged and excludes __metadata__ from the result.
func DecodeHeader(headerBytes []byte, dataSize int64) (map[string]TensorInfo, error) {
	header, ordered := compactHeader(headerBytes)
	if header == nil {
		var err error
		header, err = decodeGenericHeader(headerBytes)
		if err != nil {
			return nil, err
		}
	}
	if err := validateTensorHeader(header, dataSize, ordered); err != nil {
		return nil, err
	}
	return header, nil
}

func decodeGenericHeader(headerBytes []byte) (map[string]TensorInfo, error) {
	var header map[string]TensorInfo
	err := json.Unmarshal(headerBytes, &header)
	if typeErr, ok := err.(*json.UnmarshalTypeError); ok {
		// __metadata__ is a string dictionary. Its keys can legally be called
		// "shape" or "data_offsets". Only retry if the type error came from
		// that dictionary; real tensor descriptors must still decode strictly.
		value, kind, end, lookupErr := jsonparser.Get(headerBytes, "__metadata__")
		if lookupErr == nil && kind == jsonparser.Object && typeErr.Offset > int64(end-len(value)) && typeErr.Offset <= int64(end) {
			// Copy only on this unusual path. Callers may still need the
			// original metadata to interpret an adapter.
			headerBytes = bytes.Clone(headerBytes)
			value = headerBytes[end-len(value) : end]
			for i := 1; i < len(value)-1; i++ {
				value[i] = ' '
			}
			err = json.Unmarshal(headerBytes, &header)
		}
	}
	if err != nil {
		return nil, fmt.Errorf("failed to parse header: %w", err)
	}

	if err := checkTensorNames(headerBytes, len(header)); err != nil {
		return nil, fmt.Errorf("invalid safetensors header: %w", err)
	}
	delete(header, "__metadata__")
	return header, nil
}

type tensorRange struct {
	name       string
	start, end int64
}

func validateTensorHeader(header map[string]TensorInfo, dataSize int64, ordered bool) error {
	var ranges []tensorRange
	if !ordered {
		ranges = make([]tensorRange, 0, len(header))
	}
	for name, info := range header {
		if name == "" {
			return fmt.Errorf("safetensors header contains an empty tensor name")
		}
		if len(info.DataOffsets) != 2 {
			return fmt.Errorf("tensor %q has invalid data offsets %v", name, info.DataOffsets)
		}
		start, end := info.DataOffsets[0], info.DataOffsets[1]
		if start < 0 || end < 0 {
			return fmt.Errorf("tensor %q has negative data offsets %v", name, info.DataOffsets)
		}
		if start > end {
			return fmt.Errorf("tensor %q has invalid data offsets %v", name, info.DataOffsets)
		}
		if end > dataSize {
			return fmt.Errorf("tensor %q data offsets %v exceed data size %d", name, info.DataOffsets, dataSize)
		}
		expectedSize, err := tensorByteSize(info.Dtype, info.Shape)
		if err != nil {
			return fmt.Errorf("tensor %q: %w", name, err)
		}
		actualSize := end - start
		if actualSize != expectedSize {
			return fmt.Errorf("tensor %q byte length %d does not match dtype %s shape %v size %d", name, actualSize, info.Dtype, info.Shape, expectedSize)
		}
		if !ordered {
			ranges = append(ranges, tensorRange{name: name, start: start, end: end})
		}
	}

	if ordered {
		return nil
	}
	slices.SortFunc(ranges, func(a, b tensorRange) int {
		if a.start == b.start {
			return cmp.Compare(a.end, b.end)
		}
		return cmp.Compare(a.start, b.start)
	})
	for i := 1; i < len(ranges); i++ {
		prev, cur := ranges[i-1], ranges[i]
		if cur.start < prev.end {
			return fmt.Errorf("tensor %q data offsets overlap tensor %q", cur.name, prev.name)
		}
	}
	return nil
}

func tensorByteSize(dtype string, shape []int32) (int64, error) {
	elemSize, err := tensorDTypeSize(dtype)
	if err != nil {
		return 0, err
	}

	elements := int64(1)
	for _, dim := range shape {
		if dim < 0 {
			return 0, fmt.Errorf("shape contains negative dimension %d", dim)
		}
		if dim == 0 {
			elements = 0
			continue
		}
		if elements > maxInt64/int64(dim) {
			return 0, fmt.Errorf("shape %v overflows element count", shape)
		}
		elements *= int64(dim)
	}
	if elements > maxInt64/elemSize {
		return 0, fmt.Errorf("shape %v dtype %s overflows byte size", shape, dtype)
	}
	return elements * elemSize, nil
}

const maxInt64 = int64(^uint64(0) >> 1)

func tensorDTypeSize(dtype string) (int64, error) {
	switch strings.ToUpper(dtype) {
	case "BOOL", "U8", "I8", "F8_E4M3", "F8_E5M2", "F8_E4M3FN", "F8_E4M3FNUZ", "F8_E5M2FNUZ", "F8_E8M0":
		return 1, nil
	case "BF16", "F16", "U16", "I16":
		return 2, nil
	case "F32", "U32", "I32":
		return 4, nil
	case "F64", "U64", "I64":
		return 8, nil
	default:
		return 0, fmt.Errorf("unsupported dtype %q", dtype)
	}
}

// FileReader returns an independent reader for the entire original file,
// including the header, bounded to the size checked at open. The extractor
// must remain open for the duration of the read.
func (te *TensorExtractor) FileReader() io.Reader {
	return io.NewSectionReader(tensorFile{te.file}, 0, te.fileSize)
}

// GetTensor returns tensor metadata and a reader for extracting a single tensor.
func (te *TensorExtractor) GetTensor(name string) (*TensorData, error) {
	info, ok := te.header[name]
	if !ok {
		return nil, fmt.Errorf("tensor %q not found", name)
	}

	start := te.dataOffset + info.DataOffsets[0]
	size := info.DataOffsets[1] - info.DataOffsets[0]

	return &TensorData{
		Name:   name,
		Dtype:  info.Dtype,
		Shape:  slices.Clone(info.Shape),
		Size:   size,
		source: fileSpan{te.file, start, start + size},
	}, nil
}

// SectionReader bounds reads to the validated extent. EOF inside that extent
// means the file shrank; allowing a MultiReader to advance would lose bytes.
type tensorFile struct{ *os.File }

func (f tensorFile) ReadAt(p []byte, off int64) (int, error) {
	n, err := f.File.ReadAt(p, off)
	if n < len(p) && err == io.EOF {
		err = io.ErrUnexpectedEOF
	}
	return n, err
}

// HasTensor reports whether the header contains a tensor with this exact name.
func (te *TensorExtractor) HasTensor(name string) bool {
	_, ok := te.header[name]
	return ok
}

// ListTensors returns all tensor names in sorted order.
func (te *TensorExtractor) ListTensors() []string {
	names := make([]string, 0, len(te.header))
	for name := range te.header {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}

// TensorCount returns the number of tensors in the file.
func (te *TensorExtractor) TensorCount() int {
	return len(te.header)
}

// Close closes the underlying file.
func (te *TensorExtractor) Close() error {
	return te.file.Close()
}

// ExtractAll returns TensorData for all tensors in the file.
// Each TensorData has a reader that reads from the original file.
// The caller must call Close() on the TensorExtractor when done.
func (te *TensorExtractor) ExtractAll() ([]*TensorData, error) {
	names := te.ListTensors()
	tensors := make([]*TensorData, 0, len(names))

	for _, name := range names {
		td, err := te.GetTensor(name)
		if err != nil {
			return nil, err
		}
		tensors = append(tensors, td)
	}

	return tensors, nil
}
