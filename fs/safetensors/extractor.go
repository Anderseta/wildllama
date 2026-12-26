package safetensors

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"slices"
	"sort"
	"strings"

	"github.com/buger/jsonparser"
)

const maxSafetensorsHeaderSize = 100 << 20

// tensorInfo holds tensor metadata from safetensors headers.
type tensorInfo struct {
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
	header     map[string]tensorInfo
}

// TensorData holds tensor metadata and a reader for its raw bytes.
type TensorData struct {
	Name  string
	Dtype string
	Shape []int32
	Size  int64
	open  func() io.Reader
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
		Name:  name,
		Dtype: td.Dtype,
		Shape: shape,
		Size:  td.Size,
		open:  td.open,
	}
}

// Reader returns an independent reader positioned at the first tensor byte.
func (td *TensorData) Reader() io.Reader {
	return td.open()
}

// safetensorsHeader builds the JSON header for a minimal safetensors blob
// containing a single tensor keyed by its name.
func (td *TensorData) safetensorsHeader() []byte {
	header := map[string]any{
		td.Name: tensorInfo{
			Dtype:       td.Dtype,
			Shape:       td.Shape,
			DataOffsets: []int64{0, td.Size},
		},
	}
	headerJSON, _ := json.Marshal(header)

	// Pad header to 8-byte alignment
	padding := (8 - len(headerJSON)%8) % 8
	headerJSON = append(headerJSON, bytes.Repeat([]byte(" "), padding)...)
	return headerJSON
}

// SafetensorsReader returns a reader that outputs the tensor wrapped in
// minimal safetensors format. This allows using mlx_load_safetensors on
// individual tensor blobs for native zero-copy loading.
// The tensor is keyed by its name in the safetensors header.
func (td *TensorData) SafetensorsReader() io.Reader {
	headerJSON := td.safetensorsHeader()

	// Build header with size prefix
	headerBuf := new(bytes.Buffer)
	binary.Write(headerBuf, binary.LittleEndian, uint64(len(headerJSON)))
	headerBuf.Write(headerJSON)

	// Return multi-reader: header + tensor data
	return io.MultiReader(headerBuf, td.Reader())
}

// SafetensorsSize returns the total size of the safetensors-wrapped tensor.
func (td *TensorData) SafetensorsSize() int64 {
	headerJSON := td.safetensorsHeader()
	return 8 + int64(len(headerJSON)) + td.Size
}

// NewTensorDataFromBytes creates a TensorData from raw tensor bytes.
// This is useful for constructing packed blobs from already-extracted data.
func NewTensorDataFromBytes(name, dtype string, shape []int32, rawData []byte) *TensorData {
	return &TensorData{
		Name:  name,
		Dtype: dtype,
		Shape: shape,
		Size:  int64(len(rawData)),
		open:  func() io.Reader { return bytes.NewReader(rawData) },
	}
}

// StackTensorData concatenates tensors in source order without materializing
// the weights. File-backed sources must stay open until reading completes.
func StackTensorData(name, dtype string, shape []int32, sources []*TensorData) (*TensorData, error) {
	if len(sources) == 0 {
		return nil, fmt.Errorf("stack_experts expects at least one source")
	}
	parts := make([]func() io.Reader, len(sources))
	var size int64
	for i, s := range sources {
		if s == nil || s.open == nil {
			return nil, fmt.Errorf("stack_experts source %d has no data", i)
		}
		if s.Dtype != sources[0].Dtype {
			return nil, fmt.Errorf("stack_experts source %d dtype %s != %s", i, s.Dtype, sources[0].Dtype)
		}
		if s.Size < 0 || s.Size > maxInt64-size {
			return nil, fmt.Errorf("stack_experts invalid total size at source %d", i)
		}
		size += s.Size
		parts[i] = s.open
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
		open: func() io.Reader {
			readers := make([]io.Reader, len(parts))
			for i, open := range parts {
				readers[i] = open()
			}
			return io.MultiReader(readers...)
		},
	}, nil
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
	// Build the header with sequential data offsets
	header := make(map[string]any, len(tensors)+1)
	var offset int64
	for _, td := range tensors {
		header[td.Name] = tensorInfo{
			Dtype:       td.Dtype,
			Shape:       td.Shape,
			DataOffsets: []int64{offset, offset + td.Size},
		}
		offset += td.Size
	}
	if len(metadata) > 0 {
		header["__metadata__"] = metadata
	}

	headerJSON, _ := json.Marshal(header)

	// Pad header to 8-byte alignment
	padding := (8 - len(headerJSON)%8) % 8
	headerJSON = append(headerJSON, bytes.Repeat([]byte(" "), padding)...)

	// Build header with size prefix
	headerBuf := new(bytes.Buffer)
	binary.Write(headerBuf, binary.LittleEndian, uint64(len(headerJSON)))
	headerBuf.Write(headerJSON)

	// Build multi-reader: header + all tensor data readers
	readers := make([]io.Reader, 0, 1+len(tensors))
	readers = append(readers, headerBuf)
	for _, td := range tensors {
		readers = append(readers, td.Reader())
	}

	return io.MultiReader(readers...)
}

// OpenForExtraction opens a safetensors file for tensor extraction.
// The caller must call Close() when done.
func OpenForExtraction(path string) (*TensorExtractor, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("failed to open file: %w", err)
	}

	headerBytes, dataOffset, dataSize, err := readHeaderBytes(f)
	if err != nil {
		f.Close()
		return nil, err
	}

	var header map[string]tensorInfo
	err = json.Unmarshal(headerBytes, &header)
	if typeErr, ok := err.(*json.UnmarshalTypeError); ok {
		// __metadata__ is a string dictionary. Its keys can legally be called
		// "shape" or "data_offsets". Only retry if the type error came from
		// that dictionary; real tensor descriptors must still decode strictly.
		value, kind, end, lookupErr := jsonparser.Get(headerBytes, "__metadata__")
		if lookupErr == nil && kind == jsonparser.Object && typeErr.Offset > int64(end-len(value)) && typeErr.Offset <= int64(end) {
			// The header buffer belongs to this reader. Leave an empty object
			// in place so even a large header needs no second byte buffer.
			for i := 1; i < len(value)-1; i++ {
				value[i] = ' '
			}
			err = json.Unmarshal(headerBytes, &header)
		}
	}
	if err != nil {
		f.Close()
		return nil, fmt.Errorf("failed to parse header: %w", err)
	}

	if err := checkTensorNames(headerBytes, len(header)); err != nil {
		f.Close()
		return nil, fmt.Errorf("invalid safetensors header: %w", err)
	}
	delete(header, "__metadata__")
	if err := validateTensorHeader(header, dataSize); err != nil {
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

type tensorRange struct {
	name       string
	start, end int64
}

func validateTensorHeader(header map[string]tensorInfo, dataSize int64) error {
	ranges := make([]tensorRange, 0, len(header))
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
		ranges = append(ranges, tensorRange{name: name, start: start, end: end})
	}

	sort.Slice(ranges, func(i, j int) bool {
		if ranges[i].start == ranges[j].start {
			return ranges[i].end < ranges[j].end
		}
		return ranges[i].start < ranges[j].start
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

	file := tensorFile{te.file}
	return &TensorData{
		Name:  name,
		Dtype: info.Dtype,
		Shape: slices.Clone(info.Shape),
		Size:  size,
		open:  func() io.Reader { return io.NewSectionReader(file, start, size) },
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
	sort.Strings(names)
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
