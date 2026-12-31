package safetensors

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
)

func compactFixture(t testing.TB, count int, reverse bool) ([]byte, int64) {
	t.Helper()
	var out bytes.Buffer
	out.WriteString(`{"__metadata__":{"format":"pt"}`)
	for i := range count {
		n := i
		if reverse {
			n = count - 1 - i
		}
		fmt.Fprintf(&out, `,"model.layers.%d.mlp.experts.%d.gate_proj.weight":{"dtype":"BF16","shape":[64,256],"data_offsets":[%d,%d]}`, i/64, i%64, n*32768, (n+1)*32768)
	}
	out.WriteString("}    ")
	return out.Bytes(), int64(count * 32768)
}

func BenchmarkDecodeExpertHeader(b *testing.B) {
	for _, reverse := range []bool{false, true} {
		b.Run(fmt.Sprintf("reverse=%t", reverse), func(b *testing.B) {
			data, size := compactFixture(b, 2048, reverse)
			b.ReportAllocs()
			for b.Loop() {
				header, err := DecodeHeader(data, size)
				if err != nil || len(header) != 2048 {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestCompactHeaderMatchesGeneric(t *testing.T) {
	for _, reverse := range []bool{false, true} {
		data, size := compactFixture(t, 257, reverse)
		// Exercise case preservation, escaped keys, ranks 0 through 5,
		// empty tensors and offsets wider than uint32.
		data = bytes.Replace(data, []byte(`"model.layers.0.`), []byte(`"ação\"0.`), 1)
		data = append(bytes.TrimSuffix(data, []byte("}    ")), []byte(`,"scalar":{"dtype":"u8","shape":[],"data_offsets":[4294967297,4294967298]},"five":{"dtype":"I16","shape":[1,0,2,3,4],"data_offsets":[4294967298,4294967298]}}`)...)
		size += 1 << 33
		generic, err := decodeGenericHeader(data)
		if err != nil {
			t.Fatal(err)
		}
		if err := validateTensorHeader(generic, size, false); err != nil {
			t.Fatal(err)
		}
		if compact, ordered := compactHeader(data); compact == nil || ordered == reverse {
			t.Fatalf("unexpected compact decision, reverse=%v, ordered=%v", reverse, ordered)
		}
		before := bytes.Clone(data)
		got, err := DecodeHeader(data, size)
		if err != nil || !bytes.Equal(data, before) {
			t.Fatal("decode failed or mutated header", err)
		}
		clear(data)
		if !reflect.DeepEqual(got, generic) {
			t.Fatal("compact header differs from generic decoder")
		}
		for k, info := range got {
			if cap(info.Shape) != len(info.Shape) || cap(info.DataOffsets) != 2 {
				t.Fatalf("unbounded slab slice for %s", k)
			}
			_ = append(info.Shape, 42)
			_ = append(info.DataOffsets, 43)
		}
		if !reflect.DeepEqual(got, generic) {
			t.Fatal("append modified a neighboring tensor")
		}
	}
}

func TestCompactHeaderFallbackAndValidation(t *testing.T) {
	data, size := compactFixture(t, 128, false)
	const src = `"model.layers.0.mlp.experts.0.gate_proj.weight":{"dtype":"BF16","shape":[64,256],"data_offsets":[0,32768]}`
	for _, tc := range []struct {
		name, replacement string
		valid             bool
	}{
		{"field-order", `"w":{"shape":[64,256],"dtype":"BF16","data_offsets":[0,32768]}`, true},
		{"large-rank", `"w":{"dtype":"BF16","shape":[1,1,1,1,64,256],"data_offsets":[0,32768]}`, true},
		{"unicode", `"\u0061":{"dtype":"BF16","shape":[64,256],"data_offsets":[0,32768]}`, true},
		{"overlap", `"w":{"dtype":"BF16","shape":[64,256],"data_offsets":[1,32769]}`, false},
		{"too-wide", `"w":{"dtype":"BF16","shape":[2147483648,256],"data_offsets":[0,32768]}`, false},
		{"negative", `"w":{"dtype":"BF16","shape":[-64,256],"data_offsets":[0,32768]}`, false},
		{"overflow", `"w":{"dtype":"BF16","shape":[64,256],"data_offsets":[0,9223372036854775808]}`, false},
		{"length", `"w":{"dtype":"BF16","shape":[64,256],"data_offsets":[0,32767]}`, false},
		{"duplicate", src + "," + src, false},
		{"duplicate-metadata", src + `,"__metadata__":{}`, false},
		{"invalid-number", `"w":{"dtype":"BF16","shape":[064,256],"data_offsets":[0,32768]}`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw := bytes.Replace(data, []byte(src), []byte(tc.replacement), 1)
			got, err := DecodeHeader(raw, size)
			if (err == nil) != tc.valid {
				t.Fatalf("valid=%t, err=%v", tc.valid, err)
			}
			if tc.valid {
				want, err := decodeGenericHeader(raw)
				if err != nil || !reflect.DeepEqual(got, want) {
					t.Fatal("fallback differs", err)
				}
			}
		})
	}
	if _, err := DecodeHeader(data, size-1); err == nil {
		t.Fatal("accepted truncated payload")
	}
	if _, err := DecodeHeader(append(data, '{'), size); err == nil {
		t.Fatal("accepted trailing JSON")
	}
}

// createTestSafetensors creates a minimal valid safetensors file with the given tensors.
func createTestSafetensors(t *testing.T, path string, tensors map[string]struct {
	dtype string
	shape []int32
	data  []byte
},
) {
	t.Helper()

	header := make(map[string]TensorInfo)
	var offset int
	var allData []byte

	// Sort names for deterministic file layout
	names := make([]string, 0, len(tensors))
	for name := range tensors {
		names = append(names, name)
	}
	slices.Sort(names)

	for _, name := range names {
		info := tensors[name]
		header[name] = TensorInfo{
			Dtype:       info.dtype,
			Shape:       info.shape,
			DataOffsets: []int64{int64(offset), int64(offset + len(info.data))},
		}
		allData = append(allData, info.data...)
		offset += len(info.data)
	}

	headerJSON, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("failed to marshal header: %v", err)
	}

	// Pad to 8-byte alignment
	padding := (8 - len(headerJSON)%8) % 8
	headerJSON = append(headerJSON, bytes.Repeat([]byte(" "), padding)...)

	f, err := os.Create(path)
	if err != nil {
		t.Fatalf("failed to create file: %v", err)
	}
	defer f.Close()

	if err := binary.Write(f, binary.LittleEndian, uint64(len(headerJSON))); err != nil {
		t.Fatalf("failed to write header size: %v", err)
	}
	if _, err := f.Write(headerJSON); err != nil {
		t.Fatalf("failed to write header: %v", err)
	}
	if _, err := f.Write(allData); err != nil {
		t.Fatalf("failed to write data: %v", err)
	}
}

func TestReadHeaderFromFileLeavesPayloadUnread(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model.safetensors")
	createRawSafetensors(t, path, map[string]any{
		"tensor": TensorInfo{Dtype: "F32", Shape: []int32{1}, DataOffsets: []int64{0, 4}},
	}, []byte("data"))
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	header, offset, size, err := ReadHeaderFromFile(f)
	if err != nil || header["tensor"].Dtype != "F32" || size != 4 {
		t.Fatal(header, size, err)
	}
	if pos, err := f.Seek(0, io.SeekCurrent); err != nil || pos != offset {
		t.Fatal(pos, offset, err)
	}
	if data, err := io.ReadAll(f); err != nil || string(data) != "data" {
		t.Fatal(string(data), err)
	}
}

func createRawSafetensors(t testing.TB, path string, header map[string]any, data []byte) {
	t.Helper()

	headerJSON, err := json.Marshal(header)
	if err != nil {
		t.Fatalf("failed to marshal header: %v", err)
	}
	padding := (8 - len(headerJSON)%8) % 8
	headerJSON = append(headerJSON, bytes.Repeat([]byte(" "), padding)...)

	f, err := os.Create(path)
	if err != nil {
		t.Fatalf("failed to create file: %v", err)
	}
	defer f.Close()
	if err := binary.Write(f, binary.LittleEndian, uint64(len(headerJSON))); err != nil {
		t.Fatalf("failed to write header size: %v", err)
	}
	if _, err := f.Write(headerJSON); err != nil {
		t.Fatalf("failed to write header: %v", err)
	}
	if _, err := f.Write(data); err != nil {
		t.Fatalf("failed to write data: %v", err)
	}
}

func TestOpenForExtraction(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "test.safetensors")

	// 4 float32 values = 16 bytes
	data := make([]byte, 16)
	binary.LittleEndian.PutUint32(data[0:4], 0x3f800000)   // 1.0
	binary.LittleEndian.PutUint32(data[4:8], 0x40000000)   // 2.0
	binary.LittleEndian.PutUint32(data[8:12], 0x40400000)  // 3.0
	binary.LittleEndian.PutUint32(data[12:16], 0x40800000) // 4.0

	createTestSafetensors(t, path, map[string]struct {
		dtype string
		shape []int32
		data  []byte
	}{
		"test_tensor": {dtype: "F32", shape: []int32{2, 2}, data: data},
	})

	ext, err := OpenForExtraction(path)
	if err != nil {
		t.Fatalf("OpenForExtraction failed: %v", err)
	}
	defer ext.Close()

	if ext.TensorCount() != 1 {
		t.Errorf("TensorCount() = %d, want 1", ext.TensorCount())
	}

	names := ext.ListTensors()
	if len(names) != 1 || names[0] != "test_tensor" {
		t.Errorf("ListTensors() = %v, want [test_tensor]", names)
	}
}

func TestFileReaderPreservesValidatedExtent(t *testing.T) {
	path := filepath.Join(t.TempDir(), "weights.safetensors")
	createRawSafetensors(t, path, map[string]any{
		"__metadata__": map[string]string{"shape": "producer shape"},
		"a":            TensorInfo{"U8", []int32{4}, []int64{0, 4}},
	}, []byte{1, 2, 3, 4})
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	ext, err := OpenForExtraction(path)
	if err != nil {
		t.Fatal(err)
	}
	defer ext.Close()
	first := ext.FileReader()
	if _, err := io.CopyN(io.Discard, first, 8); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, int64(len(want)+4)); err != nil {
		t.Fatal(err)
	}
	if got, err := io.ReadAll(ext.FileReader()); err != nil || !bytes.Equal(got, want) {
		t.Fatalf("whole file = %d bytes, %v, expected original %d bytes", len(got), err, len(want))
	}
	if got, err := io.ReadAll(first); err != nil || !bytes.Equal(got, want[8:]) {
		t.Fatalf("partial reader = %d bytes, %v, expected %d bytes", len(got), err, len(want)-8)
	}
}

func TestOpenForExtractionRejectsDuplicateTensorNames(t *testing.T) {
	const header = `{"w":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"\u0077":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}`
	var file bytes.Buffer
	if err := binary.Write(&file, binary.LittleEndian, uint64(len(header))); err != nil {
		t.Fatal(err)
	}
	file.WriteString(header)
	file.Write([]byte{1, 2})
	path := filepath.Join(t.TempDir(), "weights.safetensors")
	if err := os.WriteFile(path, file.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	if ext, err := OpenForExtraction(path); err == nil {
		ext.Close()
		t.Fatal("accepted two different payloads under the same tensor name")
	} else if !strings.Contains(err.Error(), "duplicate") {
		t.Fatalf("expected a duplicate tensor error, got %v", err)
	}
}

func TestOpenForExtractionRejectsInvalidHeaderSize(t *testing.T) {
	t.Run("header exceeds cap", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "test.safetensors")
		f, err := os.Create(path)
		if err != nil {
			t.Fatal(err)
		}
		if err := binary.Write(f, binary.LittleEndian, uint64(maxSafetensorsHeaderSize+1)); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}

		_, err = OpenForExtraction(path)
		if err == nil || !strings.Contains(err.Error(), "exceeds maximum") {
			t.Fatalf("OpenForExtraction() error = %v, want header size cap error", err)
		}
	})

	t.Run("header exceeds file", func(t *testing.T) {
		path := filepath.Join(t.TempDir(), "test.safetensors")
		f, err := os.Create(path)
		if err != nil {
			t.Fatal(err)
		}
		if err := binary.Write(f, binary.LittleEndian, uint64(16)); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}

		_, err = OpenForExtraction(path)
		if err == nil || !strings.Contains(err.Error(), "exceeds file payload") {
			t.Fatalf("OpenForExtraction() error = %v, want header/file size error", err)
		}
	})
}

func TestOpenForExtractionRejectsInvalidTensorMetadata(t *testing.T) {
	tests := []struct {
		name   string
		header map[string]any
		data   []byte
		want   string
	}{
		{
			name: "missing offsets",
			header: map[string]any{"weight": map[string]any{
				"dtype": "F32",
				"shape": []int32{1},
			}},
			data: make([]byte, 4),
			want: "invalid data offsets",
		},
		{
			name: "negative offset",
			header: map[string]any{"weight": TensorInfo{
				Dtype: "F32", Shape: []int32{1}, DataOffsets: []int64{-1, 4},
			}},
			data: make([]byte, 4),
			want: "negative data offsets",
		},
		{
			name: "reversed offsets",
			header: map[string]any{"weight": TensorInfo{
				Dtype: "F32", Shape: []int32{1}, DataOffsets: []int64{4, 0},
			}},
			data: make([]byte, 4),
			want: "invalid data offsets",
		},
		{
			name: "offset beyond file",
			header: map[string]any{"weight": TensorInfo{
				Dtype: "F32", Shape: []int32{2}, DataOffsets: []int64{0, 8},
			}},
			data: make([]byte, 4),
			want: "exceed data size",
		},
		{
			name: "unsupported dtype",
			header: map[string]any{"weight": TensorInfo{
				Dtype: "BAD", Shape: []int32{4}, DataOffsets: []int64{0, 4},
			}},
			data: make([]byte, 4),
			want: "unsupported dtype",
		},
		{
			name: "negative shape",
			header: map[string]any{"weight": TensorInfo{
				Dtype: "F32", Shape: []int32{-1}, DataOffsets: []int64{0, 0},
			}},
			data: nil,
			want: "negative dimension",
		},
		{
			name: "shape byte mismatch",
			header: map[string]any{"weight": TensorInfo{
				Dtype: "F32", Shape: []int32{2}, DataOffsets: []int64{0, 4},
			}},
			data: make([]byte, 4),
			want: "does not match",
		},
		{
			name: "overlapping offsets",
			header: map[string]any{
				"a": TensorInfo{Dtype: "F32", Shape: []int32{1}, DataOffsets: []int64{0, 4}},
				"b": TensorInfo{Dtype: "F32", Shape: []int32{1}, DataOffsets: []int64{2, 6}},
			},
			data: make([]byte, 6),
			want: "overlap",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "test.safetensors")
			createRawSafetensors(t, path, tt.header, tt.data)
			_, err := OpenForExtraction(path)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("OpenForExtraction() error = %v, want substring %q", err, tt.want)
			}
		})
	}
}

func TestGetTensor(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "test.safetensors")

	data := make([]byte, 16)
	for i := range 4 {
		binary.LittleEndian.PutUint32(data[i*4:], uint32(i+1))
	}

	createTestSafetensors(t, path, map[string]struct {
		dtype string
		shape []int32
		data  []byte
	}{
		"weight": {dtype: "F32", shape: []int32{2, 2}, data: data},
	})

	ext, err := OpenForExtraction(path)
	if err != nil {
		t.Fatalf("OpenForExtraction failed: %v", err)
	}
	defer ext.Close()

	td, err := ext.GetTensor("weight")
	if err != nil {
		t.Fatalf("GetTensor failed: %v", err)
	}

	if td.Name != "weight" {
		t.Errorf("Name = %q, want %q", td.Name, "weight")
	}
	if td.Dtype != "F32" {
		t.Errorf("Dtype = %q, want %q", td.Dtype, "F32")
	}
	if td.Size != 16 {
		t.Errorf("Size = %d, want 16", td.Size)
	}
	if len(td.Shape) != 2 || td.Shape[0] != 2 || td.Shape[1] != 2 {
		t.Errorf("Shape = %v, want [2 2]", td.Shape)
	}
	td.Shape[0] = 999
	again, err := ext.GetTensor("weight")
	if err != nil || !slices.Equal(again.Shape, []int32{2, 2}) {
		t.Fatalf("caller changed the validated tensor shape: %+v, %v", again, err)
	}

	// Read the raw data
	rawData, err := io.ReadAll(td.Reader())
	if err != nil {
		t.Fatalf("Reader() read failed: %v", err)
	}
	if len(rawData) != 16 {
		t.Errorf("raw data length = %d, want 16", len(rawData))
	}
}

func TestGetTensor_NotFound(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "test.safetensors")

	createTestSafetensors(t, path, map[string]struct {
		dtype string
		shape []int32
		data  []byte
	}{
		"exists": {dtype: "F32", shape: []int32{1}, data: make([]byte, 4)},
	})

	ext, err := OpenForExtraction(path)
	if err != nil {
		t.Fatalf("OpenForExtraction failed: %v", err)
	}
	defer ext.Close()

	_, err = ext.GetTensor("missing")
	if err == nil {
		t.Error("expected error for missing tensor, got nil")
	}
}

func TestSafetensorsReaderRoundTrip(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "test.safetensors")

	data := make([]byte, 16)
	for i := range 4 {
		binary.LittleEndian.PutUint32(data[i*4:], uint32(0x3f800000+i))
	}

	createTestSafetensors(t, path, map[string]struct {
		dtype string
		shape []int32
		data  []byte
	}{
		"tensor_a": {dtype: "F32", shape: []int32{2, 2}, data: data},
	})

	ext, err := OpenForExtraction(path)
	if err != nil {
		t.Fatalf("OpenForExtraction failed: %v", err)
	}
	defer ext.Close()

	td, err := ext.GetTensor("tensor_a")
	if err != nil {
		t.Fatalf("GetTensor failed: %v", err)
	}

	// Wrap as safetensors and extract back
	stReader := td.SafetensorsReader()
	stData, err := io.ReadAll(stReader)
	if err != nil {
		t.Fatalf("SafetensorsReader read failed: %v", err)
	}

	// Verify size
	if int64(len(stData)) != td.SafetensorsSize() {
		t.Errorf("SafetensorsSize() = %d, actual = %d", td.SafetensorsSize(), len(stData))
	}

	// Extract raw data back
	raw, err := ExtractRawFromSafetensors(bytes.NewReader(stData))
	if err != nil {
		t.Fatalf("ExtractRawFromSafetensors failed: %v", err)
	}

	if !bytes.Equal(raw, data) {
		t.Errorf("round-trip data mismatch: got %v, want %v", raw, data)
	}
}

func TestNewTensorDataFromBytes(t *testing.T) {
	data := []byte{1, 2, 3, 4}
	td := NewTensorDataFromBytes("test", "U8", []int32{4}, data)

	if td.Name != "test" {
		t.Errorf("Name = %q, want %q", td.Name, "test")
	}
	if td.Size != 4 {
		t.Errorf("Size = %d, want 4", td.Size)
	}

	rawData, err := io.ReadAll(td.Reader())
	if err != nil {
		t.Fatalf("Reader() failed: %v", err)
	}
	if !bytes.Equal(rawData, data) {
		t.Errorf("data mismatch: got %v, want %v", rawData, data)
	}
}

func TestPackedTensorRejectsAmbiguousOrInconsistentOutputs(t *testing.T) {
	td := NewTensorDataFromBytes("w", "U8", []int32{2}, []byte{1, 2})
	for name, tensors := range map[string][]*TensorData{
		"duplicate":       {td, td.WithName("w")},
		"repeated prefix": {td.WithName("a"), td, td.WithName("z"), td},
		"reserved":        {td.WithName("__metadata__")},
		"empty name":      {td.WithName("")},
		"invalid text":    {td.WithName("\xff")},
		"short tensor":    {NewTensorDataFromBytes("w", "F32", []int32{2}, []byte{1, 2})},
		"oversized":       {NewTensorDataFromBytes("w", "U8", []int32{1}, []byte{1, 2})},
	} {
		t.Run(name, func(t *testing.T) {
			r := BuildPackedSafetensorsReaderWithMetadata(tensors, map[string]string{"format": "test"})
			if b, err := io.ReadAll(r); err == nil || len(b) != 0 {
				t.Fatalf("wrote %d bytes, err %v", len(b), err)
			}
		})
	}
}

func TestPackedScalarUsesEmptyShape(t *testing.T) {
	td := NewTensorDataFromBytes("scale", "F32", nil, make([]byte, 4))
	for _, r := range []io.Reader{td.SafetensorsReader(), BuildPackedSafetensorsReader([]*TensorData{td})} {
		b, err := io.ReadAll(r)
		if err != nil || int64(len(b)) != td.SafetensorsSize() || !bytes.Contains(b, []byte(`"shape":[]`)) {
			t.Fatalf("invalid scalar blob %q, %v", b, err)
		}
	}
}

func TestBuildPackedSafetensorsReader(t *testing.T) {
	data1 := []byte{1, 2, 3, 4}
	data2 := []byte{5, 6, 7, 8, 9, 10, 11, 12}

	td1 := NewTensorDataFromBytes("a", "U8", []int32{4}, data1)
	td2 := NewTensorDataFromBytes("b", "U8", []int32{8}, data2)

	packed := BuildPackedSafetensorsReader([]*TensorData{td1, td2})
	packedBytes, err := io.ReadAll(packed)
	if err != nil {
		t.Fatalf("BuildPackedSafetensorsReader read failed: %v", err)
	}

	// Verify it's a valid safetensors file by parsing the header
	var headerSize uint64
	if err := binary.Read(bytes.NewReader(packedBytes), binary.LittleEndian, &headerSize); err != nil {
		t.Fatalf("failed to read header size: %v", err)
	}

	headerJSON := packedBytes[8 : 8+headerSize]
	var header map[string]TensorInfo
	if err := json.Unmarshal(headerJSON, &header); err != nil {
		t.Fatalf("failed to parse header: %v", err)
	}

	if len(header) != 2 {
		t.Errorf("header has %d entries, want 2", len(header))
	}

	infoA, ok := header["a"]
	if !ok {
		t.Fatal("tensor 'a' not found in header")
	}
	if infoA.Dtype != "U8" {
		t.Errorf("tensor 'a' dtype = %q, want %q", infoA.Dtype, "U8")
	}

	infoB, ok := header["b"]
	if !ok {
		t.Fatal("tensor 'b' not found in header")
	}

	// Verify data region contains both tensors
	dataStart := 8 + int(headerSize)
	dataRegion := packedBytes[dataStart:]
	if infoA.DataOffsets[0] == 0 {
		// a comes first
		if !bytes.Equal(dataRegion[:4], data1) {
			t.Error("tensor 'a' data mismatch")
		}
		if !bytes.Equal(dataRegion[infoB.DataOffsets[0]:infoB.DataOffsets[1]], data2) {
			t.Error("tensor 'b' data mismatch")
		}
	} else {
		// b comes first
		if !bytes.Equal(dataRegion[:8], data2) {
			t.Error("tensor 'b' data mismatch")
		}
	}
}

func TestStackedAndRenamedTensorReadersAreIndependent(t *testing.T) {
	data := []byte{1, 2, 3, 4}
	td := NewTensorDataFromBytes("a", "U8", []int32{4}, data)
	alias := td.WithName("b")
	partial := td.Reader()
	if _, err := io.ReadFull(partial, make([]byte, 1)); err != nil {
		t.Fatal(err)
	}
	parts := []*TensorData{td, alias}
	stack, err := StackTensorData("stack", "U8", []int32{2, 4}, parts)
	if err != nil || stack.Size != 8 {
		t.Fatalf("stack = %v, %v", stack, err)
	}
	packed := BuildPackedSafetensorsReader(parts)
	parts[0] = nil
	want, err := io.ReadAll(NewTensorDataFromBytes("stack", "U8", []int32{2, 4}, bytes.Repeat(data, 2)).SafetensorsReader())
	if err != nil {
		t.Fatal(err)
	}
	got, err := io.ReadAll(stack.SafetensorsReader())
	if err != nil || !bytes.Equal(got, want) {
		t.Fatalf("stacked blob differs from contiguous tensor: %v", err)
	}
	for _, reader := range []io.Reader{packed, stack.SafetensorsReader(), stack.SafetensorsReader()} {
		got, err := ExtractRawFromSafetensors(reader)
		if err != nil || !bytes.Equal(got, bytes.Repeat(data, 2)) {
			t.Fatalf("packed payload = %v, %v", got, err)
		}
	}
	tail, err := io.ReadAll(partial)
	if err != nil || !bytes.Equal(tail, data[1:]) {
		t.Fatalf("partial reader = %v, %v", tail, err)
	}
	if _, err := StackTensorData("stack", "U8", []int32{7}, []*TensorData{td, alias}); err == nil {
		t.Fatal("expected error for inconsistent output shape")
	}
	if _, err := StackTensorData("stack", "U8", []int32{0, -1}, []*TensorData{NewTensorDataFromBytes("empty", "U8", []int32{0}, nil)}); err == nil {
		t.Fatal("expected error for negative dimension after zero")
	}
}

func TestStackedFileTensorReportsTruncation(t *testing.T) {
	path := filepath.Join(t.TempDir(), "weights.safetensors")
	createRawSafetensors(t, path, map[string]any{"a": TensorInfo{"U8", []int32{4}, []int64{0, 4}}}, []byte{1, 2, 3, 4})
	extractor, err := OpenForExtraction(path)
	if err != nil {
		t.Fatal(err)
	}
	defer extractor.Close()
	td, err := extractor.GetTensor("a")
	if err != nil {
		t.Fatal(err)
	}
	stack, err := StackTensorData("s", "U8", []int32{2, 4}, []*TensorData{td, td})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, extractor.dataOffset+2); err != nil {
		t.Fatal(err)
	}
	got, err := io.ReadAll(stack.Reader())
	if !errors.Is(err, io.ErrUnexpectedEOF) || !bytes.Equal(got, []byte{1, 2}) {
		t.Fatalf("short stack = %v, %v", got, err)
	}
}

func expertScales(t testing.TB, count int, base byte) (string, []*TensorData) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "scales.safetensors")
	data := make([]byte, count*4)
	header := make(map[string]any, count)
	for i := range count {
		header[fmt.Sprintf("expert.%03d.scale", i)] = TensorInfo{"F32", []int32{}, []int64{int64(4 * i), int64(4*i + 4)}}
		binary.LittleEndian.PutUint32(data[4*i:], uint32(base)+uint32(i))
	}
	createRawSafetensors(t, path, header, data)
	ext, err := OpenForExtraction(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ext.Close() })
	all, err := ext.ExtractAll()
	if err != nil {
		t.Fatal(err)
	}
	return path, all
}

func TestStackedExpertScales(t *testing.T) {
	path, a := expertScales(t, 8, 0)
	_, b := expertScales(t, 8, 10)
	memory := NewTensorDataFromBytes("scale", "F32", nil, []byte{99, 0, 0, 0})
	for _, tc := range []struct {
		name  string
		parts []*TensorData
	}{
		{"contiguous", []*TensorData{a[1], a[2].WithName("renamed"), a[3]}},
		{"mixed", []*TensorData{a[1], a[2], b[3], b[4], b[6], b[6], memory, a[0]}},
		{"reverse", []*TensorData{a[4], a[3], a[2]}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var want bytes.Buffer
			for _, td := range tc.parts {
				if _, err := io.Copy(&want, td.Reader()); err != nil {
					t.Fatal(err)
				}
			}
			stack, err := StackTensorData("scales", "F32", []int32{int32(len(tc.parts))}, tc.parts)
			if err != nil {
				t.Fatal(err)
			}
			clear(tc.parts)
			for range 2 {
				got, err := io.ReadAll(stack.Reader())
				if err != nil || !bytes.Equal(got, want.Bytes()) {
					t.Fatalf("got %v, %v, want %v", got, err, want.Bytes())
				}
			}
		})
	}
	stack, err := StackTensorData("scales", "F32", []int32{8}, a)
	if err != nil {
		t.Fatal(err)
	}
	if span, ok := stack.Reader().(*io.SectionReader); !ok || span.Size() != 32 {
		t.Fatal("adjacent scales did not form one bounded file section")
	}
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, info.Size()-2); err != nil {
		t.Fatal(err)
	}
	if got, err := io.ReadAll(stack.Reader()); !errors.Is(err, io.ErrUnexpectedEOF) || len(got) != 30 {
		t.Fatalf("truncated stack read %d bytes, %v", len(got), err)
	}
}

func TestPackedExpertScales(t *testing.T) {
	path, a := expertScales(t, 8, 0)
	_, b := expertScales(t, 8, 10)
	mem := NewTensorDataFromBytes("tiny", "U8", []int32{2}, []byte{11, 12})
	for _, parts := range [][]*TensorData{
		nil, a, {a[1], a[2], b[3], b[4], mem, a[7], a[5], a[5].WithName("copy")},
	} {
		metadata := map[string]string{"format": "pt"}
		header, err := packedHeader(parts, metadata)
		if err != nil {
			t.Fatal(err)
		}
		want := bytes.NewBuffer(header)
		for _, td := range parts {
			if _, err := io.Copy(want, td.Reader()); err != nil {
				t.Fatal(err)
			}
		}
		// The reader must own the source order even if the caller reuses its slice.
		input := slices.Clone(parts)
		reader := BuildPackedSafetensorsReaderWithMetadata(input, metadata)
		clear(input)
		got, err := io.ReadAll(reader)
		if err != nil || !bytes.Equal(got, want.Bytes()) {
			t.Fatalf("packed %d tensors: different blob or read error %v", len(parts), err)
		}
	}
	reader := BuildPackedSafetensorsReader(append(slices.Clone(a), mem))
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(path, info.Size()-2); err != nil {
		t.Fatal(err)
	}
	if raw, err := ExtractRawFromSafetensors(reader); !errors.Is(err, io.ErrUnexpectedEOF) || len(raw) != 30 {
		t.Fatalf("truncated payload read %d bytes, %v", len(raw), err)
	}
}

func BenchmarkPackExpertScales(b *testing.B) {
	_, parts := expertScales(b, 256, 0)
	for _, order := range []string{"contiguous", "reversed"} {
		if order == "reversed" {
			slices.Reverse(parts)
		}
		b.Run(order, func(b *testing.B) {
			header, err := packedHeader(parts, nil)
			if err != nil {
				b.Fatal(err)
			}
			buf := make([]byte, len(header)+4*len(parts))
			b.ReportAllocs()
			for b.Loop() {
				if _, err := io.ReadFull(BuildPackedSafetensorsReader(parts), buf); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// Match the reference encoding, including sorted JSON keys but offsets in
// payload order. Changing any byte would change the stored layer digest.
func TestPackedHeaderMatchesJSON(t *testing.T) {
	tensors := []*TensorData{
		NewTensorDataFromBytes("z.weight", "BF16", []int32{1, 2, 2}, make([]byte, 8)),
		NewTensorDataFromBytes("A.scalar", "f32", nil, make([]byte, 4)),
		NewTensorDataFromBytes("ñ.\u2028\u2029\x01<>&\"\\", "U8", []int32{0}, nil),
		NewTensorDataFromBytes("offsets", "U8", []int32{2, 3, 4, 5}, make([]byte, 120)),
		NewTensorDataFromBytes("key<>&", "I32", []int32{1}, make([]byte, 4)),
		NewTensorDataFromBytes("slash\\quote\"tab\t", "F16", []int32{1}, make([]byte, 2)),
	}
	// Exercise wide offsets without allocating tensor data.
	wide := NewTensorDataFromBytes("weight", "F64", []int32{65536, 65536}, nil)
	wide.Size = 1 << 35
	tensors = append(tensors, wide, tensors[1].WithName("last"))
	for n := range len(tensors) + 1 {
		for _, meta := range []map[string]string{nil, {"format": "pt", "escapes": "\t<>&\"\\\xff"}} {
			fields := map[string]any{}
			if len(meta) > 0 {
				fields["__metadata__"] = meta
			}
			var off int64
			for _, td := range tensors[:n] {
				shape := td.Shape
				if shape == nil {
					shape = []int32{}
				}
				fields[td.Name] = TensorInfo{td.Dtype, shape, []int64{off, off + td.Size}}
				off += td.Size
			}
			raw, err := json.Marshal(fields)
			if err != nil {
				t.Fatal(err)
			}
			raw = append(raw, bytes.Repeat([]byte(" "), (8-len(raw)%8)%8)...)
			want := append(binary.LittleEndian.AppendUint64(nil, uint64(len(raw))), raw...)
			got, err := packedHeader(tensors[:n], meta)
			if err != nil || !bytes.Equal(got, want) {
				t.Fatalf("packed %d tensors, meta=%v: err=%v\n got %q\nwant %q", n, meta, err, got, want)
			}
		}
	}
}

func BenchmarkPackedHeader(b *testing.B) {
	for _, count := range []int{1, 2, 256} {
		b.Run(fmt.Sprint(count), func(b *testing.B) {
			var tensors []*TensorData
			for i := range count {
				name := fmt.Sprintf("model.layers.0.mlp.experts.%d.scale", i)
				tensors = append(tensors, NewTensorDataFromBytes(name, "F32", []int32{1, 1}, make([]byte, 4)))
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := packedHeader(tensors, nil); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkStackExpertScales(b *testing.B) {
	const count = 256
	_, parts := expertScales(b, count, 0)
	for _, order := range []string{"contiguous", "reversed"} {
		if order == "reversed" {
			slices.Reverse(parts)
		}
		b.Run(order, func(b *testing.B) {
			buf := make([]byte, count*4)
			b.ReportAllocs()
			for b.Loop() {
				stack, err := StackTensorData("scales", "F32", []int32{count}, parts)
				if err != nil {
					b.Fatal(err)
				}
				if _, err := io.ReadFull(stack.Reader(), buf); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExtractAll(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "test.safetensors")

	createTestSafetensors(t, path, map[string]struct {
		dtype string
		shape []int32
		data  []byte
	}{
		"alpha": {dtype: "F32", shape: []int32{2}, data: make([]byte, 8)},
		"beta":  {dtype: "F16", shape: []int32{4}, data: make([]byte, 8)},
	})

	ext, err := OpenForExtraction(path)
	if err != nil {
		t.Fatalf("OpenForExtraction failed: %v", err)
	}
	defer ext.Close()

	tensors, err := ext.ExtractAll()
	if err != nil {
		t.Fatalf("ExtractAll failed: %v", err)
	}

	if len(tensors) != 2 {
		t.Errorf("ExtractAll returned %d tensors, want 2", len(tensors))
	}

	// Verify sorted order
	if tensors[0].Name != "alpha" || tensors[1].Name != "beta" {
		t.Errorf("tensors not in sorted order: %s, %s", tensors[0].Name, tensors[1].Name)
	}
}

func TestExtractRawFromSafetensors_InvalidInput(t *testing.T) {
	// Empty reader
	_, err := ExtractRawFromSafetensors(bytes.NewReader(nil))
	if err == nil {
		t.Error("expected error for empty reader")
	}

	// Truncated header size
	_, err = ExtractRawFromSafetensors(bytes.NewReader([]byte{1, 2, 3}))
	if err == nil {
		t.Error("expected error for truncated header size")
	}

	// Zero header size
	headerSizeBytes := make([]byte, 8)
	binary.LittleEndian.PutUint64(headerSizeBytes, 0)
	_, err = ExtractRawFromSafetensors(bytes.NewReader(headerSizeBytes))
	if err == nil {
		t.Error("expected error for zero header size")
	}

	// Oversized header
	binary.LittleEndian.PutUint64(headerSizeBytes, uint64(maxSafetensorsHeaderSize)+1)
	_, err = ExtractRawFromSafetensors(bytes.NewReader(headerSizeBytes))
	if err == nil {
		t.Error("expected error for oversized header size")
	}
}

func FuzzOpenForExtraction(f *testing.F) {
	valid, err := io.ReadAll(BuildPackedSafetensorsReaderWithMetadata([]*TensorData{
		NewTensorDataFromBytes("weight", "F32", []int32{2}, make([]byte, 8)),
	}, map[string]string{"format": "pt"}))
	if err != nil {
		f.Fatal(err)
	}
	oversized := make([]byte, 8)
	binary.LittleEndian.PutUint64(oversized, uint64(maxSafetensorsHeaderSize)+1)

	f.Add(valid)
	f.Add([]byte{})
	f.Add([]byte{1, 2, 3, 4})
	f.Add(make([]byte, 8))
	f.Add(oversized)

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > 1<<20 {
			t.Skip("bounded fuzz input")
		}

		path := filepath.Join(t.TempDir(), "model.safetensors")
		if err := os.WriteFile(path, data, 0o600); err != nil {
			t.Fatal(err)
		}
		ext, err := OpenForExtraction(path)
		if err != nil {
			return
		}
		defer ext.Close()

		for _, name := range ext.ListTensors() {
			tensor, err := ext.GetTensor(name)
			if err != nil {
				t.Fatalf("GetTensor(%q) after successful open: %v", name, err)
			}
			raw, err := io.ReadAll(tensor.Reader())
			if err != nil {
				t.Fatalf("read tensor %q: %v", name, err)
			}
			if int64(len(raw)) != tensor.Size {
				t.Fatalf("tensor %q size = %d, want %d", name, len(raw), tensor.Size)
			}

			roundTrip, err := ExtractRawFromSafetensors(tensor.SafetensorsReader())
			if err != nil {
				t.Fatalf("round-trip tensor %q: %v", name, err)
			}
			if !bytes.Equal(roundTrip, raw) {
				t.Fatalf("round-trip tensor %q data mismatch", name)
			}
		}
	})
}

func TestOpenForExtraction_MetadataIgnored(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "test.safetensors")

	// Manually create a safetensors file with __metadata__
	header := map[string]any{
		"__metadata__": map[string]string{"format": "pt", "shape": "original shape", "data_offsets": "producer information"},
		"weight": TensorInfo{
			Dtype:       "F32",
			Shape:       []int32{2},
			DataOffsets: []int64{0, 8},
		},
	}
	headerJSON, _ := json.Marshal(header)
	padding := (8 - len(headerJSON)%8) % 8
	headerJSON = append(headerJSON, bytes.Repeat([]byte(" "), padding)...)

	f, _ := os.Create(path)
	binary.Write(f, binary.LittleEndian, uint64(len(headerJSON)))
	f.Write(headerJSON)
	f.Write(make([]byte, 8))
	f.Close()

	ext, err := OpenForExtraction(path)
	if err != nil {
		t.Fatalf("OpenForExtraction failed: %v", err)
	}
	defer ext.Close()

	// __metadata__ should be stripped
	if ext.TensorCount() != 1 {
		t.Errorf("TensorCount() = %d, want 1 (metadata should be stripped)", ext.TensorCount())
	}
}

func TestMetadataCannotHideAnInvalidTensorShape(t *testing.T) {
	for _, header := range []string{
		`{"__metadata__":{"shape":"description"},"w":{"dtype":"U8","shape":"wrong","data_offsets":[0,1]}}`,
		`{"w":{"dtype":"U8","shape":"wrong","data_offsets":[0,1]},"__metadata__":{"shape":"description"}}`,
	} {
		var file bytes.Buffer
		if err := binary.Write(&file, binary.LittleEndian, uint64(len(header))); err != nil {
			t.Fatal(err)
		}
		file.WriteString(header)
		file.WriteByte(0)
		path := filepath.Join(t.TempDir(), "test.safetensors")
		if err := os.WriteFile(path, file.Bytes(), 0o644); err != nil {
			t.Fatal(err)
		}
		if extractor, err := OpenForExtraction(path); err == nil {
			extractor.Close()
			t.Fatal("accepted invalid tensor shape")
		}
	}
}
