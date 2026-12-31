package gguf

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
)

func TestBlobCacheBudgetAndRecency(t *testing.T) {
	var cache BlobCache
	key := func(i int) string { return fmt.Sprintf("model-%d", i) }
	for i := range 13 {
		cache.remember(&blobHeader{key: key(i), cost: blobHeaderBudget / 16})
	}
	old := cache.touch(key(0), 1)
	if old == nil {
		t.Fatal("oldest small model was evicted under budget")
	}
	cache.remember(&blobHeader{key: "large", cost: blobHeaderBudget / 2})
	// The large model leaves room for eight promoted or recent models.
	if cache.recent[0].key != "large" || cache.recent[1] != old || cache.recent[8].key != key(6) || cache.recent[9] != nil {
		t.Fatal("unexpected eviction order")
	}
	var retained int64
	for _, e := range cache.recent {
		if e != nil {
			retained += e.cost
		}
	}
	if retained != blobHeaderBudget {
		t.Fatalf("charged %d bytes", retained)
	}
	for i := range 50 {
		cache.remember(&blobHeader{key: key(i + 100), cost: 1})
	}
	if cache.touch("large", 1) != nil || cache.touch(key(149), 1) == nil {
		t.Fatal("entry limit not enforced")
	}
}

func TestBlobCacheProtectedBudgetAndAging(t *testing.T) {
	for _, cost := range []int64{1024, blobHeaderBudget / 8, blobHeaderBudget / 2} {
		var cache BlobCache
		put := func(key string, size int64) {
			if cache.touch(key, 1) == nil {
				cache.remember(&blobHeader{key: key, cost: size})
			}
			var held, hot int64
			var count int
			seen := map[string]bool{}
			for _, entry := range cache.recent {
				if entry == nil {
					continue
				}
				if seen[entry.key] {
					t.Fatalf("duplicate %q", entry.key)
				}
				seen[entry.key] = true
				held += entry.cost
				if entry.priority > 0 {
					hot += entry.cost
					count++
				}
			}
			if held > blobHeaderBudget || hot > blobHeaderBudget/2 || count > len(cache.recent)/2 {
				t.Fatalf("held=%d, protected=%d in %d entries", held, hot, count)
			}
		}
		for i := range 40 {
			name := fmt.Sprintf("old%d", i)
			put(name, cost)
			put(name, cost)
		}
		put("active", cost)
		put("active", cost)
		for i := range 40 {
			put(fmt.Sprintf("scan%d", i), blobHeaderBudget/4)
		}
		hit := cache.touch("active", 1)
		if hit == nil {
			t.Fatal("scan evicted active header")
		}
		for i := range 100 {
			put(fmt.Sprintf("next%d", i), blobHeaderBudget/4)
		}
		if cache.touch("active", 1) != nil {
			t.Fatal("stale priority prevented turnover")
		}
	}
}

func TestBlobCacheLargerDescriptorBudgetOnly(t *testing.T) {
	m := &Model{files: []string{"part"}, kv: &Metadata{values: map[string]Value{}}, tensors: Tensors{items: make([]TensorInfo, 4096)}}
	if cost := blobHeaderCost(m, 16); cost <= 512<<10 || cost > blobHeaderBudget/2 {
		t.Fatalf("4096 descriptors cost %d", cost)
	}
	m.tensors.items = make([]TensorInfo, 1, blobHeaderBudget/2/128)
	if blobHeaderCost(m, 16) != 0 {
		t.Fatal("over-budget descriptor capacity retained")
	}
	m.tensors.items = nil
	m.kv.values["tokenizer.chat_template"] = Value{strings.Repeat("a", 512<<10)}
	if blobHeaderCost(m, 16) != 0 {
		t.Fatal("over-budget template retained")
	}
}

func TestBlobCacheRetainsOneEntryPerArrayRange(t *testing.T) {
	var cache BlobCache
	small := &blobHeader{key: "model", limits: arrayLimits{omitted: 8}, cost: 100}
	large := &blobHeader{key: "model", limits: arrayLimits{retained: 8, omitted: 128}, cost: 120}
	cache.remember(small)
	cache.remember(large)
	duplicate := *small
	cache.remember(&duplicate)
	cache.discard(small) // a reader that started before replacement reports a stale file
	if cache.touch("model", 128) != nil || cache.touch("model", 8) != large ||
		cache.touch("model", 7) != &duplicate || cache.touch("model", 1) != &duplicate {
		t.Fatal("cache duplicated or crossed array retention boundaries")
	}
	cache.discard(&duplicate)
	if cache.touch("model", 1) != nil || cache.touch("model", 8) != large {
		t.Fatal("stale removal kept a duplicate or removed a different view")
	}
}

func TestExpertTensorSnapshotIsolation(t *testing.T) {
	src := make([]TensorInfo, 513)
	for i := range src {
		src[i].Shape = []uint64{uint64(i + 1), 64, 128}
	}
	dst := cloneTensorInfos(src)
	for i := range dst {
		if dst[i].Shape[0] != uint64(i+1) || cap(dst[i].Shape) != 3 {
			t.Fatalf("neighbor touched at %d", i)
		}
		dst[i].Shape[1] = 0
		dst[i].Shape = append(dst[i].Shape, 99)
		if src[i].Shape[1] != 64 {
			t.Fatalf("source mutated at %d", i)
		}
	}
}

func TestSparseExpertPrefixIsolation(t *testing.T) {
	tensors := Tensors{items: []TensorInfo{
		{Name: "blk.0.a", Shape: []uint64{1, 2}},
		{Name: "output.weight", Shape: []uint64{2}},
		{Name: "blk.1.b", Shape: []uint64{3}},
	}}
	if tensors.Items("no.match") != nil {
		t.Fatal("expected a nil slice for a missing prefix")
	}
	if !tensors.HasPrefix("") || tensors.HasPrefix("blk.1.b.long") || len(tensors.Items("")) != 3 {
		t.Fatal("empty or overlong prefix changed matching behavior")
	}
	items := tensors.Items("blk.")
	if len(items) != 2 || items[0].Name != "blk.0.a" || items[1].Name != "blk.1.b" {
		t.Fatalf("unexpected matching tensors: %v", items)
	}
	items[0].Shape[0] = 42
	items[0].Shape = append(items[0].Shape, 43)
	if tensors.items[0].Shape[0] != 1 || items[1].Shape[0] != 3 {
		t.Fatal("shape mutation escaped a prefix snapshot")
	}
}

func BenchmarkExpertTensorSnapshot(b *testing.B) {
	tensors := Tensors{items: make([]TensorInfo, 1024)}
	for i := range tensors.items {
		tensors.items[i] = TensorInfo{Name: fmt.Sprintf("blk.%d.ffn_gate_exps.weight", i), Shape: []uint64{256, 256, 128}, Type: TensorTypeQ4_K}
	}
	b.ReportAllocs()
	for b.Loop() {
		items := tensors.Items()
		if items[1023].Shape[2] != 128 {
			b.Fatal("bad expert shape")
		}
	}
}

func TestGGUFExpertDescriptorBoundaries(t *testing.T) {
	for _, order := range []binary.ByteOrder{binary.LittleEndian, binary.BigEndian} {
		var b bytes.Buffer
		const name = "blk.0.ffn_down_exps.weight"
		writeEncodedString(t, &b, order, 3, name)
		writeEncodedValue(t, &b, order, uint32(3))
		writeEncodedValue(t, &b, order, []uint64{256, 512, 128})
		writeEncodedValue(t, &b, order, uint32(TensorTypeQ6_K))
		writeEncodedValue(t, &b, order, uint64(1<<34))
		data := b.Bytes()
		for width := 16; width <= len(data)+1; width++ {
			f := testFile(data)
			f.Version, f.byteOrder = 3, order
			f.tensors = &lazy[TensorInfo]{count: 1}
			f.reader = newBufferedReader(bytes.NewReader(data), width)
			_, _ = f.reader.Peek(1)
			got, err := f.readTensor()
			if err != nil || got.Name != name || !slices.Equal(got.Shape, []uint64{256, 512, 128}) || got.Offset != 1<<34 || got.Type != TensorTypeQ6_K || f.reader.offset != int64(len(data)) {
				t.Fatalf("%v width %d: %+v offset %d err %v", order, width, got, f.reader.offset, err)
			}
		}
	}
}

func TestGGUFExpertTableLayout(t *testing.T) {
	for _, tc := range []struct {
		name      string
		alignment uint32
		offset    uint64
		second    string
		want      string
	}{
		{"quantized rows", 64, 320, "up", ""},
		{"overlap", 64, 0, "up", "offset"},
		{"gap", 64, 384, "up", "offset"},
		{"missing padding", 64, 288, "up", "offset"},
		{"invalid alignment", 24, 288, "up", "alignment"},
		{"duplicate", 64, 320, "gate", "duplicate tensor"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var b bytes.Buffer
			b.WriteString("GGUF")
			writeInternalRaw(t, &b, uint32(3))
			writeInternalRaw(t, &b, uint64(2))
			writeInternalRaw(t, &b, uint64(1))
			writeInternalString(t, &b, "general.alignment")
			writeInternalRaw(t, &b, typeUint32)
			writeInternalRaw(t, &b, tc.alignment)
			for i, part := range []string{"gate", tc.second} {
				writeInternalString(t, &b, "blk.0.ffn_"+part+"_exps.weight")
				writeInternalRaw(t, &b, uint32(3))
				writeInternalRaw(t, &b, []uint64{256, 1, 2})
				writeInternalRaw(t, &b, uint32(TensorTypeQ4_K))
				writeInternalRaw(t, &b, uint64(i)*tc.offset)
			}
			// Include enough payload even for an invalid gap. Checking that
			// each range fits in the file would accept all these cases.
			b.Write(make([]byte, 1024))
			path := writeTempFile(t, b.Bytes())
			m, err := ReadFileMetadata(path, 0)
			if tc.want == "" {
				if err != nil || m.NumTensors() != 2 || m.tensorBytes != 576 {
					t.Fatalf("valid table: %v", err)
				}
			} else if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("metadata: want %q, got %v", tc.want, err)
			}
			f, err := Open(path)
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			if _, err := f.CheckedTensorDataOffset(); (tc.want == "" && err != nil) ||
				(tc.want != "" && (!errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), tc.want))) {
				t.Fatalf("direct reader: want %q, got %v", tc.want, err)
			}
			_, _, err = f.TensorReader("blk.0.ffn_gate_exps.weight")
			if tc.want == "" && err != nil || tc.want != "" && (!errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), tc.want)) {
				t.Fatalf("lazy reader: want %q, got %v", tc.want, err)
			}
		})
	}
}

func TestLargeStringTableAcrossBufferRefills(t *testing.T) {
	for _, version := range []uint32{1, 3} {
		for _, order := range []binary.ByteOrder{binary.LittleEndian, binary.BigEndian} {
			var b bytes.Buffer
			want := make([]string, 8193)
			for i := range want {
				switch {
				case i%2048 == 0:
					want[i] = strings.Repeat("z", 32775)
				case i%53 != 0:
					want[i] = fmt.Sprintf("token_%d_á\x00b", i)
				}
				writeEncodedString(t, &b, order, version, want[i])
			}
			f := testFile(b.Bytes())
			f.Version, f.byteOrder, f.maxArraySize = version, order, -1
			got, err := readArrayString(f, uint64(len(want)))
			if err != nil {
				t.Fatal(err)
			}
			clear(b.Bytes())
			clear(f.tensorFields[:])
			if !slices.Equal(got.([]string), want) || f.reader.offset != int64(b.Len()) {
				t.Fatalf("version %d, %v: vocabulary or reader position changed", version, order)
			}
		}
	}
}

func TestRejectDuplicateGGUFMetadata(t *testing.T) {
	var data bytes.Buffer
	data.WriteString("GGUF")
	writeInternalRaw(t, &data, uint32(3))
	writeInternalRaw(t, &data, uint64(0))
	writeInternalRaw(t, &data, uint64(2))
	for _, n := range []uint32{256, 128} {
		writeInternalString(t, &data, "qwen4exp.expert_count")
		writeInternalRaw(t, &data, typeUint32)
		writeInternalRaw(t, &data, n)
	}
	_, err := ReadFileMetadata(writeTempFile(t, data.Bytes()), 0)
	if !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), "qwen4exp.expert_count") {
		t.Fatalf("duplicate metadata accepted: %v", err)
	}
}

func TestGGUFFutureVersion(t *testing.T) {
	var b bytes.Buffer
	b.WriteString("GGUF")
	writeInternalRaw(t, &b, uint32(4))
	writeInternalRaw(t, &b, uint64(0))
	writeInternalRaw(t, &b, uint64(0))
	if _, err := ReadFileMetadata(writeTempFile(t, b.Bytes()), 1); !errors.Is(err, ErrUnsupported) {
		t.Fatalf("future layout accepted: %v", err)
	}
}

func TestLazySectionResumesAfterPartialIteration(t *testing.T) {
	var reads, finished int
	section := lazy[int]{
		count: 3,
		read: func() (int, error) {
			reads++
			return reads, nil
		},
		successFunc: func() error {
			finished++
			return nil
		},
	}
	for _, v := range section.All() {
		if v != 1 {
			t.Fatal(v)
		}
		break
	}
	if reads != 1 || finished != 0 {
		t.Fatalf("partial section read %d, finished %d times", reads, finished)
	}
	if v, ok := section.next(); !ok || v != 2 {
		t.Fatalf("next = (%d, %v)", v, ok)
	}
	for range 2 {
		var values []int
		for _, v := range section.All() {
			values = append(values, v)
		}
		if !slices.Equal(values, []int{1, 2, 3}) || reads != 3 || finished != 1 {
			t.Fatalf("values %v, read %d, finished %d times", values, reads, finished)
		}
	}
}

func TestInvalidMetadataStopsBeforeTensorTable(t *testing.T) {
	var data bytes.Buffer
	data.WriteString("GGUF")
	writeInternalRaw(t, &data, uint32(3))
	writeInternalRaw(t, &data, uint64(1))
	writeInternalRaw(t, &data, uint64(1))
	writeInternalString(t, &data, "bad.type")
	writeInternalRaw(t, &data, ^uint32(0))
	boundary := int64(data.Len())
	// These bytes happen to form a valid descriptor if read at the wrong offset.
	writeInternalString(t, &data, "wrong.weight")
	writeInternalRaw(t, &data, uint32(1))
	writeInternalRaw(t, &data, uint64(32))
	writeInternalRaw(t, &data, uint32(TensorTypeF32))
	writeInternalRaw(t, &data, uint64(0))

	f, err := Open(writeTempFile(t, data.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if ti := f.TensorInfo("wrong.weight"); ti.Valid() {
		t.Fatalf("unexpected tensor %v", ti)
	}
	for _, ti := range f.TensorInfos() {
		t.Fatalf("unexpected tensor %v", ti)
	}
	if offset := f.TensorDataOffset(); offset != 0 || f.reader.offset != boundary || !errors.Is(f.Err(), ErrUnsupported) {
		t.Fatalf("data offset %d, read through %d, error %v", offset, f.reader.offset, f.Err())
	}
}

func TestStringArrayBufferBoundaries(t *testing.T) {
	values := []string{"short", "", "á", "x", strings.Repeat("z", 99), "end"}
	for _, order := range []binary.ByteOrder{binary.LittleEndian, binary.BigEndian} {
		for _, version := range []uint32{1, 3} {
			var data bytes.Buffer
			for _, s := range values {
				if version == 1 {
					s += "\x00"
				}
				_ = binary.Write(&data, order, uint64(len(s)))
				data.WriteString(s)
			}
			for _, limit := range []int{-1, 0} {
				t.Run(fmt.Sprintf("%s/v%d/limit%d", order, version, limit), func(t *testing.T) {
					newFile := func(b []byte) *File {
						f := testFile(b)
						f.reader = newBufferedReader(bytes.NewReader(b), 43)
						f.Version, f.byteOrder, f.maxArraySize = version, order, limit
						return f
					}
					f := newFile(append(slices.Clone(data.Bytes()), 0xff))
					v, err := readArrayString(f, uint64(len(values)))
					if err != nil || f.reader.offset != int64(data.Len()) {
						t.Fatalf("offset %d, err %v", f.reader.offset, err)
					}
					if limit < 0 {
						if !slices.Equal(v.([]string), values) {
							t.Fatalf("values = %q", v)
						}
					} else if v != (skippedArray{size: len(values)}) {
						t.Fatalf("skipped = %v", v)
					}
					// Check every truncation against the underlying single-string reader.
					// In particular EOF during a size prefix differs from EOF in a body.
					for cut := 0; cut < data.Len(); cut++ {
						b := data.Bytes()[:cut]
						f, scalar := newFile(b), newFile(b)
						_, err := readArrayString(f, uint64(len(values)))
						var want error
						for range values {
							if limit < 0 {
								_, want = readString(scalar)
							} else {
								want = skipString(scalar)
							}
							if want != nil {
								break
							}
						}
						if want == nil || !errors.Is(err, want) || f.reader.offset != scalar.reader.offset {
							t.Fatalf("cut %d: got %v at %d, want %v at %d", cut, err, f.reader.offset, want, scalar.reader.offset)
						}
					}
				})
			}
		}
	}
}

func TestBufferedMetadataAcrossBoundaries(t *testing.T) {
	for _, order := range []binary.ByteOrder{binary.BigEndian, binary.LittleEndian} {
		var data bytes.Buffer
		const width = 40003 // continues past the reader buffer
		_ = binary.Write(&data, order, uint64(width))
		data.Write(bytes.Repeat([]byte{'x'}, width-1))
		data.WriteByte(0)
		const count = 4099 // includes a partial numeric batch
		for i := range count {
			_ = binary.Write(&data, order, int16(i-100))
		}
		f := testFile(data.Bytes())
		f.Version, f.byteOrder, f.maxArraySize = 1, order, -1
		if err := skipString(f); err != nil {
			t.Fatal(err)
		}
		values, err := readArrayData[int16](f, count)
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range values.([]int16) {
			if v != int16(i-100) {
				t.Fatalf("element %d = %d", i, v)
			}
		}
		if f.reader.offset != int64(data.Len()) {
			t.Fatalf("offset = %d, want %d", f.reader.offset, data.Len())
		}
		truncated := testFile(data.Bytes()[:8+width-2])
		truncated.Version, truncated.byteOrder = 1, order
		if err := skipString(truncated); !errors.Is(err, io.EOF) || truncated.reader.offset != 8+width-2 {
			t.Fatalf("short discard: offset %d, err %v", truncated.reader.offset, err)
		}
	}
}

func TestGGUFStringShortPayload(t *testing.T) {
	for _, size := range []int{0, 1, 32768, 32769, 65536} {
		var b bytes.Buffer
		writeInternalRaw(t, &b, uint64(MaxStringLength))
		b.Write(make([]byte, size))
		f := testFile(b.Bytes())
		want := io.ErrUnexpectedEOF
		if size == 0 {
			want = io.EOF
		}
		if _, err := readString(f); !errors.Is(err, want) || f.reader.offset != int64(b.Len()) {
			t.Fatalf("%d available: offset=%d err=%v", size, f.reader.offset, err)
		}
	}
}

func TestGGUFScalarAndAlignmentParity(t *testing.T) {
	const version = 3
	template := strings.Repeat("áĦ", 20000)
	for _, order := range []binary.ByteOrder{binary.LittleEndian, binary.BigEndian} {
		var b bytes.Buffer
		if order == binary.LittleEndian {
			b.WriteString("GGUF")
		} else {
			b.WriteString("FUGG")
		}
		write := func(v any) { writeEncodedValue(t, &b, order, v) }
		str := func(s string) { writeEncodedString(t, &b, order, version, s) }
		values := []struct {
			key string
			tag uint32
			val any
		}{
			{"general.alignment", typeUint32, uint32(256)},
			{"u8", typeUint8, uint8(251)}, {"i8", typeInt8, int8(-117)},
			{"u16", typeUint16, uint16(61000)}, {"i16", typeInt16, int16(-11500)},
			{"i32", typeInt32, int32(-1234567)}, {"i64", typeInt64, int64(-1 << 43)},
			{"u64", typeUint64, uint64(1<<63 + 7)}, {"bool", typeBool, true},
			{"f32", typeFloat32, float32(-1.125)}, {"f64", typeFloat64, math.Pi},
			{"tokenizer.chat_template", typeString, template},
		}
		write(uint32(version))
		write(uint64(1))
		write(uint64(len(values)))
		for _, kv := range values {
			str(kv.key)
			write(kv.tag)
			if kv.tag == typeString {
				str(kv.val.(string))
			} else {
				write(kv.val)
			}
		}
		str("weight")
		write(uint32(1))
		write(uint64(1))
		write(uint32(TensorTypeF32))
		write(uint64(0))
		for b.Len()%256 != 0 {
			b.WriteByte(0)
		}
		offset := int64(b.Len())
		write(float32(1))
		path := writeTempFile(t, b.Bytes())
		m, err := ReadFileMetadata(path, 1)
		if err != nil {
			t.Fatal(err)
		}
		f, err := Open(path)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { f.Close() })
		if got, err := f.CheckedTensorDataOffset(); err != nil || got != offset {
			t.Fatalf("%v alignment: offset=%d err=%v", order, got, err)
		}
		for _, kv := range values {
			if m.ExactKeyValue(kv.key).Any() != kv.val || f.exactKeyValue(kv.key).Any() != kv.val {
				t.Errorf("%v key %q changed", order, kv.key)
			}
		}
	}
}

func TestReadStringRejectsOversizedLength(t *testing.T) {
	var b bytes.Buffer
	writeInternalRaw(t, &b, uint64(MaxStringLength+1))

	_, err := readString(testFile(b.Bytes()))
	if err == nil {
		t.Fatal("readString unexpectedly succeeded")
	}
	if !strings.Contains(err.Error(), "string") {
		t.Fatalf("readString error = %q, want string length error", err)
	}
}

func TestGGUFSkipPayloadReadAheadAndTruncation(t *testing.T) {
	const count = 65537
	for _, order := range []binary.ByteOrder{binary.LittleEndian, binary.BigEndian} {
		data := make([]byte, 3+count*4+4)
		order.PutUint32(data[3+count*4:], 0x12345678)
		for _, n := range []int{len(data), len(data) - 5} {
			file, err := os.Open(writeTempFile(t, data[:n]))
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { file.Close() })
			f := &File{file: file, reader: newBufferedReader(file, 32<<10), byteOrder: order, maxArraySize: 1}
			if err := f.reader.discard(3); err != nil {
				t.Fatal(err)
			}
			v, err := readArrayData[float32](f, count)
			if n < len(data) {
				if !errors.Is(err, io.EOF) || f.reader.offset != int64(n) {
					t.Fatalf("short range: %d, %v", f.reader.offset, err)
				}
				continue
			}
			if err != nil || v.(skippedArray).size != count || f.reader.offset != 3+count*4 {
				t.Fatalf("skipped range: %d, %v", f.reader.offset, err)
			}
			if word, err := f.reader.uint32(order); err != nil || word != 0x12345678 {
				t.Fatalf("following field: %#x, %v", word, err)
			}
		}
	}
}

func TestNumericArrayShortReadConsumesAvailableBytes(t *testing.T) {
	const count = 4100
	for _, readerSize := range []int{32, 32 << 10} {
		for _, length := range []int{0, 1, 4096*4 - 1, 4096 * 4, count*4 - 1} {
			data := make([]byte, length)
			f := testFile(data)
			f.maxArraySize = -1
			f.reader = newBufferedReader(bytes.NewReader(data), readerSize)
			_, err := readArrayData[float32](f, count)
			want := io.ErrUnexpectedEOF
			if length == 0 || length == 4096*4 {
				want = io.EOF
			}
			if !errors.Is(err, want) || f.reader.offset != int64(length) {
				t.Fatalf("buffer %d, length %d: err=%v, offset=%d", readerSize, length, err, f.reader.offset)
			}
		}
	}
}

func TestNumericFileMetadataPreservesFloatBits(t *testing.T) {
	const count = 16385
	patterns := [...]uint32{0, 0x80000000, 1, 0x3f000000, 0x7fc00123, 0xff800000}
	for _, order := range []binary.ByteOrder{binary.LittleEndian, binary.BigEndian} {
		// Start unaligned and cross chunk and buffer boundaries.
		data := make([]byte, 3+4*count)
		for i := range count {
			order.PutUint32(data[3+4*i:], patterns[i%len(patterns)])
		}
		file, err := os.Open(writeTempFile(t, data))
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { file.Close() })
		f := &File{file: file, reader: newBufferedReader(file, 32<<10), byteOrder: order, maxArraySize: -1}
		if err := f.reader.discard(3); err != nil {
			t.Fatal(err)
		}
		values, err := readArrayData[float32](f, count)
		if err != nil {
			t.Fatal(err)
		}
		for i, value := range values.([]float32) {
			if math.Float32bits(value) != patterns[i%len(patterns)] {
				t.Fatalf("element %d lost its wire representation", i)
			}
		}
	}
}

func TestReadFileMetadataRejectsMalformedValues(t *testing.T) {
	tests := []struct {
		name string
		data func(*testing.T) []byte
		want string
	}{
		{
			name: "version 1 zero-length string",
			data: func(t *testing.T) []byte {
				var b bytes.Buffer
				writeInternalRaw(t, &b, []byte("GGUF"))
				writeInternalRaw(t, &b, uint32(1))
				writeInternalRaw(t, &b, uint32(0))
				writeInternalRaw(t, &b, uint32(1))
				writeInternalRaw(t, &b, uint64(0))
				return b.Bytes()
			},
			want: "version 1 string has zero length",
		},
		{
			name: "zero alignment",
			data: func(t *testing.T) []byte {
				var b bytes.Buffer
				writeInternalRaw(t, &b, []byte("GGUF"))
				writeInternalRaw(t, &b, uint32(3))
				writeInternalRaw(t, &b, uint64(0))
				writeInternalRaw(t, &b, uint64(1))
				writeInternalString(t, &b, "general.alignment")
				writeInternalRaw(t, &b, typeUint32)
				writeInternalRaw(t, &b, uint32(0))
				return b.Bytes()
			},
			want: "alignment 0",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := ReadFileMetadata(writeTempFile(t, tt.data(t)), 0)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("ReadFileMetadata() error = %v, want containing %q", err, tt.want)
			}
		})
	}
}

func TestGGUFSecondarySplitAliasesUsePrimaryArchitecture(t *testing.T) {
	for key, value := range map[string]int32{"split.count": 2, "split.no": 1, "split.tensors.count": 0} {
		t.Run(key, func(t *testing.T) {
			var layout SplitLayout
			if err := layout.Check(&Metadata{values: map[string]Value{
				"general.architecture": {value: "llama"}, "split.count": {value: uint16(2)}, "split.no": {value: uint16(0)},
			}}); err != nil {
				t.Fatal(err)
			}
			part := &Metadata{values: map[string]Value{
				"split.count": {value: uint16(2)}, "split.no": {value: uint16(1)}, "split.tensors.count": {value: uint32(0)},
				"llama." + key: {value: value},
			}}
			if err := layout.Check(part); err != nil {
				t.Fatal(err)
			}
			part.values["llama."+key] = Value{value: value + 1}
			if err := layout.Check(part); err == nil || !strings.Contains(err.Error(), key) {
				t.Fatalf("conflicting %s accepted: %v", key, err)
			}
			// Manifest grouping may call Check directly on later parts.
			part.values["general.architecture"] = Value{value: "llama"}
			if err := layout.Check(part); err == nil || !strings.Contains(err.Error(), key) {
				t.Fatalf("repeating general.architecture hid conflicting %s: %v", key, err)
			}
		})
	}
}

func TestSplitRoutingWithoutRepeatedArchitecture(t *testing.T) {
	var layout SplitLayout
	if err := layout.Check(&Metadata{values: map[string]Value{
		"general.architecture":       {value: "qwen4exp"},
		"qwen4exp.expert_used_count": {value: uint32(8)},
	}}); err != nil {
		t.Fatal(err)
	}
	if err := layout.Check(&Metadata{values: map[string]Value{
		"qwen4exp.expert_used_count": {value: []uint32{4, 8}},
	}}); err == nil {
		t.Fatal("architecture-qualified conflict was ignored")
	}
}

func TestReadArrayRejectsOversizedCollectedArray(t *testing.T) {
	var b bytes.Buffer
	writeInternalRaw(t, &b, typeString)
	writeInternalRaw(t, &b, uint64(MaxArraySize+1))

	_, err := readArray(testFile(b.Bytes()), "test")
	if err == nil {
		t.Fatal("readArray unexpectedly succeeded")
	}
	if !strings.Contains(err.Error(), "array size") {
		t.Fatalf("readArray error = %q, want array size error", err)
	}
}

func TestReadArrayRejectsSkippedVersion1StringWithoutTerminator(t *testing.T) {
	var b bytes.Buffer
	writeInternalRaw(t, &b, uint64(4))
	b.WriteString("nope")

	f := testFile(b.Bytes())
	f.Version = 1
	f.maxArraySize = 0
	_, err := readArrayString(f, 1)
	if err == nil || !strings.Contains(err.Error(), "not null terminated") {
		t.Fatalf("readArrayString error = %v, want null-termination error", err)
	}
}

func TestTensorInfoRejectsRowNotMultipleOfBlockSize(t *testing.T) {
	ti := TensorInfo{
		Name:  "bad.weight",
		Shape: []uint64{31},
		Type:  TensorTypeQ4_0,
	}

	if _, ok := ti.numBytes(); ok {
		t.Fatal("numBytes unexpectedly succeeded")
	}
	if got := ti.NumBytes(); got != -1 {
		t.Fatalf("NumBytes() = %d, want -1", got)
	}
}

func TestTensorInfoRejectsElementCountOverflow(t *testing.T) {
	ti := TensorInfo{
		Name:  "bad.weight",
		Shape: []uint64{maxInt64(), 2},
		Type:  TensorTypeF32,
	}

	if got := ti.NumValues(); got != -1 {
		t.Fatalf("NumValues() = %d, want -1", got)
	}
	if got := ti.NumBytes(); got != -1 {
		t.Fatalf("NumBytes() = %d, want -1", got)
	}
}

func TestCurrentTensorTypes(t *testing.T) {
	for _, tt := range []struct {
		value     TensorType
		number    uint32
		name      string
		blockSize int64
		typeSize  int64
	}{
		{value: TensorTypeBitcos2, number: 44, name: "bitcos2", blockSize: 256, typeSize: 72},
		{value: TensorTypeBitcos4, number: 45, name: "bitcos4", blockSize: 256, typeSize: 144},
		{value: TensorTypeTQ1_G, number: 144, name: "tq1_g", blockSize: 256, typeSize: 58},
		{value: TensorTypeF8E4M3, number: 43, name: "f8_e4m3", blockSize: 1, typeSize: 1},
		{value: TensorTypeMXFP4, number: 39, name: "mxfp4", blockSize: 32, typeSize: 17},
		{value: TensorTypeNVFP4, number: 40, name: "nvfp4", blockSize: 64, typeSize: 36},
		{value: TensorTypeQ1_0, number: 41, name: "q1_0", blockSize: 128, typeSize: 18},
		{value: TensorTypeQ2_0, number: 42, name: "q2_0", blockSize: 64, typeSize: 18},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := uint32(tt.value); got != tt.number {
				t.Fatalf("value = %d, want %d", got, tt.number)
			}
			if got := tt.value.String(); got != tt.name {
				t.Fatalf("String() = %q, want %q", got, tt.name)
			}
			if got := tt.value.blockSize(); got != tt.blockSize {
				t.Fatalf("blockSize() = %d, want %d", got, tt.blockSize)
			}
			if got := tt.value.typeSize(); got != tt.typeSize {
				t.Fatalf("typeSize() = %d, want %d", got, tt.typeSize)
			}
		})
	}
}

func TestReadFileMetadataLegacyEncoding(t *testing.T) {
	for _, tt := range []struct {
		name      string
		version   uint32
		byteOrder binary.ByteOrder
	}{
		{name: "version_1", version: 1, byteOrder: binary.LittleEndian},
		{name: "big_endian", version: 3, byteOrder: binary.BigEndian},
	} {
		t.Run(tt.name, func(t *testing.T) {
			path := writeEncodedGGUF(t, tt.version, tt.byteOrder)
			metadata, err := ReadFileMetadata(path, 0)
			if err != nil {
				t.Fatal(err)
			}
			if got := metadata.Architecture(); got != "llama" {
				t.Fatalf("architecture = %q, want llama", got)
			}
			if got := metadata.ParameterCount(); got != 1 {
				t.Fatalf("parameter count = %d, want 1", got)
			}
		})
	}
}

func TestLazyGrowthRequiresDecodedRecords(t *testing.T) {
	// A header may claim far more records than the file contains.
	for _, available := range []int{128, 129} {
		g := lazy[int]{count: uint64(maxInt()), values: make([]int, 128)}
		g.read = func() (int, error) {
			if len(g.values) == available {
				return 0, io.ErrUnexpectedEOF
			}
			return len(g.values), nil
		}
		g.rest()
		if !errors.Is(g.Err(), io.ErrUnexpectedEOF) || len(g.values) != available ||
			cap(g.values) > 256 || (available == 128 && cap(g.values) != 128) {
			t.Fatalf("available=%d, len=%d, cap=%d, err=%v", available, len(g.values), cap(g.values), g.Err())
		}
	}
}

func TestFinishPartiallyReadTensorTable(t *testing.T) {
	const count = 513
	var b bytes.Buffer
	b.WriteString("GGUF")
	writeInternalRaw(t, &b, uint32(3))
	writeInternalRaw(t, &b, uint64(count))
	writeInternalRaw(t, &b, uint64(0))
	for i := range count {
		writeInternalString(t, &b, fmt.Sprintf("blk.%d.weight", i))
		writeInternalRaw(t, &b, uint32(1))
		writeInternalRaw(t, &b, uint64(8))
		writeInternalRaw(t, &b, uint32(TensorTypeF32))
		writeInternalRaw(t, &b, uint64(i*32))
	}
	b.Write(make([]byte, 31+count*32))
	f, err := Open(writeTempFile(t, b.Bytes()))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if !f.HasTensor("blk.128.weight") || !f.HasTensor("blk.0.weight") || len(f.tensors.values) != 129 || cap(f.tensors.values) >= count {
		t.Fatal("named lookup eagerly consumed or reserved the table")
	}
	if _, err := f.CheckedTensorDataOffset(); err != nil {
		t.Fatal(err)
	}
	for i := range count {
		info := f.TensorInfo(fmt.Sprintf("blk.%d.weight", i))
		if !info.Valid() || info.Offset != uint64(i*32) {
			t.Fatalf("descriptor %d after completing table: %+v", i, info)
		}
	}

	// A short file cannot substantiate its declared count.
	short, err := Open(writeTempFile(t, b.Bytes()[:24]))
	if err != nil {
		t.Fatal(err)
	}
	defer short.Close()
	if _, err := short.CheckedTensorDataOffset(); !errors.Is(err, io.EOF) || cap(short.tensors.values) != 0 {
		t.Fatalf("short table capacity %d, error %v", cap(short.tensors.values), err)
	}
}

func TestReadFileMetadataDoesNotPreallocateDeclaredKeyValues(t *testing.T) {
	var b bytes.Buffer
	b.WriteString("GGUF")
	writeInternalRaw(t, &b, uint32(3))
	writeInternalRaw(t, &b, uint64(0))
	writeInternalRaw(t, &b, uint64(maxInt()))

	if _, err := ReadFileMetadata(writeTempFile(t, b.Bytes()), 0); err == nil {
		t.Fatal("ReadFileMetadata unexpectedly succeeded")
	}
}

func writeEncodedGGUF(t *testing.T, version uint32, byteOrder binary.ByteOrder) string {
	t.Helper()

	var b bytes.Buffer
	if byteOrder == binary.BigEndian {
		b.WriteString("FUGG")
	} else {
		b.WriteString("GGUF")
	}
	writeEncodedValue(t, &b, byteOrder, version)
	if version == 1 {
		writeEncodedValue(t, &b, byteOrder, uint32(1))
		writeEncodedValue(t, &b, byteOrder, uint32(1))
	} else {
		writeEncodedValue(t, &b, byteOrder, uint64(1))
		writeEncodedValue(t, &b, byteOrder, uint64(1))
	}
	writeEncodedString(t, &b, byteOrder, version, "general.architecture")
	writeEncodedValue(t, &b, byteOrder, typeString)
	writeEncodedString(t, &b, byteOrder, version, "llama")
	writeEncodedString(t, &b, byteOrder, version, "weight")
	writeEncodedValue(t, &b, byteOrder, uint32(1))
	writeEncodedValue(t, &b, byteOrder, uint64(1))
	writeEncodedValue(t, &b, byteOrder, uint32(TensorTypeF32))
	writeEncodedValue(t, &b, byteOrder, uint64(0))
	for b.Len()%32 != 0 {
		b.WriteByte(0)
	}
	writeEncodedValue(t, &b, byteOrder, float32(0))
	return writeTempFile(t, b.Bytes())
}

func writeEncodedString(t *testing.T, b *bytes.Buffer, byteOrder binary.ByteOrder, version uint32, value string) {
	t.Helper()
	length := len(value)
	if version == 1 {
		length++
	}
	writeEncodedValue(t, b, byteOrder, uint64(length))
	b.WriteString(value)
	if version == 1 {
		b.WriteByte(0)
	}
}

func writeEncodedValue(t *testing.T, b *bytes.Buffer, byteOrder binary.ByteOrder, value any) {
	t.Helper()
	if err := binary.Write(b, byteOrder, value); err != nil {
		t.Fatal(err)
	}
}

func TestTensorReaderReturnsLazyParseError(t *testing.T) {
	var b bytes.Buffer
	writeInternalRaw(t, &b, []byte("GGUF"))
	writeInternalRaw(t, &b, uint32(3))
	writeInternalRaw(t, &b, uint64(1)) // tensors
	writeInternalRaw(t, &b, uint64(0)) // key-values
	writeInternalString(t, &b, "bad.weight")
	writeInternalRaw(t, &b, uint32(MaxTensorDims+1))

	p := writeTempFile(t, b.Bytes())
	f, err := Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	_, _, err = f.TensorReader("bad.weight")
	if err == nil {
		t.Fatal("TensorReader unexpectedly succeeded")
	}
	if !strings.Contains(err.Error(), "dimensions") {
		t.Fatalf("TensorReader error = %q, want dimensions error", err)
	}
}

func TestTensorReaderRejectsInvalidOffset(t *testing.T) {
	var b bytes.Buffer
	writeInternalRaw(t, &b, []byte("GGUF"))
	writeInternalRaw(t, &b, uint32(3))
	writeInternalRaw(t, &b, uint64(1)) // tensors
	writeInternalRaw(t, &b, uint64(0)) // key-values
	writeInternalString(t, &b, "bad.weight")
	writeInternalRaw(t, &b, uint32(1)) // dimensions
	writeInternalRaw(t, &b, uint64(1))
	writeInternalRaw(t, &b, uint32(TensorTypeF32))
	writeInternalRaw(t, &b, ^uint64(0))

	p := writeTempFile(t, b.Bytes())
	f, err := Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	_, _, err = f.TensorReader("bad.weight")
	if err == nil {
		t.Fatal("TensorReader unexpectedly succeeded")
	}
	if !strings.Contains(err.Error(), "offset") {
		t.Fatalf("TensorReader error = %q, want offset error", err)
	}
}

func TestTernaryTensorPayload(t *testing.T) {
	for _, tc := range []struct {
		kind       TensorType
		blockBytes int
	}{{tensorTypeTQ1_0, 54}, {tensorTypeTQ2_0, 66}, {TensorTypeTQ1_G, 58}} {
		t.Run(tc.kind.String(), func(t *testing.T) {
			// Build the wire fixture independently of the type-size table.
			var b bytes.Buffer
			b.WriteString("GGUF")
			writeInternalRaw(t, &b, uint32(3))
			writeInternalRaw(t, &b, uint64(1))
			writeInternalRaw(t, &b, uint64(0))
			writeInternalString(t, &b, "weight")
			writeInternalRaw(t, &b, uint32(2))
			writeInternalRaw(t, &b, []uint64{256, 2})
			writeInternalRaw(t, &b, uint32(tc.kind))
			writeInternalRaw(t, &b, uint64(0))
			b.Write(make([]byte, (32-b.Len()%32)%32))
			payload := bytes.Repeat([]byte{0x53}, tc.blockBytes*2)
			b.Write(payload)
			path := writeTempFile(t, b.Bytes())
			m, err := ReadFileMetadata(path, 0)
			if err != nil || m.ParameterCount() != 512 {
				t.Fatalf("read metadata: parameters=%d, error=%v", m.ParameterCount(), err)
			}
			f, err := Open(path)
			if err != nil {
				t.Fatal(err)
			}
			info, reader, err := f.TensorReader("weight")
			if err != nil {
				f.Close()
				t.Fatal(err)
			}
			got, err := io.ReadAll(reader)
			f.Close()
			if err != nil || !bytes.Equal(payload, got) || info.NumBytes() != int64(len(payload)) {
				t.Fatalf("payload: %d bytes, reported %d, error %v", len(got), info.NumBytes(), err)
			}
			if err := os.Truncate(path, int64(b.Len()-1)); err != nil {
				t.Fatal(err)
			}
			if _, err := ReadFileMetadata(path, 0); !errors.Is(err, ErrUnsupported) {
				t.Fatalf("truncated payload: %v", err)
			}
		})
	}
}

func TestTensorReaderRejectsMissingTensor(t *testing.T) {
	var b bytes.Buffer
	writeInternalRaw(t, &b, []byte("GGUF"))
	writeInternalRaw(t, &b, uint32(3))
	writeInternalRaw(t, &b, uint64(0)) // tensors
	writeInternalRaw(t, &b, uint64(0)) // key-values

	p := writeTempFile(t, b.Bytes())
	f, err := Open(p)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	_, _, err = f.TensorReader("missing.weight")
	if err == nil {
		t.Fatal("TensorReader unexpectedly succeeded")
	}
	if !strings.Contains(err.Error(), "not found") {
		t.Fatalf("TensorReader error = %q, want not found error", err)
	}
}

func testFile(data []byte) *File {
	return &File{
		reader:    newBufferedReader(bytes.NewReader(data), 32<<10),
		byteOrder: binary.LittleEndian,
	}
}

func writeInternalRaw(t *testing.T, b *bytes.Buffer, v any) {
	t.Helper()
	if err := binary.Write(b, binary.LittleEndian, v); err != nil {
		t.Fatal(err)
	}
}

func writeInternalString(t *testing.T, b *bytes.Buffer, s string) {
	t.Helper()
	writeInternalRaw(t, b, uint64(len(s)))
	writeInternalRaw(t, b, []byte(s))
}

func writeTempFile(t *testing.T, data []byte) string {
	t.Helper()
	f, err := os.CreateTemp(t.TempDir(), "")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	if _, err := f.Write(data); err != nil {
		t.Fatal(err)
	}
	return f.Name()
}
