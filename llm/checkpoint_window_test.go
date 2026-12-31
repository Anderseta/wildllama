package llm

import (
	"bytes"
	"encoding/binary"
	"io"
	"os"
	"testing"
	"testing/iotest"
)

func windowFixture(count int) ([]byte, []int) {
	data := make([]byte, 0, 24+4*count)
	for _, v := range []uint32{0x67677371, 4, uint32(count + 4), 0xffffffff, 1, uint32(count)} {
		data = binary.LittleEndian.AppendUint32(data, v)
	}
	tokens := make([]int, count)
	for i := range tokens {
		tokens[i] = i % 31000
		data = binary.LittleEndian.AppendUint32(data, uint32(tokens[i]))
	}
	return data, tokens
}

// Split words across base references, including the end of the first probe.
func windowRecords(size, span int) []byte {
	var records []byte
	for offset := 0; offset < size; offset += span {
		records = append(records, 2)
		records = binary.LittleEndian.AppendUint32(records, uint32(min(size-offset, span)))
		records = binary.LittleEndian.AppendUint64(records, uint64(offset))
	}
	return append(records, 0)
}

func TestCheckpointWindowReadLimit(t *testing.T) {
	data, tokens := windowFixture(59392)
	for _, legacy := range []bool{true, false} {
		raw, header := data, 24
		if legacy {
			raw, header = append([]byte(nil), data[12:]...), 12
			binary.LittleEndian.PutUint32(raw, 0x67677371)
			binary.LittleEndian.PutUint32(raw[4:], 4)
		}
		for _, length := range []int{12000, len(tokens)} {
			reader := bytes.NewReader(append(raw, make([]byte, 65536)...))
			n, ok, err := checkpointMatch(reader, tokens[:length], nil)
			read := reader.Size() - int64(reader.Len())
			if err != nil || n != length || ok != (length == len(tokens)) || read != int64(header+4*length) {
				t.Fatalf("legacy=%v, length=%d: got %d, %v, %v, read %d bytes", legacy, length, n, ok, err, read)
			}
		}
	}
}

func TestCheckpointGrowingWindows(t *testing.T) {
	data, tokens := windowFixture(131072)
	for _, span := range []int{4097, 65535, 65536} {
		records := windowRecords(len(data), span)
		input := readCheckpointRecords(bytes.NewReader(records), bytes.NewReader(data), int64(len(data)), int64(len(data)))
		if n, ok, err := checkpointMatch(input, tokens, nil); err != nil || !ok || n != len(tokens) {
			t.Fatalf("span %d: %d, %v, %v", span, n, ok, err)
		}
	}
	for _, i := range []int{1018, 2042, 4090, 8186, 16378, 32762, len(tokens) - 1} {
		end := 24 + 4*(i+1)
		tokens[i]++
		n, ok, err := checkpointMatch(iotest.DataErrReader(bytes.NewReader(data[:end])), tokens, nil)
		if err != nil || ok || n != i {
			t.Fatalf("mismatch at %d: %d, %v, %v", i, n, ok, err)
		}
		tokens[i]--
		if _, _, err = checkpointMatch(bytes.NewReader(data[:end-1]), tokens, nil); err == nil {
			t.Fatalf("accepted incomplete word at %d", i)
		}
	}
	if n, ok, err := checkpointMatch(bytes.NewReader(data), tokens[:12000], nil); err != nil || ok || n != 12000 {
		t.Fatalf("short prompt: %d, %v, %v", n, ok, err)
	}
}

type countedWindowFile struct {
	*os.File
	reads, size int64
}

func (f *countedWindowFile) ReadAt(p []byte, off int64) (int, error) {
	n, err := f.File.ReadAt(p, off)
	f.reads++
	f.size += int64(n)
	return n, err
}

func BenchmarkCheckpointPrefixWindow(b *testing.B) {
	data, tokens := windowFixture(59392)
	f, err := os.CreateTemp(b.TempDir(), "slot")
	if err != nil {
		b.Fatal(err)
	}
	defer f.Close()
	if _, err := f.Write(data); err != nil {
		b.Fatal(err)
	}
	size := int64(len(data))
	records := windowRecords(len(data), 65536)
	for _, tc := range []struct {
		name  string
		delta bool
		match int
	}{
		{"full", false, len(tokens)}, {"delta", true, len(tokens)}, {"edited", false, 77},
	} {
		b.Run(tc.name, func(b *testing.B) {
			if tc.match < len(tokens) {
				tokens[tc.match]++
				defer func() { tokens[tc.match]-- }()
			}
			file := &countedWindowFile{File: f}
			b.ReportAllocs()
			for b.Loop() {
				var input io.Reader
				if tc.delta {
					input = readCheckpointRecords(bytes.NewReader(records), file, size, size)
				} else {
					input = io.NewSectionReader(file, 0, size)
				}
				if n, ok, err := checkpointMatch(input, tokens, nil); err != nil || ok != (tc.match == len(tokens)) || n != tc.match {
					b.Fatal(n, ok, err)
				}
			}
			b.ReportMetric(float64(file.reads)/float64(b.N), "reads/op")
			b.ReportMetric(float64(file.size)/float64(b.N), "read-B/op")
		})
	}
}
