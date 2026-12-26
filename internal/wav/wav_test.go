package wav

import (
	"encoding/binary"
	"testing"
)

func TestParsePCMLayout(t *testing.T) {
	// Stream lengths can be unknown. Frame layout must still be consistent.
	for _, tc := range []struct{ field, offset int }{{0, 32}, {1, 32}, {4, 32}, {0, 28}, {2, 28}} {
		b := append(SpeechHeader(), 0, 0)
		binary.LittleEndian.PutUint16(b[tc.offset:], uint16(tc.field))
		if _, err := Parse(b); err == nil {
			t.Errorf("accepted inconsistent field at %d = %d", tc.offset, tc.field)
		}
	}
}

func TestParseExtensibleChunk(t *testing.T) {
	le := binary.LittleEndian
	header := SpeechHeader()
	b := append(header[:36:36], make([]byte, 24)...)
	b = append(b, header[36:]...)
	b = append(b, 0, 0)
	le.PutUint32(b[16:], 40)
	le.PutUint16(b[20:], 0xfffe)
	le.PutUint16(b[36:], 22)
	le.PutUint16(b[38:], 16)
	copy(b[44:], []byte{1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71})
	if f, err := Parse(b); err != nil || f.Format != 1 || len(f.PCM) != 2 {
		t.Fatalf("valid extensible PCM: %+v %v", f, err)
	}
	for _, n := range []uint16{0, 8, 23, 65535} {
		le.PutUint16(b[36:], n)
		if _, err := Parse(b); err == nil {
			t.Errorf("accepted extension length %d", n)
		}
	}
}
