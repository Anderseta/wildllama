//go:build windows

package discover

import (
	"bytes"
	"runtime"
	"testing"
	"unsafe"
)

func TestWindowsCString(t *testing.T) {
	for _, ptr := range []uintptr{0, 1, ^uintptr(0)} {
		if got := windowsCString(ptr); got != "" {
			t.Fatalf("invalid pointer returned %q", got)
		}
	}

	data := bytes.Repeat([]byte{'x'}, 8192)
	var pin runtime.Pinner
	pin.Pin(&data[0])
	defer pin.Unpin()
	start := uintptr(unsafe.Pointer(&data[0]))
	// Start one byte before the first chunk boundary and cross several chunks.
	offset := 255 - int(start%256)
	ptr := start + uintptr(offset)
	if got := windowsCString(ptr); got != "" {
		t.Fatal("accepted an unterminated string")
	}
	for _, size := range []int{4095, 514, 257, 256, 1, 0} {
		data[offset+size] = 0
		if got := windowsCString(ptr); got != string(data[offset:offset+size]) {
			t.Fatalf("length %d returned %d bytes", size, len(got))
		}
	}
}
