//go:build !cgo

package imagegen

import (
	"unsafe"

	"golang.org/x/sys/windows"
)

func mapWanView(h windows.Handle, length int) ([]byte, error) {
	// The pure Go binding exposes Win32's return value as uintptr. This
	// address belongs to the OS, outside the Go heap. The caller holds
	// the section lease and unmaps the view only after the callback.
	addr, err := windows.MapViewOfFile(h, windows.FILE_MAP_READ|windows.FILE_MAP_WRITE, 0, 0, uintptr(length))
	if err != nil {
		return nil, err
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(addr)), length), nil
}
