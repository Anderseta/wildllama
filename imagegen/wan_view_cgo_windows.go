//go:build cgo

package imagegen

/*
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>

// Return the actual mapping pointer, not a Go integer, and capture the
// thread's last error before crossing the cgo boundary.
static void *wan_map_view(uintptr_t handle, size_t size, DWORD *code) {
    void *view = MapViewOfFile((HANDLE)handle, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, size);
    if (view == NULL) *code = GetLastError();
    return view;
}
*/
import "C"

import (
	"syscall"
	"unsafe"

	"golang.org/x/sys/windows"
)

func mapWanView(h windows.Handle, length int) ([]byte, error) {
	var code C.DWORD
	p := C.wan_map_view(C.uintptr_t(h), C.size_t(length), &code)
	if p == nil {
		return nil, syscall.Errno(code)
	}
	return unsafe.Slice((*byte)(p), length), nil
}
