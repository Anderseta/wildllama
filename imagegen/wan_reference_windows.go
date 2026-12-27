package imagegen

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"os"
	"unsafe"

	"golang.org/x/sys/windows"
)

func openWanReference(size int64) wanReference {
	var id [16]byte
	if _, err := rand.Read(id[:]); err != nil {
		return wanReference{}
	}
	name := `Local\wildllama-wan-` + hex.EncodeToString(id[:])
	ptr, _ := windows.UTF16PtrFromString(name)
	h, err := windows.CreateFileMapping(windows.InvalidHandle, nil, windows.PAGE_READWRITE, uint32(size>>32), uint32(size), ptr)
	if err != nil {
		if h != 0 {
			windows.CloseHandle(h)
		}
		return wanReference{}
	}
	return wanReference{size: size, name: name, close: func() { windows.CloseHandle(h) }, view: func(length int, use func([]byte) error) (err error) {
		if length <= 0 || int64(length) > size || use == nil {
			return os.ErrInvalid
		}
		view, err := mapWanView(h, length)
		if err != nil {
			return err
		}
		defer func() {
			if unmapErr := windows.UnmapViewOfFile(uintptr(unsafe.Pointer(unsafe.SliceData(view)))); unmapErr != nil {
				err = errors.Join(err, unmapErr)
			}
		}()
		return use(view)
	}}
}
