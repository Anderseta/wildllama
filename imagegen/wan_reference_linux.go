package imagegen

import (
	"os"

	"golang.org/x/sys/unix"
)

func openWanReference(size int64, keepView bool) wanReference {
	fd, err := unix.MemfdCreate("wildllama-wan", unix.MFD_CLOEXEC)
	if err != nil {
		return wanReference{}
	}
	file := os.NewFile(uintptr(fd), "wan-reference")
	if err := file.Truncate(size); err != nil {
		file.Close()
		return wanReference{}
	}
	// os/exec installs the first ExtraFiles entry at descriptor 3 in the child.
	m := wanReference{size: size, name: "fd:3", file: file, close: func() { file.Close() }}
	return m.withViews(keepView, func(length int) ([]byte, error) {
		return unix.Mmap(fd, 0, length, unix.PROT_READ|unix.PROT_WRITE, unix.MAP_SHARED)
	}, unix.Munmap)
}
