package imagegen

import (
	"errors"
	"os"

	"golang.org/x/sys/unix"
)

func publishOutput(staged, target string) error {
	err := unix.Renameat2(unix.AT_FDCWD, staged, unix.AT_FDCWD, target, unix.RENAME_NOREPLACE)
	if err == nil {
		return nil
	}
	if errors.Is(err, unix.ENOSYS) || errors.Is(err, unix.EINVAL) || errors.Is(err, unix.EOPNOTSUPP) {
		return linkOutput(staged, target)
	}
	return &os.LinkError{Op: "publish", Old: staged, New: target, Err: err}
}
