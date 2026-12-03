package imagegen

import (
	"errors"
	"os"

	"golang.org/x/sys/unix"
)

func publishOutput(staged, target string) error {
	err := unix.RenamexNp(staged, target, unix.RENAME_EXCL)
	if err == nil {
		return nil
	}
	if errors.Is(err, unix.ENOTSUP) || errors.Is(err, unix.EINVAL) {
		return linkOutput(staged, target)
	}
	return &os.LinkError{Op: "publish", Old: staged, New: target, Err: err}
}
