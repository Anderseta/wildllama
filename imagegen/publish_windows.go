package imagegen

import (
	"os"

	"golang.org/x/sys/windows"
)

// MoveFile on a single volume fails if the destination already exists.
func publishOutput(staged, target string) error {
	from, err := windows.UTF16PtrFromString(staged)
	if err != nil {
		return err
	}
	to, err := windows.UTF16PtrFromString(target)
	if err != nil {
		return err
	}
	if err := windows.MoveFile(from, to); err != nil {
		return &os.LinkError{Op: "publish", Old: staged, New: target, Err: err}
	}
	return nil
}
