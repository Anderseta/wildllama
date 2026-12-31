//go:build !windows

package filesnapshot

import (
	"fmt"
	"os"
	"reflect"
)

func CanReuseStamp(_ string) bool { return true }

// Stamp uses the change time as well as the file ID to detect in-place edits.
func Stamp(_ *os.File, info os.FileInfo) (string, bool) {
	value := reflect.Indirect(reflect.ValueOf(info.Sys()))
	if !value.IsValid() || value.Kind() != reflect.Struct {
		return "", false
	}
	device, inode := value.FieldByName("Dev"), value.FieldByName("Ino")
	change := value.FieldByName("Ctim")
	if !change.IsValid() {
		change = value.FieldByName("Ctimespec")
	}
	if !device.IsValid() || !inode.IsValid() || !change.IsValid() || !device.CanInterface() || !inode.CanInterface() || !change.CanInterface() {
		// The caller must fall back if there is no reliable change stamp.
		return "", false
	}
	return fmt.Sprintf("%v:%v:%v:%d:%d", device.Interface(), inode.Interface(), change.Interface(), info.Size(), info.ModTime().UnixNano()), true
}
