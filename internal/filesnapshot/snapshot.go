// Package filesnapshot identifies local files across slow operations without
// keeping handles open during downloads or child process launches.
package filesnapshot

import (
	"fmt"
	"os"
	"runtime"
)

// Stat is like os.Stat, with identity fixed before returning. On Windows a
// path-based FileInfo can defer looking up the file ID until the first call
// to os.SameFile, by which time the path may refer to a different file.
func Stat(path string) (os.FileInfo, error) {
	if runtime.GOOS != "windows" {
		return os.Stat(path)
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()
	return file.Stat()
}

// Capture pins a regular file previously observed by ReadDir or Lstat.
func Capture(path string, info os.FileInfo) (os.FileInfo, error) {
	if runtime.GOOS != "windows" {
		return info, nil
	}
	pinned, err := Stat(path)
	if err != nil {
		return nil, err
	}
	if !Same(info, pinned) {
		return nil, fmt.Errorf("file changed while checking %s", path)
	}
	return pinned, nil
}

// Same checks identity and metadata, not content. At least the earlier
// observation must have come from a handle, Stat or Capture.
func Same(a, b os.FileInfo) bool {
	return a != nil && b != nil && a.Mode().IsRegular() && b.Mode().IsRegular() &&
		a.Size() == b.Size() && a.ModTime().Equal(b.ModTime()) && os.SameFile(a, b)
}
