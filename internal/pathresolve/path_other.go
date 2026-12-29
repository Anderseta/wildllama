//go:build !windows

package pathresolve

import "path/filepath"

// Existing resolves existing files and directories.
func Existing(path string) (string, error) {
	return filepath.EvalSymlinks(path)
}
