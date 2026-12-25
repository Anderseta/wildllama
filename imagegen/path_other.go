//go:build !windows

package imagegen

import "path/filepath"

// ResolveMediaPath resolves existing files and directories.
func ResolveMediaPath(path string) (string, error) {
	return filepath.EvalSymlinks(path)
}
