//go:build windows

package imagegen

import (
	"path/filepath"
	"strings"

	"golang.org/x/sys/windows"
)

// ResolveMediaPath resolves existing files and directories, including junctions.
// EvalSymlinks can leave a directory junction (ModeIrregular) in the
// returned path. Ask Windows for the target of a metadata-only handle,
// without reading any model data or denying concurrent readers/writers.
func ResolveMediaPath(path string) (string, error) {
	name, err := windows.UTF16PtrFromString(path)
	if err != nil {
		return "", err
	}
	h, err := windows.CreateFile(name, 0, windows.FILE_SHARE_READ|windows.FILE_SHARE_WRITE|windows.FILE_SHARE_DELETE,
		nil, windows.OPEN_EXISTING, windows.FILE_FLAG_BACKUP_SEMANTICS, 0)
	if err != nil {
		return filepath.EvalSymlinks(path)
	}
	defer windows.CloseHandle(h)
	buf := make([]uint16, 512)
	for {
		n, err := windows.GetFinalPathNameByHandle(h, &buf[0], uint32(len(buf)), 0)
		if err != nil || n == 0 || n > 32768 {
			return filepath.EvalSymlinks(path)
		}
		if int(n) >= len(buf) {
			buf = make([]uint16, n+1)
			continue
		}
		final := windows.UTF16ToString(buf[:n])
		if share, ok := strings.CutPrefix(final, `\\?\UNC\`); ok {
			return `\\` + share, nil
		}
		if local, ok := strings.CutPrefix(final, `\\?\`); ok && len(local) > 2 && local[1] == ':' {
			return local, nil
		}
		return final, nil
	}
}
