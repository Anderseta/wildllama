package filesnapshot

import (
	"errors"
	"io"
	"os"
)

// CommitPartial consumes an exclusively created temporary file. On failure
// the previous destination survives. Check identity after close because
// Windows can finalize the modification timestamp when the writer closes.
func CommitPartial(f *os.File, target string, size int64, writeErr error) error {
	if writeErr == nil {
		writeErr = f.Sync()
	}
	written, statErr := f.Stat()
	closeErr := f.Close()
	current, pathErr := os.Lstat(f.Name())
	if statErr != nil || pathErr != nil || !current.Mode().IsRegular() || !os.SameFile(written, current) {
		// We cannot prove ownership of this name. Never remove or publish
		// its replacement, even if the previous write was successful.
		return errors.Join(errors.New("temporary file changed before publication"), statErr, pathErr, closeErr)
	}
	if writeErr == nil && closeErr == nil && (written.Size() != size || current.Size() != size) {
		writeErr = io.ErrShortWrite
	}
	if writeErr == nil && closeErr == nil {
		writeErr = os.Rename(f.Name(), target)
		if writeErr == nil {
			return nil
		}
	}
	if removeErr := os.Remove(f.Name()); closeErr != nil || removeErr != nil {
		return errors.Join(writeErr, closeErr, removeErr)
	}
	return writeErr
}
