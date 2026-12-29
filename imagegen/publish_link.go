//go:build !windows

package imagegen

import "os"

// A hard link publishes the validated bytes without replacing another writer.
// The engine owns the staging directory and removes leftover names on exit.
func linkOutput(staged, target string) error {
	if err := os.Link(staged, target); err != nil {
		return err
	}
	_ = os.Remove(staged)
	return nil
}
