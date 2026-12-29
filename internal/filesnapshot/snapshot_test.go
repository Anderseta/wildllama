package filesnapshot

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSnapshotPreservesOriginalIdentityAfterReplacement(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "weights")
	if err := os.WriteFile(path, []byte("first"), 0600); err != nil {
		t.Fatal(err)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	info, err := entries[0].Info()
	if err != nil {
		t.Fatal(err)
	}
	captured, err := Capture(path, info)
	if err != nil {
		t.Fatal(err)
	}
	before, err := Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(path, path+".old"); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("other"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(path, info.ModTime(), info.ModTime()); err != nil {
		t.Fatal(err)
	}
	current, err := Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	original, err := Stat(path + ".old")
	if err != nil {
		t.Fatal(err)
	}
	for _, snapshot := range []os.FileInfo{captured, before} {
		if Same(snapshot, current) || !Same(snapshot, original) {
			t.Fatal("snapshot followed the replacement instead of the original file")
		}
	}
	if err := os.Truncate(path+".old", 0); err != nil {
		t.Fatal(err)
	}
	truncated, err := Stat(path + ".old")
	if err != nil {
		t.Fatal(err)
	}
	if Same(before, truncated) {
		t.Fatal("a size change must invalidate a snapshot even when the file ID matches")
	}
}

func TestSameRequiresRegularFiles(t *testing.T) {
	dir, err := Stat(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	if Same(dir, dir) || Same(nil, nil) {
		t.Fatal("directories and missing files must not match")
	}
}
