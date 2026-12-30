package filesnapshot

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"
)

func TestVideoPartialPublication(t *testing.T) {
	for _, scenario := range []string{"complete", "interrupted", "short", "replaced"} {
		t.Run(scenario, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "slot")
			if err := os.WriteFile(path, []byte("old"), 0600); err != nil {
				t.Fatal(err)
			}
			f, err := os.Create(path + ".partial")
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			if _, err := f.WriteString("new"); err != nil {
				t.Fatal(err)
			}
			size := int64(3)
			var writeErr error
			switch scenario {
			case "short":
				size++
			case "interrupted":
				writeErr = io.ErrUnexpectedEOF
			case "replaced":
				// A different path wins the name before commit. Windows may
				// disallow rename while a writer's handle is open. Exercise
				// the failed-handle case there without requiring privileges.
				if err := os.Rename(f.Name(), path+".old"); err != nil {
					if err := f.Close(); err != nil {
						t.Fatal(err)
					}
					if err := os.Remove(f.Name()); err != nil {
						t.Fatal(err)
					}
				}
				if err := os.WriteFile(f.Name(), []byte("alt"), 0600); err != nil {
					t.Fatal(err)
				}
			}
			err = CommitPartial(f, path, size, writeErr)
			if (err == nil) != (scenario == "complete") {
				t.Fatalf("commit error: %v", err)
			}
			if writeErr != nil && !errors.Is(err, writeErr) {
				t.Fatal("lost write error")
			}
			want := "old"
			if scenario == "complete" {
				want = "new"
			}
			if data, err := os.ReadFile(path); err != nil || string(data) != want {
				t.Fatalf("target %q: %v", data, err)
			}
			if data, err := os.ReadFile(f.Name()); scenario == "replaced" {
				if err != nil || string(data) != "alt" {
					t.Fatal("replacement was lost")
				}
			} else if !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("partial left behind: %v", err)
			}
		})
	}
}
