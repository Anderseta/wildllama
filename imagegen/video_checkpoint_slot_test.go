package imagegen

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestMiniMaxCheckpointSlotViews(t *testing.T) {
	const size = 65537
	path := filepath.Join(t.TempDir(), "video.wanstep")
	data := make([]byte, 16+2*size)
	data[16], data[16+size-1] = 1, 2
	data[16+size], data[len(data)-1] = 3, 4
	c := &VideoCheckpoint{size: int64(len(data)), seed: 27}
	c.memory.size = c.size
	for _, step := range []int{1, 2} {
		c.step = step
		binary.LittleEndian.PutUint32(data, uint32(step))
		end := 16 + (1+step%2)*size
		c.memory.view = func(n int, use func([]byte) error) error {
			if n != end {
				t.Fatalf("step %d mapped %d bytes, want %d", step, n, end)
			}
			return use(data[:n:n])
		}
		if err := c.Save(path); err != nil {
			t.Fatal(err)
		}
		saved, err := os.ReadFile(path)
		if err != nil || len(saved) != 32+size || !bytes.Equal(saved[32:], data[end-size:end]) {
			t.Fatalf("step %d persisted the wrong slot: %v", step, err)
		}
		if err := c.VerifySaved(path, size, 2); err != nil {
			t.Fatal(err)
		}
	}
	// Even though step 2 fits in a shorter view, the runner must still
	// own both slots. Never persist a truncated mapping.
	c.memory.size--
	if err := c.Save(path); !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("accepted a short mapping: %v", err)
	}
	c.memory.size = c.size
	c.memory.view = func(n int, use func([]byte) error) error { return use(data[:n-1]) }
	if err := c.VerifySaved(path, size, 2); !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("accepted a short view: %v", err)
	}
}

func TestMiniMaxCheckpointRetainsOpeningIdentity(t *testing.T) {
	const size = 512
	path := filepath.Join(t.TempDir(), "video.wanstep")
	data := make([]byte, 16+2*size)
	binary.LittleEndian.PutUint32(data, 2)
	c := &VideoCheckpoint{size: int64(len(data)), step: 2, seed: 27}
	c.memory.view = func(n int, use func([]byte) error) error { return use(data[:n]) }
	if err := c.Save(path); err != nil {
		t.Fatal(err)
	}
	f, _, err := openVideoCheckpoint(path, size, 2)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if err := f.checkIdentity(); err != nil {
		t.Fatal(err)
	}
	// Model a rewrite after the header read, without changing size or inode.
	changed := f.opened.ModTime().Add(-time.Hour)
	if err := os.Chtimes(path, changed, changed); err != nil {
		t.Fatal(err)
	}
	if err := f.checkIdentity(); err == nil {
		t.Fatal("accepted a checkpoint changed after opening")
	}
}
