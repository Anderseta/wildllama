package imagegen

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestMiniMaxCheckpointWriterFollowsPublicationDuringCommit(t *testing.T) {
	const size = 512
	path := filepath.Join(t.TempDir(), "video.wanstep")
	data := make([]byte, 16+2*size)
	binary.LittleEndian.PutUint32(data, 1)
	data[16+size] = 1
	m := wanReference{size: int64(len(data))}
	m.view = func(n int, use func([]byte) error) error {
		err := use(data[:n])
		// The first slot has been copied successfully, but the file
		// hasn't been synced yet. Publish the other slot without a notice.
		if err == nil && n == len(data) {
			data[16] = 2
			binary.LittleEndian.PutUint32(data, 2)
		}
		return err
	}
	caughtUp := make(chan struct{})
	last := 0
	wake, join := m.startVideoWriter(77, 2, func(cp *VideoCheckpoint) {
		if cp.Step() <= last {
			return
		}
		saved, err := cp.SaveLatest(path, 2)
		if err != nil {
			t.Error(err)
			return
		}
		last = saved
		if saved == 2 {
			close(caughtUp)
		}
	})
	defer join()
	wake <- struct{}{}
	// The new copy must be durable while the runner is still active.
	// Joining first would mask the missed publication with the exit check.
	select {
	case <-caughtUp:
	case <-time.After(2 * time.Second):
		t.Fatal("writer waited for another notice after the first commit")
	}
	if step, err := SavedVideoStepForSeed(path, size, 2, 77); err != nil || step != 2 {
		t.Fatalf("saved step %d: %v", step, err)
	}
	if saved, err := os.ReadFile(path); err != nil || len(saved) != 32+size || saved[32] != 2 {
		t.Fatalf("wrong slot persisted: %v", err)
	}
}

func TestMiniMaxCheckpointRejectsInvalidPublicationLimit(t *testing.T) {
	m := wanReference{view: func(int, func([]byte) error) error {
		t.Fatal("mapped a publication with no valid steps")
		return nil
	}}
	for _, limit := range []int{-1, 0} {
		if n := m.publishedStep(limit); n != 0 {
			t.Fatalf("accepted step %d with limit %d", n, limit)
		}
	}
}
