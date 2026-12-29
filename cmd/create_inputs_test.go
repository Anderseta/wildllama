package cmd

import (
	"context"
	"errors"
	"path/filepath"
	"runtime"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
)

func TestCreateInputsOnlyUploadEachDigestOnce(t *testing.T) {
	dir := t.TempDir()
	req := &api.CreateRequest{
		Files:      map[string]string{filepath.Join(dir, "a.gguf"): "weight", filepath.Join(dir, "part", "b.gguf"): "other"},
		DraftFiles: map[string]string{filepath.Join(dir, "aux", "draft.gguf"): "weight"},
	}
	var calls atomic.Int32
	if err := prepareCreateBlobs(t.Context(), req, func(_ context.Context, source, digest string) error {
		calls.Add(1)
		if req.Files[source] != digest && req.DraftFiles[source] != digest {
			return errors.New("wrong digest")
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	if calls.Load() != 2 || req.Files["a.gguf"] != "weight" || req.Files["part/b.gguf"] != "other" || req.DraftFiles["draft.gguf"] != "weight" {
		t.Fatalf("calls %d, files %v draft %v", calls.Load(), req.Files, req.DraftFiles)
	}
}

func TestCreateInputsRejectCollisionsBeforeUpload(t *testing.T) {
	dir := t.TempDir()
	src := filepath.Join(dir, "model.gguf")
	alias := dir + string(filepath.Separator) + "." + string(filepath.Separator) + "model.gguf"
	req := &api.CreateRequest{Files: map[string]string{src: "a", alias: "b"}}
	var calls atomic.Int32
	err := prepareCreateBlobs(t.Context(), req, func(context.Context, string, string) error { calls.Add(1); return nil })
	if err == nil || calls.Load() != 0 || len(req.Files) != 2 {
		t.Fatalf("err=%v calls=%d files=%v", err, calls.Load(), req.Files)
	}
}

func TestCreateInputsAbortSiblingsAndKeepOriginalNames(t *testing.T) {
	same := errors.New("shard upload failed")
	dir := t.TempDir()
	base, aux := filepath.Join(dir, "model.gguf"), filepath.Join(dir, "draft.gguf")
	req := &api.CreateRequest{Files: map[string]string{base: "a"}, DraftFiles: map[string]string{aux: "b"}}
	parent, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	started := make(chan struct{})
	var calls atomic.Int32
	err := prepareCreateBlobs(parent, req, func(ctx context.Context, source, digest string) error {
		if calls.Add(1) == 1 {
			if runtime.GOMAXPROCS(0) > 2 {
				select {
				case <-started:
				case <-ctx.Done():
					return ctx.Err()
				}
			}
			return same
		}
		close(started)
		<-ctx.Done()
		return ctx.Err()
	})
	if !errors.Is(err, same) || parent.Err() != nil || req.Files[base] != "a" || req.DraftFiles[aux] != "b" {
		t.Fatalf("partial import survived failure: %v %v %v", err, req.Files, req.DraftFiles)
	}
	cancel()
	err = prepareCreateBlobs(parent, req, func(context.Context, string, string) error { return same })
	if !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
