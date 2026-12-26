package server

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"github.com/ollama/ollama/manifest"
)

var modelHashBuffers = sync.Pool{New: func() any { buffer := make([]byte, 1024*1024); return &buffer }}

func blobVerificationMarker(digest string) (string, error) {
	path, err := ggufMetadataPath(digest)
	return path + ".verify-pending", err
}

func markBlobVerificationPending(digest string) error {
	path, err := blobVerificationMarker(digest)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		return err
	}
	file, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		return err
	}
	return file.Close()
}

func blobVerificationPending(digest string) (bool, error) {
	path, err := blobVerificationMarker(digest)
	if err != nil {
		return false, err
	}
	_, err = os.Stat(path)
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	return err == nil, err
}

func clearBlobVerificationPending(digest string) error {
	path, err := blobVerificationMarker(digest)
	if err != nil {
		return err
	}
	err = os.Remove(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	return err
}

type modelBlobReader struct {
	context context.Context
	source  io.Reader
}

func (r modelBlobReader) Read(buffer []byte) (int, error) {
	if err := r.context.Err(); err != nil {
		return 0, err
	}
	n, err := r.source.Read(buffer)
	if cancelled := r.context.Err(); cancelled != nil {
		return n, cancelled
	}
	return n, err
}

func hashModelBlob(ctx context.Context, source io.Reader) (string, int64, error) {
	if err := ctx.Err(); err != nil {
		return "", 0, err
	}
	h := sha256.New()
	buffer := modelHashBuffers.Get().(*[]byte)
	defer modelHashBuffers.Put(buffer)
	n, err := io.CopyBuffer(h, modelBlobReader{context: ctx, source: source}, *buffer)
	if err != nil {
		return "", n, err
	}
	return fmt.Sprintf("sha256:%x", h.Sum(nil)), n, nil
}

func verifyPendingBlob(ctx context.Context, digest string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	pending, err := blobVerificationPending(digest)
	if err != nil || !pending {
		return err
	}
	return verifyBlobContext(ctx, digest)
}

// Tensor and GGUF transfers share the blob store. The tensor downloader
// validates new data, but can reuse an interrupted GGUF download by size.
// Scan the small marker directory once instead of statting every tensor.
func verifyPendingTransfer(ctx context.Context, layers []manifest.Layer) error {
	return verifyMarkedLayers(ctx, layers, verifyDownloadedBlob)
}

func verifyMarkedLayers(ctx context.Context, layers []manifest.Layer, verify func(context.Context, string) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	entries, err := os.ReadDir(ggufMetadataDir())
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	pending := make(map[string]bool)
	for _, entry := range entries {
		if digest, ok := strings.CutSuffix(entry.Name(), ".json.verify-pending"); ok {
			pending[manifest.NormalizeDigest(digest)] = true
		}
	}
	for _, layer := range layers {
		if len(pending) == 0 {
			break
		}
		key := manifest.NormalizeDigest(layer.Digest)
		if pending[key] {
			if err := verify(ctx, layer.Digest); err != nil {
				return err
			}
			delete(pending, key)
		}
	}
	return ctx.Err()
}

// A known digest is normally a cheap metadata lookup. Only hash existing
// weights for a pending verification or when a client reports a different
// size. A stale size alone must never authorize replacing healthy weights.
func checkImportBlob(ctx context.Context, path, digest string, size int64) (int64, error) {
	info, err := os.Stat(path)
	if err != nil {
		return 0, err
	}
	if !info.Mode().IsRegular() {
		return 0, fmt.Errorf("blob %q is not a regular file", digest)
	}
	if size >= 0 && info.Size() != size {
		return info.Size(), verifyBlobContext(ctx, digest)
	}
	return info.Size(), verifyPendingBlob(ctx, digest)
}
