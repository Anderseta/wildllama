package server

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"net/url"
	"path/filepath"
	"strings"
	"testing"
	"testing/synctest"
	"time"
)

type controlledChunk struct {
	data   []byte
	closed chan struct{}
	block  bool
}

func (c *controlledChunk) Close() error { close(c.closed); return nil }
func (c *controlledChunk) Read(p []byte) (int, error) {
	if len(c.data) > 0 {
		n := copy(p, c.data)
		c.data = c.data[n:]
		return n, nil
	}
	if c.block {
		select {
		case <-c.closed:
			return 0, io.ErrClosedPipe
		case <-time.After(2 * time.Minute):
		}
	}
	return 0, io.EOF
}

type slowChunkWriter struct{ bytes.Buffer }

func (w *slowChunkWriter) Write(p []byte) (int, error) {
	time.Sleep(time.Minute)
	return w.Buffer.Write(p)
}

func TestChunkTimeoutOnlyDuringNetworkIO(t *testing.T) {
	for _, mode := range []string{"cancel", "stall", "slow-disk"} {
		t.Run(mode, func(t *testing.T) {
			dir := t.TempDir()
			synctest.Test(t, func(t *testing.T) {
				body := &controlledChunk{data: []byte("ok"), closed: make(chan struct{}), block: mode != "slow-disk"}
				client := &http.Client{Transport: huggingFaceRoundTrip(func(*http.Request) (*http.Response, error) {
					return &http.Response{StatusCode: 200, Body: body, ContentLength: -1}, nil
				})}
				b := &blobDownload{Total: 2, Name: filepath.Join(dir, "weights"), Digest: "sha256:" + strings.Repeat("1", 64)}
				part := &blobDownloadPart{Size: 2, blobDownload: b}
				u, err := url.Parse("https://fixture.invalid/test")
				if err != nil {
					t.Fatal(err)
				}
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				var writer io.Writer = io.Discard
				if mode == "slow-disk" {
					writer = &slowChunkWriter{}
				}
				if mode == "cancel" {
					time.AfterFunc(time.Second, cancel)
				}
				start := time.Now()
				err = b.downloadChunk(ctx, client, u, writer, part)
				elapsed := time.Since(start)
				switch mode {
				case "cancel":
					if !errors.Is(err, context.Canceled) || elapsed != time.Second {
						t.Fatalf("cancel took %v: %v", elapsed, err)
					}
				case "stall":
					if !errors.Is(err, errPartStalled) || elapsed != downloadStallTimeout {
						t.Fatalf("stall took %v: %v", elapsed, err)
					}
				case "slow-disk":
					if err != nil || part.Completed.Load() != 2 {
						t.Fatalf("unnecessary retry after a local write: %v", err)
					}
				}
				select {
				case <-body.closed:
				default:
					t.Fatal("open response")
				}
				if mode != "slow-disk" && (part.Completed.Load() != 0 || b.Completed.Load() != 0) {
					t.Fatal("incomplete end of stream credited as a successful transfer")
				}
			})
		})
	}
}
