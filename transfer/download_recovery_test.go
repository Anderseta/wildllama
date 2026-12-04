package transfer

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestDownloadPlanReservesUniqueMissingBytes(t *testing.T) {
	dir := t.TempDir()
	a := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("partial"))), Size: resumeThreshold}
	b := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("stored"))), Size: 6}
	for file, data := range map[string]string{digestToPath(a.Digest) + ".tmp": "abc", digestToPath(b.Digest): "stored"} {
		if err := os.WriteFile(filepath.Join(dir, file), []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
	}
	stop := errors.New("disk budget reached")
	opts := DownloadOptions{Blobs: []Blob{a, b, a, b}, DestDir: dir, CheckSpace: func(_ context.Context, path string, n int64) error {
		if path != dir || n != a.Size-3 {
			t.Fatalf("unexpected disk plan: %s %d", path, n)
		}
		return stop
	}}
	if err := Download(t.Context(), opts); !errors.Is(err, stop) {
		t.Fatalf("preflight: %v", err)
	}
	c := a
	c.Size++
	opts.Blobs = []Blob{a, c}
	if err := Download(t.Context(), opts); err == nil || errors.Is(err, stop) {
		t.Fatalf("conflicting sizes: %v", err)
	}
}

func TestConcurrentPullsOwnPartialUntilPublication(t *testing.T) {
	var hits atomic.Int32
	hold, release := make(chan struct{}), make(chan struct{})
	unblock := sync.OnceFunc(func() { close(release) })
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "6")
		if hits.Add(1) == 2 {
			_, _ = fmt.Fprint(w, "ab")
			w.(http.Flusher).Flush()
			close(hold)
			select {
			case <-release:
			case <-r.Context().Done():
				return
			}
			_, _ = fmt.Fprint(w, "cdef")
			return
		}
		_, _ = fmt.Fprint(w, "abcdef")
	}))
	defer server.Close()
	defer unblock()
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	blob := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("abcdef"))), Size: 6}
	opts := DownloadOptions{DestDir: t.TempDir(), Blobs: []Blob{blob}, BaseURL: server.URL, Client: server.Client()}
	owner := make(chan error, 1)
	go func() { owner <- Download(ctx, opts) }()
	select {
	case <-hold:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	wait, stop := context.WithTimeout(ctx, 250*time.Millisecond)
	defer stop()
	if err := Download(wait, opts); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("second caller should wait for the active writer: %v", err)
	}
	if hits.Load() != 2 {
		t.Fatalf("concurrent pull started its own transfer, requests=%d", hits.Load())
	}
	waiting := make(chan error, 1)
	go func() { waiting <- Download(ctx, opts) }()
	unblock()
	if err := <-owner; err != nil {
		t.Fatal(err)
	}
	if err := <-waiting; err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(opts.DestDir, digestToPath(blob.Digest)))
	if hits.Load() != 2 || err != nil || string(data) != "abcdef" {
		t.Fatalf("published %q requests=%d err=%v", data, hits.Load(), err)
	}
}

func TestChunkedDownloadSizeEnforcedWhileCopying(t *testing.T) {
	for _, tc := range []struct {
		name, wire string
		want       error
		wantBytes  int64
	}{
		{"short", "ab", io.ErrUnexpectedEOF, 2},
		{"oversized", "abcdefghij", ErrInvalidDownloadRange, 6},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &downloader{destDir: t.TempDir(), stallTimeout: time.Second, speeds: &speedTracker{}, progress: newProgressTracker(6, func(int64, int64) {})}
			blob := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("abcdef"))), Size: 6}
			ctx, cancel := context.WithCancelCause(t.Context())
			defer cancel(nil)
			n, err := d.save(ctx, cancel, blob, bytes.NewReader([]byte(tc.wire)), 0)
			if !errors.Is(err, tc.want) || n != tc.wantBytes || d.progress.completed.Load() != tc.wantBytes {
				t.Fatalf("saved %d, progress=%d err=%v", n, d.progress.completed.Load(), err)
			}
			target := filepath.Join(d.destDir, digestToPath(blob.Digest))
			if _, err := os.Stat(target); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("published invalid body: %v", err)
			}
			if tc.want == io.ErrUnexpectedEOF {
				buf, err := os.ReadFile(target + ".tmp")
				if err != nil || string(buf) != "ab" {
					t.Fatalf("resume prefix = %q: %v", buf, err)
				}
				n, err = d.save(ctx, cancel, blob, bytes.NewReader([]byte("cdef")), 2)
				if n != 6 || err != nil {
					t.Fatalf("retry: %d %v", n, err)
				}
			}
		})
	}
}

func TestRangeResumePreservesPrefixOnFailure(t *testing.T) {
	denied := errors.New("no space")
	for _, tc := range []struct {
		name, data   string
		cancel, deny bool
		want         error
	}{
		{"short prefix", "a", false, false, io.EOF},
		{"disk reservation", "abc", false, true, denied},
		{"cancel verification", "abc", true, false, context.Canceled},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &downloader{destDir: t.TempDir(), progress: newProgressTracker(6, func(int64, int64) {})}
			b := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("abcdef"))), Size: 6}
			tmp := filepath.Join(d.destDir, digestToPath(b.Digest)+".tmp")
			if err := os.WriteFile(tmp, []byte(tc.data), 0600); err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithCancelCause(t.Context())
			defer cancel(nil)
			if tc.cancel {
				cancel(context.Canceled)
			}
			if tc.deny {
				d.reserveSpace = func(context.Context, string, int64) (DiskReservation, error) { return nil, denied }
			}
			body := bytes.NewReader([]byte("def"))
			n, err := d.save(ctx, cancel, b, body, 3)
			data, readErr := os.ReadFile(tmp)
			if !errors.Is(err, tc.want) || n != 0 || d.progress.completed.Load() != 0 || body.Len() != 3 || readErr != nil || string(data) != tc.data {
				t.Fatalf("resume: err=%v n=%d progress=%d remaining=%d prefix=%q read error=%v", err, n, d.progress.completed.Load(), body.Len(), data, readErr)
			}
		})
	}
}

func TestTransferNegativeConcurrencyAndDuplicateDownloads(t *testing.T) {
	data := []byte("only one transfer")
	blob := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256(data)), Size: int64(len(data))}
	var checks, files, mounts atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case http.MethodGet:
			files.Add(1)
			w.Write(data)
		case http.MethodHead:
			checks.Add(1)
			w.WriteHeader(404)
		case http.MethodPost:
			mounts.Add(1)
			w.WriteHeader(201)
		default:
			t.Errorf("unexpected request %s", r.Method)
		}
	}))
	defer server.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	dir := t.TempDir()
	var end int64
	opts := DownloadOptions{Blobs: []Blob{blob, blob}, BaseURL: server.URL, Client: server.Client(), DestDir: dir, Concurrency: -1, Progress: func(done, total int64) {
		if total != blob.Size || done > total {
			t.Errorf("duplicate progress: %d/%d", done, total)
		}
		end = done
	}}
	if err := Download(ctx, opts); err != nil {
		t.Fatal(err)
	}
	if files.Load() != 2 || end != blob.Size {
		t.Fatalf("requests including discovery=%d progress=%d", files.Load(), end)
	}
	end = 0
	if err := Download(ctx, opts); err != nil || end != blob.Size || files.Load() != 2 {
		t.Fatalf("cached progress=%d err=%v", end, err)
	}
	end = 0
	if err := Upload(ctx, UploadOptions{Blobs: []Blob{blob, blob}, BaseURL: server.URL, Client: server.Client(), SrcDir: dir, Concurrency: -1, Progress: opts.Progress}); err != nil {
		t.Fatal(err)
	}
	if checks.Load() != 1 || mounts.Load() != 1 || end != blob.Size {
		t.Fatalf("upload checks=%d mounts=%d progress=%d", checks.Load(), mounts.Load(), end)
	}
}
