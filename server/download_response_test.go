package server

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/transfer"
)

func TestDownloadRejectsIncompleteBlobMetadataBeforeResume(t *testing.T) {
	for _, tc := range []struct {
		name         string
		status       int
		span, digest string
	}{
		{"partial", http.StatusPartialContent, "bytes 0-1/10", ""},
		{"partial marked OK", http.StatusOK, "bytes 0-1/10", ""},
		{"pending", http.StatusAccepted, "", ""},
		{"different blob", http.StatusOK, "", "sha256:" + strings.Repeat("f", 64)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodHead {
					t.Errorf("unexpected request %s", r.Method)
				}
				w.Header().Set("Content-Length", "2")
				if tc.span != "" {
					w.Header().Set("Content-Range", tc.span)
				}
				if tc.digest != "" {
					w.Header().Set("Docker-Content-Digest", tc.digest)
				}
				w.WriteHeader(tc.status)
			}))
			defer registry.Close()
			address, _ := url.Parse(registry.URL)
			d := &blobDownload{Name: filepath.Join(t.TempDir(), "blob"), Digest: sharedDownloadOptions(registry.URL).digest}
			if err := os.WriteFile(d.Name+"-partial", []byte("prefix"), 0600); err != nil {
				t.Fatal(err)
			}
			saved := &blobDownloadPart{blobDownload: d, Size: 10}
			if err := saved.checkpointAt(6); err != nil {
				t.Fatal(err)
			}
			if err := d.Prepare(t.Context(), address, &registryOptions{Insecure: true}); err == nil {
				t.Error("accepted incomplete metadata as the full blob size")
			}
			if err := saved.restore(6); err != nil || saved.Completed.Load() != 6 {
				t.Fatalf("lost saved progress: completed=%d err=%v", saved.Completed.Load(), err)
			}
		})
	}
}

func TestDownloadPreservesPinnedSource(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "0")
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprint(w, "data")
	}))
	defer registry.Close()
	opts := sharedDownloadOptions(registry.URL)
	opts.size = 4
	opts.pinnedSource, _ = url.Parse(registry.URL)
	opts.pinnedSource.Scheme = "https"
	if _, err := downloadBlob(t.Context(), opts); err != nil {
		t.Fatal(err)
	}
	if opts.pinnedSource.Scheme != "https" {
		t.Fatal("download worker modified its caller's pinned URL")
	}
}

func TestDownloadRegistryServesBlobDirectly(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "0")
	var hits atomic.Int32
	data := "model weights"
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		if r.Header.Get("Authorization") != "Bearer test-token" {
			t.Error("registry did not receive its token")
			w.WriteHeader(403)
			return
		}
		if r.URL.Path != "/content" {
			http.Redirect(w, r, "/content", http.StatusTemporaryRedirect)
			return
		}
		if r.Header.Get("Range") != "" && r.Header.Get("Range") != "bytes=0-12" {
			t.Errorf("unexpected Range %s", r.Header.Get("Range"))
		}
		fmt.Fprint(w, data)
	}))
	defer registry.Close()
	opts := sharedDownloadOptions(registry.URL)
	opts.regOpts.Token = "test-token"
	opts.size = int64(len(data))
	target, err := manifest.BlobsPath(opts.digest)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := downloadBlob(t.Context(), opts); err != nil {
		t.Fatalf("direct pull: %v", err)
	}
	if hits.Load() != 3 {
		t.Fatalf("requests: got %d, want discovery, redirect and ranged GET", hits.Load())
	}
	if body, err := os.ReadFile(target); err != nil || string(body) != data {
		t.Fatalf("got %q, %v", body, err)
	}
}

func TestDownloadReplacesTruncatedCache(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "0")
	cdn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, "fresh") }))
	defer cdn.Close()
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { http.Redirect(w, r, cdn.URL, 307) }))
	defer registry.Close()
	opts := sharedDownloadOptions(registry.URL)
	opts.size = 5
	path, err := manifest.BlobsPath(opts.digest)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(path, []byte("x"), 0600); err != nil {
		t.Fatal(err)
	}
	hit, err := downloadBlob(t.Context(), opts)
	if data, readErr := os.ReadFile(path); err != nil || readErr != nil || hit || string(data) != "fresh" {
		t.Fatalf("hit=%v file=%q pull=%v read=%v", hit, data, err, readErr)
	}
}

func TestDownloadRegistryOKWithBlobLocation(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "0")
	cdn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, "data") }))
	defer cdn.Close()
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Range") != "" {
			t.Error("ranges belong to the advertised CDN")
			w.WriteHeader(500)
			return
		}
		w.Header().Set("Location", cdn.URL)
	}))
	defer registry.Close()
	opts := sharedDownloadOptions(registry.URL)
	opts.size = 4
	if _, err := downloadBlob(t.Context(), opts); err != nil {
		t.Fatal(err)
	}
}

func TestDirectBlobRangeCanMoveToCDN(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "0")
	var served atomic.Bool
	cdn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" || r.Header.Get("Range") != "bytes=0-3" {
			t.Error("unexpected CDN request headers")
		}
		served.Store(true)
		fmt.Fprint(w, "data")
	}))
	defer cdn.Close()
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer test-token" {
			t.Error("registry token missing")
		}
		if r.Header.Get("Range") != "" {
			http.Redirect(w, r, cdn.URL, 307)
			return
		}
		fmt.Fprint(w, "data")
	}))
	defer registry.Close()
	opts := sharedDownloadOptions(registry.URL)
	opts.regOpts.Token = "test-token"
	opts.size = 4
	if _, err := downloadBlob(t.Context(), opts); err != nil || !served.Load() {
		t.Fatalf("served=%v err=%v", served.Load(), err)
	}
}

func TestDownloadStopsRepeatedStalls(t *testing.T) {
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "0")
	old := downloadStallTimeout
	downloadStallTimeout = 30 * time.Millisecond
	t.Cleanup(func() { downloadStallTimeout = old })
	var hits atomic.Int32
	cdn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { hits.Add(1); <-r.Context().Done() }))
	defer cdn.Close()
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { http.Redirect(w, r, cdn.URL, 307) }))
	defer registry.Close()
	address, _ := url.Parse(registry.URL)
	d := &blobDownload{Name: filepath.Join(t.TempDir(), "blob"), Digest: sharedDownloadOptions(registry.URL).digest, Total: 1}
	d.Parts = []*blobDownloadPart{{blobDownload: d, Size: 1}}
	ctx, cancel := context.WithTimeout(t.Context(), 1400*time.Millisecond)
	defer cancel()
	err := d.run(ctx, address, &registryOptions{Insecure: true})
	if !errors.Is(err, errMaxRetriesExceeded) || !errors.Is(err, errPartStalled) || hits.Load() != maxRetries {
		t.Fatalf("attempts=%d err=%v", hits.Load(), err)
	}
}

func TestDownloadResumesShortChunkedResponse(t *testing.T) {
	// Flushing headers leaves the body chunked: the first response ends with
	// plain EOF rather than the UnexpectedEOF from a short Content-Length body.
	cdn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		requested := req.Header.Get("Range")
		switch requested {
		case "bytes=0-9":
			w.Header().Set("Content-Range", "bytes 0-9/10")
			w.WriteHeader(206)
			w.(http.Flusher).Flush()
			fmt.Fprint(w, "abcdef")
		case "bytes=6-9":
			w.Header().Set("Content-Range", "bytes 6-9/10")
			w.WriteHeader(206)
			fmt.Fprint(w, "ghij")
		default:
			t.Errorf("unexpected request: %s", requested)
			w.WriteHeader(400)
		}
	}))
	defer cdn.Close()
	address, _ := url.Parse(cdn.URL)
	first := &blobDownload{Name: filepath.Join(t.TempDir(), "blob"), Digest: sharedDownloadOptions(cdn.URL).digest, Total: 10}
	resumed := &blobDownload{Name: first.Name, Digest: first.Digest, Total: 10}
	for attempt, download := range []*blobDownload{first, resumed} {
		if err := download.Prepare(t.Context(), address, nil); err != nil {
			t.Fatal(err)
		}
		part := download.Parts[0]
		wantStart := []int64{0, 6}[attempt]
		if part.StartsAt() != wantStart || download.Completed.Load() != wantStart {
			t.Fatalf("attempt %d starts at %d, progress %d, want %d", attempt, part.StartsAt(), download.Completed.Load(), wantStart)
		}
		file, err := os.OpenFile(first.Name+"-partial", os.O_CREATE|os.O_RDWR, 0600)
		if err != nil {
			t.Fatal(err)
		}
		err = download.downloadChunk(t.Context(), cdn.Client(), address, io.NewOffsetWriter(file, part.StartsAt()), part)
		if closeErr := file.Close(); closeErr != nil {
			t.Fatal(closeErr)
		}
		if (attempt == 0 && !errors.Is(err, io.EOF)) || (attempt == 1 && err != nil) {
			t.Fatalf("attempt %d returned %v", attempt, err)
		}
	}
	if data, err := os.ReadFile(first.Name + "-partial"); err != nil || string(data) != "abcdefghij" {
		t.Fatalf("data=%q err=%v", data, err)
	}
}

func TestDownloadResumesWhenRegistryReplaysWholeBlob(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "0")
	const payload = "abcdefghij"
	var ranges atomic.Int32
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if requested := r.Header.Get("Range"); requested != "" {
			if requested != "bytes=6-9" {
				t.Errorf("Range = %q", requested)
			}
			ranges.Add(1)
		}
		fmt.Fprint(w, payload)
	}))
	defer registry.Close()
	opts := sharedDownloadOptions(registry.URL)
	opts.digest, opts.size, _ = GetSHA256Digest(strings.NewReader(payload))
	path, err := manifest.BlobsPath(opts.digest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path+"-partial", []byte(payload[:6]), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path+"-partial-0", []byte(`{"Size":10,"Completed":6}`), 0600); err != nil {
		t.Fatal(err)
	}
	var completed int64
	opts.fn = func(p api.ProgressResponse) {
		if p.Completed > opts.size || p.Completed < 6 {
			t.Errorf("bad progress: %d", p.Completed)
		}
		completed = p.Completed
	}
	if hit, err := downloadBlob(t.Context(), opts); err != nil || hit {
		t.Fatalf("resume hit=%v err=%v", hit, err)
	}
	if ranges.Load() != 1 || completed != opts.size {
		t.Fatalf("requests=%d completed=%d", ranges.Load(), completed)
	}
	if err := verifyDownloadedBlob(t.Context(), opts.digest); err != nil {
		t.Fatal(err)
	}
}

func TestDownloadReplayKeepsCheckpointOnInvalidBody(t *testing.T) {
	for _, tc := range []struct {
		name, body string
		chunked    bool
		want       error
	}{
		{"short prefix", "abc", true, io.EOF},
		{"wrong length", "ghij", false, transfer.ErrInvalidDownloadRange},
		{"overlong", "abcdefghijk", true, transfer.ErrInvalidDownloadRange},
	} {
		t.Run(tc.name, func(t *testing.T) {
			registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if tc.chunked {
					w.(http.Flusher).Flush()
				}
				fmt.Fprint(w, tc.body)
			}))
			defer registry.Close()
			address, _ := url.Parse(registry.URL)
			d := &blobDownload{Name: filepath.Join(t.TempDir(), "blob"), Total: 10}
			d.Completed.Store(6)
			part := &blobDownloadPart{blobDownload: d, Size: 10}
			part.Completed.Store(6)
			if err := part.checkpoint(); err != nil {
				t.Fatal(err)
			}
			var suffix bytes.Buffer
			err := d.downloadChunk(t.Context(), registry.Client(), address, &suffix, part)
			if !errors.Is(err, tc.want) || d.Completed.Load() != 6 || part.Completed.Load() != 6 || suffix.Len() > 4 {
				t.Fatalf("suffix=%q completed=%d part=%d err=%v", suffix.String(), d.Completed.Load(), part.Completed.Load(), err)
			}
			saved := &blobDownloadPart{blobDownload: d, Size: 10}
			if err := saved.restore(10); err != nil || saved.Completed.Load() != 6 {
				t.Fatalf("checkpoint=%d err=%v", saved.Completed.Load(), err)
			}
		})
	}
}

func TestPullModelPreservesManifestCancellation(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		cancel()
		<-r.Context().Done()
	}))
	defer registry.Close()
	name := strings.TrimPrefix(registry.URL, "http://") + "/library/test:latest"
	err := PullModel(ctx, name, "", &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("pull error = %v, want context cancellation", err)
	}
}

func TestDownloadSavesProgressBeforeResponseEnds(t *testing.T) {
	// Cross a checkpoint boundary with only a few bytes and simulate
	// process termination before the request can return a final count.
	const boundary = downloadCheckpointBytes
	d := &blobDownload{Name: filepath.Join(t.TempDir(), "blob"), Total: boundary + 4}
	d.Completed.Store(boundary - 3)
	part := &blobDownloadPart{blobDownload: d, Size: d.Total}
	part.Completed.Store(d.Completed.Load())
	if err := part.checkpoint(); err != nil {
		t.Fatal(err)
	}
	w := &downloadProgressWriter{writer: io.Discard, part: part}
	for _, data := range []string{"ab", "cd", "efg"} {
		if _, err := w.Write([]byte(data)); err != nil {
			t.Fatal(err)
		}
	}
	// Even after the last byte is written, the end of the response may
	// still fail validation. Only the intermediate prefix can be resumed.
	resumed := &blobDownloadPart{blobDownload: d, Size: d.Total}
	if err := resumed.restore(d.Total); err != nil {
		t.Fatal(err)
	}
	if resumed.Completed.Load() != boundary+1 || d.Completed.Load() != d.Total {
		t.Fatalf("resume offset = %d, live progress = %d", resumed.Completed.Load(), d.Completed.Load())
	}
}

func TestDownloadRejectsTerminalErrorWithLastReplayedByte(t *testing.T) {
	d := &blobDownload{Name: filepath.Join(t.TempDir(), "blob"), Total: 6}
	d.Completed.Store(3)
	part := &blobDownloadPart{blobDownload: d, Size: 6}
	part.Completed.Store(3)
	source := &failingLogTestBody{readErr: io.ErrUnexpectedEOF}
	client := &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, ContentLength: 6, Body: source}, nil
	})}
	address, _ := url.Parse("https://fixture.invalid")
	var written bytes.Buffer
	err := d.downloadChunk(t.Context(), client, address, &written, part)
	if !errors.Is(err, source.readErr) || written.Len() != 0 || source.reads != 1 || d.Completed.Load() != 3 {
		t.Fatalf("err=%v, wrote %d, reads=%d, credited=%d", err, written.Len(), source.reads, d.Completed.Load())
	}
}

func TestDownloadRepeatedEmptyReadsPreserveResumeOffset(t *testing.T) {
	for _, prefix := range []string{"", "abc", "abcdef"} {
		t.Run("after_"+prefix, func(t *testing.T) {
			d := &blobDownload{Name: filepath.Join(t.TempDir(), "blob"), Total: 6}
			d.Completed.Store(3)
			part := &blobDownloadPart{blobDownload: d, Size: 6}
			part.Completed.Store(3)
			client := &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
				paused := &pausedUpload{Reader: strings.NewReader("abcdef"[len(prefix):]), pauses: 1000}
				body := io.MultiReader(strings.NewReader(prefix), paused)
				return &http.Response{StatusCode: 200, ContentLength: -1, Body: io.NopCloser(body)}, nil
			})}
			address, _ := url.Parse("https://fixture.invalid")
			err := d.downloadChunk(t.Context(), client, address, io.Discard, part)
			if !errors.Is(err, io.ErrNoProgress) || d.Completed.Load() != 3 || part.Completed.Load() != 3 {
				t.Fatalf("after %q: %v, credited %d, offset %d", prefix, err, d.Completed.Load(), part.Completed.Load())
			}
		})
	}
}

func TestDownloadRollsBackIntermediateCheckpointOnOverlongRange(t *testing.T) {
	const start = downloadCheckpointBytes - 1
	d := &blobDownload{Name: filepath.Join(t.TempDir(), "blob"), Total: start + 4}
	d.Completed.Store(start)
	part := &blobDownloadPart{blobDownload: d, Size: d.Total}
	part.Completed.Store(start)
	if err := part.checkpoint(); err != nil {
		t.Fatal(err)
	}
	client := &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		header := make(http.Header)
		header.Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, d.Total-1, d.Total))
		body := io.MultiReader(strings.NewReader("ab"), strings.NewReader("cde"))
		return &http.Response{StatusCode: 206, ContentLength: -1, Header: header, Body: io.NopCloser(body)}, nil
	})}
	address, _ := url.Parse("https://fixture.invalid")
	err := d.downloadChunk(t.Context(), client, address, io.Discard, part)
	if !errors.Is(err, transfer.ErrInvalidDownloadRange) || d.Completed.Load() != start {
		t.Fatalf("progress = %d, error = %v", d.Completed.Load(), err)
	}
	resumed := &blobDownloadPart{blobDownload: d, Size: d.Total}
	if err := resumed.restore(d.Total); err != nil || resumed.Completed.Load() != start {
		t.Fatalf("resume offset = %d, error = %v", resumed.Completed.Load(), err)
	}
}

func TestDownloadRebuildsIncompletePartLayout(t *testing.T) {
	for _, tc := range []struct {
		name, checkpoint string
		want             int64
	}{
		{"first only", fmt.Sprintf(`{"N":0,"Size":%d,"Completed":3}`, minDownloadPartSize), 3},
		{"truncated partial", fmt.Sprintf(`{"N":0,"Size":%d,"Completed":100}`, minDownloadPartSize), 5},
		{"torn checkpoint", `{"N":`, 0},
		{"oversized checkpoint", fmt.Sprintf(`{"Size":%d,"Completed":5}`, minDownloadPartSize) + strings.Repeat(" ", 8192), 0},
		{"from other range", `{"N":1,"Size":3,"Completed":3}`, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d := &blobDownload{Name: filepath.Join(t.TempDir(), "blob"), Digest: sharedDownloadOptions("http://localhost").digest, Total: minDownloadPartSize + 1}
			if err := os.WriteFile(d.Name+"-partial", []byte("hello"), 0600); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(d.Name+"-partial-0", []byte(tc.checkpoint), 0600); err != nil {
				t.Fatal(err)
			}
			if err := d.Prepare(t.Context(), nil, nil); err != nil {
				t.Fatal(err)
			}
			if len(d.Parts) != 2 || d.Parts[1].Offset != minDownloadPartSize || d.Parts[1].Size != 1 ||
				d.Parts[0].Completed.Load() != tc.want || d.Completed.Load() != tc.want {
				t.Fatalf("incomplete layout: parts=%v progress=%d", d.Parts, d.Completed.Load())
			}
			if tc.want == 0 {
				if _, err := os.Stat(d.Parts[0].Name()); !errors.Is(err, os.ErrNotExist) {
					t.Fatalf("invalid checkpoint left behind: %v", err)
				}
			}
		})
	}
}

func TestDownloadRefusesChangedCheckpointFile(t *testing.T) {
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "0")
	for _, change := range []string{"removed", "truncated", "replaced"} {
		t.Run(change, func(t *testing.T) {
			d := &blobDownload{Name: filepath.Join(t.TempDir(), "blob"), Digest: sharedDownloadOptions("http://localhost").digest, Total: 3}
			path := d.Name + "-partial"
			if err := os.WriteFile(path, []byte("abc"), 0600); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(d.Name+"-partial-0", []byte(`{"Size":3,"Completed":3}`), 0600); err != nil {
				t.Fatal(err)
			}
			if err := d.Prepare(t.Context(), nil, nil); err != nil {
				t.Fatal(err)
			}
			switch change {
			case "removed":
				if err := os.Remove(path); err != nil {
					t.Fatal(err)
				}
			case "truncated":
				if err := os.Truncate(path, 1); err != nil {
					t.Fatal(err)
				}
			case "replaced":
				if err := os.Rename(path, path+".old"); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, []byte("xyz"), 0600); err != nil {
					t.Fatal(err)
				}
			}
			if err := d.run(t.Context(), nil, nil); err == nil {
				t.Fatal("accepted stale part completion")
			}
			if _, err := os.Stat(d.Name); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("invalid partial was published: %v", err)
			}
		})
	}
}

func TestDownloadChunkRejectsOverlongChunkedRange(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Range", "bytes 2-4/9")
		w.WriteHeader(http.StatusPartialContent)
		w.(http.Flusher).Flush()
		fmt.Fprint(w, "CDEF")
	}))
	defer server.Close()
	address, _ := url.Parse(server.URL)
	d := &blobDownload{Name: filepath.Join(t.TempDir(), "blob"), Total: 9}
	part := &blobDownloadPart{Size: 5, blobDownload: d}
	part.Completed.Store(2)
	d.Completed.Store(2)
	if err := part.checkpoint(); err != nil {
		t.Fatal(err)
	}
	var written bytes.Buffer
	err := d.downloadChunk(t.Context(), server.Client(), address, &written, part)
	if !errors.Is(err, transfer.ErrInvalidDownloadRange) || written.Len() > 3 || part.Completed.Load() != 2 || d.Completed.Load() != 2 {
		t.Fatalf("bytes=%q part=%d total=%d error=%v", written.String(), part.Completed.Load(), d.Completed.Load(), err)
	}
	reloaded := &blobDownloadPart{Size: 5, blobDownload: d}
	if err := reloaded.restore(9); err != nil || reloaded.Completed.Load() != 2 {
		t.Fatalf("bad range overwrote the previous checkpoint: completed=%d err=%v", reloaded.Completed.Load(), err)
	}
}

func TestDownloadRetriesPublicationOffline(t *testing.T) {
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "0")
	d := &blobDownload{Name: filepath.Join(t.TempDir(), "blob"), Digest: sharedDownloadOptions("http://localhost").digest, Total: 3}
	if err := os.WriteFile(d.Name+"-partial", []byte("abc"), 0600); err != nil {
		t.Fatal(err)
	}
	checkpoint := d.Name + "-partial-0"
	if err := os.WriteFile(checkpoint, []byte(`{"Size":3,"Completed":3}`), 0600); err != nil {
		t.Fatal(err)
	}
	// An occupied destination prevents the rename.
	if err := os.Mkdir(d.Name, 0700); err != nil {
		t.Fatal(err)
	}
	for attempt := range 2 {
		next := &blobDownload{Name: d.Name, Digest: d.Digest, Total: d.Total}
		if err := next.Prepare(t.Context(), nil, nil); err != nil {
			t.Fatal(err)
		}
		err := next.run(t.Context(), nil, nil)
		if attempt == 0 {
			if err == nil {
				t.Fatal("expected publication to fail")
			}
			if _, err := os.Stat(checkpoint); err != nil {
				t.Fatal("lost completed download on failed rename:", err)
			}
			if err := os.Remove(d.Name); err != nil {
				t.Fatal(err)
			}
		} else if err != nil {
			t.Fatal(err)
		}
	}
	if data, err := os.ReadFile(d.Name); err != nil || string(data) != "abc" {
		t.Fatalf("published %q: %v", data, err)
	}
	if _, err := os.Stat(checkpoint); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("checkpoint left after publication:", err)
	}
}

func TestDownloadChunkRejectsConflictingRangeHeaders(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		ranges []string
	}{
		{"partial marked as full", 200, []string{"bytes 3-5/6"}},
		{"conflicting ranges", 206, []string{"bytes 0-2/3", "bytes 3-5/6"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				for _, span := range tc.ranges {
					w.Header().Add("Content-Range", span)
				}
				w.WriteHeader(tc.status)
				fmt.Fprint(w, "bad")
			}))
			defer registry.Close()
			address, _ := url.Parse(registry.URL)
			d := &blobDownload{Name: filepath.Join(t.TempDir(), "blob"), Total: 3}
			part := &blobDownloadPart{blobDownload: d, Size: d.Total}
			var written bytes.Buffer
			err := d.downloadChunk(t.Context(), registry.Client(), address, &written, part)
			if !errors.Is(err, transfer.ErrInvalidDownloadRange) || written.Len() != 0 || part.Completed.Load() != 0 || d.Completed.Load() != 0 {
				t.Fatalf("ambiguous range advanced download: bytes=%q err=%v", written.String(), err)
			}
			if _, err := os.Stat(part.Name()); !errors.Is(err, os.ErrNotExist) {
				t.Fatal("ambiguous range created a checkpoint")
			}
		})
	}
}

func TestDownloadChunkRejectsWrongBytesBeforeWriting(t *testing.T) {
	for _, tc := range []struct {
		name, span, body string
		status           int
	}{
		{"ignored range", "", "wrong", 200},
		{"wrong range", "bytes 0-2/12", "bad", 206},
		{"changed total", "bytes 6-8/13", "bad", 206},
		{"missing range", "", "bad", 206},
		{"not found", "", "bad", 404},
		{"server error", "", "bad", 503},
	} {
		t.Run(tc.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				if req.Header.Get("Range") != "bytes=6-8" {
					t.Errorf("Range = %q", req.Header.Get("Range"))
				}
				w.Header().Set("Content-Range", tc.span)
				w.WriteHeader(tc.status)
				fmt.Fprint(w, tc.body)
			}))
			defer server.Close()
			address, _ := url.Parse(server.URL)
			download := &blobDownload{Name: filepath.Join(t.TempDir(), "blob"), Total: 12}
			download.Completed.Store(2)
			part := &blobDownloadPart{Offset: 4, Size: 5, blobDownload: download}
			part.Completed.Store(2)
			var written bytes.Buffer
			err := download.downloadChunk(t.Context(), server.Client(), address, &written, part)
			if err == nil || written.Len() != 0 || part.Completed.Load() != 2 || download.Completed.Load() != 2 {
				t.Fatalf("bad response advanced valid data: bytes=%q part=%d total=%d err=%v", written.String(), part.Completed.Load(), download.Completed.Load(), err)
			}
			if _, err := os.Stat(part.Name()); !errors.Is(err, os.ErrNotExist) {
				t.Fatal("invalid response published resume metadata")
			}
		})
	}
}

func TestDownloadPartFailureCancelsSiblingBackoff(t *testing.T) {
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "0")
	firstFailed := make(chan struct{})
	cdn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if req.Header.Get("Range") == "bytes=0-0" {
			w.WriteHeader(503)
			close(firstFailed)
			return
		}
		select {
		case <-firstFailed:
		case <-req.Context().Done():
			return
		}
		// The sibling has entered its one-second retry backoff by this point.
		time.Sleep(100 * time.Millisecond)
		w.Header().Set("Content-Range", "bytes 0-0/2")
		w.WriteHeader(206)
		fmt.Fprint(w, "x")
	}))
	defer cdn.Close()
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		http.Redirect(w, req, cdn.URL, http.StatusTemporaryRedirect)
	}))
	defer registry.Close()
	download := &blobDownload{Name: filepath.Join(t.TempDir(), "blob"), Total: 2, Digest: "sha256:0000000000000000000000000000000000000000000000000000000000000000"}
	for i := range 2 {
		download.Parts = append(download.Parts, &blobDownloadPart{blobDownload: download, N: i, Offset: int64(i), Size: 1})
	}
	address, _ := url.Parse(registry.URL)
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	start := time.Now()
	err := download.run(ctx, address, &registryOptions{Insecure: true})
	if !errors.Is(err, transfer.ErrInvalidDownloadRange) || time.Since(start) >= 700*time.Millisecond {
		t.Fatalf("fatal part error waited for sibling backoff: %v after %v", err, time.Since(start))
	}
}

func TestDownloadKeepsValidWeightsWhenManifestSizeIsWrong(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "0")
	var hits atomic.Int32
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		fmt.Fprint(w, "wrong")
	}))
	defer registry.Close()
	opts := sharedDownloadOptions(registry.URL)
	data := []byte("verified shared model")
	digest, _, err := GetSHA256Digest(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	opts.digest = digest
	opts.size = 5
	path, err := manifest.BlobsPath(digest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	_, err = downloadBlob(t.Context(), opts)
	if err == nil || hits.Load() != 0 {
		t.Errorf("inconsistent manifest caused %d requests, err=%v", hits.Load(), err)
	}
	if got, err := os.ReadFile(path); err != nil || !bytes.Equal(got, data) {
		t.Errorf("valid weights replaced: %q, %v", got, err)
	}
}

func TestDownloadVerificationNormalizesDigest(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	data := []byte("verified")
	digest, _, err := GetSHA256Digest(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	digest = "sha256-" + digest[7:]
	path, err := manifest.BlobsPath(digest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	if err := verifyBlobContext(t.Context(), digest); err != nil {
		t.Fatal(err)
	}
}
