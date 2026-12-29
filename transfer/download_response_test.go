package transfer

import (
	"bytes"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestValidateDownloadResponse(t *testing.T) {
	for _, tc := range []struct {
		name, contentRange  string
		status              int
		offset, size, total int64
		length              int64
		invalid             bool
	}{
		{name: "full", status: 200, size: 10, total: 10, length: 10},
		{name: "chunked full", status: 200, size: 10, total: 10, length: -1},
		{name: "empty blob", status: 200},
		{name: "nonempty declared empty", status: 200, length: 7, invalid: true},
		{name: "negative expected size", status: 200, size: -1, total: -1, length: 7, invalid: true},
		{name: "partial", status: 206, offset: 4, size: 3, total: 10, length: 3, contentRange: "bytes 4-6/10"},
		{name: "chunked partial", status: 206, offset: 4, size: 3, total: 10, length: -1, contentRange: "bytes 4-6/10"},
		{name: "unknown representation size", status: 206, offset: 4, size: 3, total: 10, length: 3, contentRange: "bytes 4-6/*"},
		{name: "case insensitive unit", status: 206, offset: 4, size: 3, total: 10, length: 3, contentRange: "BYTES 4-6/10"},
		{name: "ignored resume range", status: 200, offset: 4, size: 6, total: 10, length: 10, invalid: true},
		{name: "ignored multipart range", status: 200, size: 3, total: 10, length: 10, invalid: true},
		{name: "range in full response", status: 200, size: 10, total: 10, length: 10, contentRange: "bytes 10-19/20", invalid: true},
		{name: "missing range", status: 206, offset: 4, size: 3, total: 10, length: 3, invalid: true},
		{name: "wrong first byte", status: 206, offset: 4, size: 3, total: 10, length: 3, contentRange: "bytes 0-2/10", invalid: true},
		{name: "wrong last byte", status: 206, offset: 4, size: 3, total: 10, length: 3, contentRange: "bytes 4-7/10", invalid: true},
		{name: "changed representation", status: 206, offset: 4, size: 3, total: 10, length: 3, contentRange: "bytes 4-6/11", invalid: true},
		{name: "wrong length", status: 206, offset: 4, size: 3, total: 10, length: 2, contentRange: "bytes 4-6/10", invalid: true},
		{name: "wrong unit", status: 206, offset: 4, size: 3, total: 10, length: 3, contentRange: "items 4-6/10", invalid: true},
		{name: "malformed", status: 206, offset: 4, size: 3, total: 10, length: 3, contentRange: "bytes 4-6/10/11", invalid: true},
		{name: "negative", status: 206, offset: 4, size: 3, total: 10, length: 3, contentRange: "bytes -4-6/10", invalid: true},
		{name: "overflow", status: 206, offset: 4, size: 3, total: 10, length: 3, contentRange: "bytes 4-18446744073709551615/10", invalid: true},
		{name: "expected range overflow", status: 206, offset: math.MaxInt64, size: 2, total: math.MaxInt64, length: 2, invalid: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := &unreadTransferBody{}
			response := &http.Response{StatusCode: tc.status, ContentLength: tc.length, Header: make(http.Header), Body: body}
			if tc.contentRange != "" {
				response.Header.Set("Content-Range", tc.contentRange)
			}
			err := ValidateDownloadResponse(response, tc.offset, tc.size, tc.total)
			if (err != nil) != tc.invalid || (tc.invalid && !errors.Is(err, ErrInvalidDownloadRange)) {
				t.Fatalf("response validation error = %v, invalid = %v", err, tc.invalid)
			}
			if body.reads != 0 {
				t.Fatal("validation consumed unverified blob bytes")
			}
		})
	}
}

func TestTransferRejectsWrongResumedRangeWithoutReadingOrRetry(t *testing.T) {
	directory := t.TempDir()
	digest := "sha256:" + strings.Repeat("a", 64)
	total := int64(resumeThreshold)
	partial := filepath.Join(directory, digestToPath(digest)+".tmp")
	file, err := os.Create(partial)
	if err != nil {
		t.Fatal(err)
	}
	if err := file.Truncate(3); err != nil {
		t.Fatal(err)
	}
	if _, err := file.WriteAt([]byte("old"), 0); err != nil {
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
	before, err := os.Stat(partial)
	if err != nil {
		t.Fatal(err)
	}
	body := &unreadTransferBody{}
	requests := 0
	client := &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		requests++
		if requests == 1 { // resolve only inspects the successful response headers
			return &http.Response{StatusCode: 200, Body: io.NopCloser(bytes.NewReader(nil)), Header: make(http.Header)}, nil
		}
		if got := req.Header.Get("Range"); got != "bytes=3-" {
			t.Errorf("resume request = %q", got)
		}
		return &http.Response{StatusCode: 206, Body: body, ContentLength: total - 3, Header: http.Header{"Content-Range": []string{fmt.Sprintf("bytes 0-%d/%d", total-4, total)}}}, nil
	})}
	downloader := &downloader{client: client, baseURL: "https://fixture.invalid", destDir: directory, repository: "library/test", progress: newProgressTracker(total, func(int64, int64) {})}
	ctx, cancel := context.WithTimeout(t.Context(), time.Second)
	defer cancel()
	err = downloader.download(ctx, Blob{Digest: digest, Size: total})
	if !errors.Is(err, ErrInvalidDownloadRange) || requests != 2 || body.reads != 0 || !body.closed {
		t.Fatalf("invalid resume: error=%v requests=%d reads=%d closed=%v", err, requests, body.reads, body.closed)
	}
	after, err := os.Stat(partial)
	if err != nil {
		t.Fatal(err)
	}
	contents, err := os.ReadFile(partial)
	if err != nil || string(contents) != "old" || after.Size() != before.Size() || !after.ModTime().Equal(before.ModTime()) || downloader.progress.completed.Load() != 0 {
		t.Fatalf("valid partial state changed: contents=%q size=%d error=%v", contents, after.Size(), err)
	}
}

func TestTransferSeeOtherAndPermanentRedirects(t *testing.T) {
	for _, code := range []int{http.StatusSeeOther, http.StatusPermanentRedirect} {
		t.Run(fmt.Sprint(code), func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path != "/content" {
					http.Redirect(w, r, "/content", code)
					return
				}
				fmt.Fprint(w, "test")
			}))
			defer server.Close()
			blob := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("test"))), Size: 4}
			ctx, cancel := context.WithTimeout(t.Context(), time.Second)
			defer cancel()
			if err := Download(ctx, DownloadOptions{Blobs: []Blob{blob}, BaseURL: server.URL, DestDir: t.TempDir()}); err != nil {
				t.Fatal(err)
			}
		})
	}
}

func TestDownloadBodyRedirectChain(t *testing.T) {
	blob, data := createTestBlob(t, t.TempDir(), 128)
	var requests atomic.Int32
	storage := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" || r.Header.Get("Referer") != "" {
			t.Error("registry or prior storage credentials reached next storage request")
		}
		if r.URL.Path == "/entry" {
			http.Redirect(w, r, "/content", http.StatusTemporaryRedirect)
			return
		}
		w.Write(data)
	}))
	defer storage.Close()
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer registry" {
			t.Error("missing registry token")
		}
		if requests.Add(1) == 1 {
			w.WriteHeader(http.StatusOK) // discovery
			return
		}
		http.Redirect(w, r, storage.URL+"/entry?signature=fixture", http.StatusFound)
	}))
	defer registry.Close()
	dir := t.TempDir()
	if err := Download(t.Context(), DownloadOptions{BaseURL: registry.URL, Token: "registry", DestDir: dir,
		AllowPrivateHosts: true, Blobs: []Blob{blob}}); err != nil {
		t.Fatal(err)
	}
	verifyBlob(t, dir, blob, data)
	if requests.Load() != 2 {
		t.Fatalf("unexpected registry requests: %d", requests.Load())
	}
}

func TestDownloadResumedBodyRefreshesTokenAndKeepsRange(t *testing.T) {
	dir := t.TempDir()
	blob := Blob{Digest: "sha256:" + strings.Repeat("a", 64), Size: resumeThreshold}
	tmp := filepath.Join(dir, digestToPath(blob.Digest)+".tmp")
	if err := os.WriteFile(tmp, []byte("abc"), 0600); err != nil {
		t.Fatal(err)
	}
	var refreshes, hits atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		if r.Header.Get("Range") == "" {
			return // discovery works with the original token
		}
		if r.Header.Get("Authorization") != "Bearer renewed" {
			w.Header().Set("WWW-Authenticate", `Bearer scope="read"`)
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		if r.URL.Path != "/body" {
			http.Redirect(w, r, "/body", http.StatusTemporaryRedirect)
			return
		}
		if r.Header.Get("Range") != "bytes=3-" {
			t.Errorf("unexpected range %s", r.Header.Get("Range"))
		}
		w.Header().Set("Content-Range", fmt.Sprintf("bytes 3-%d/%d", blob.Size-1, blob.Size))
		w.Header().Set("Content-Length", fmt.Sprint(blob.Size-3))
		w.WriteHeader(http.StatusPartialContent)
		fmt.Fprint(w, "def") // interrupted suffix
	}))
	defer server.Close()
	client := checkedClient(server.URL, false)
	defer client.CloseIdleConnections()
	d := &downloader{client: client, baseURL: server.URL, destDir: dir, token: "old", stallTimeout: time.Second,
		getToken: func(_ context.Context, ch AuthChallenge) (string, error) {
			refreshes.Add(1)
			if ch.Scope != "read" {
				t.Errorf("scope = %q", ch.Scope)
			}
			return "renewed", nil
		}}
	n, err := d.downloadOnce(t.Context(), blob)
	got, readErr := os.ReadFile(tmp)
	if !errors.Is(err, io.ErrUnexpectedEOF) || readErr != nil || string(got) != "abcdef" || n != 6 || hits.Load() != 4 || refreshes.Load() != 1 {
		t.Fatalf("partial=%q, read=%v, progress=%d, requests=%d, refreshes=%d, err=%v", got, readErr, n, hits.Load(), refreshes.Load(), err)
	}
}

func TestDownloadRejectsRepeatedTokenChallenge(t *testing.T) {
	blob, _ := createTestBlob(t, t.TempDir(), 32)
	var hits, refreshes atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits.Add(1)
		w.WriteHeader(http.StatusUnauthorized)
	}))
	defer server.Close()
	err := Download(t.Context(), DownloadOptions{Blobs: []Blob{blob}, BaseURL: server.URL, DestDir: t.TempDir(),
		GetToken: func(context.Context, AuthChallenge) (string, error) {
			refreshes.Add(1)
			return "rejected", nil
		}})
	if err == nil || hits.Load() != 2 || refreshes.Load() != 1 {
		t.Fatalf("requests=%d refreshes=%d err=%v", hits.Load(), refreshes.Load(), err)
	}
}

func TestDownloadRenewsExpiredStorageURL(t *testing.T) {
	blob, data := createTestBlob(t, t.TempDir(), 32)
	storage := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" {
			t.Error("sent registry credentials to storage")
		}
		if r.URL.Path == "/expired" {
			w.WriteHeader(http.StatusUnauthorized)
			return
		}
		w.Write(data)
	}))
	defer storage.Close()
	var hits atomic.Int32
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		path := "/fresh"
		if hits.Add(1) == 1 {
			path = "/expired"
		}
		http.Redirect(w, r, storage.URL+path, http.StatusTemporaryRedirect)
	}))
	defer registry.Close()
	dir := t.TempDir()
	err := Download(t.Context(), DownloadOptions{BaseURL: registry.URL, Client: registry.Client(), AllowPrivateHosts: true,
		Blobs: []Blob{blob}, DestDir: dir, Token: "registry", GetToken: func(context.Context, AuthChallenge) (string, error) {
			t.Error("attempted registry authorization for storage")
			return "", errors.New("unexpected token refresh")
		}})
	if err != nil || hits.Load() != 2 {
		t.Fatalf("registry requests=%d err=%v", hits.Load(), err)
	}
	verifyBlob(t, dir, blob, data)
}

func TestDownloadStallDeadlineIncludesResponseHeaders(t *testing.T) {
	for _, discovery := range []bool{true, false} {
		t.Run(fmt.Sprintf("discovery-%v", discovery), func(t *testing.T) {
			var hits atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if hits.Add(1) == 1 && !discovery {
					fmt.Fprint(w, "data")
					return
				}
				<-r.Context().Done()
			}))
			defer server.Close()
			d := &downloader{baseURL: server.URL, destDir: t.TempDir(), client: server.Client(), stallTimeout: 45 * time.Millisecond}
			ctx, cancel := context.WithTimeout(t.Context(), time.Second)
			defer cancel()
			_, err := d.downloadOnce(ctx, Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("data"))), Size: 4})
			if !errors.Is(err, errStalled) || ctx.Err() != nil {
				t.Fatalf("result %v, parent %v", err, ctx.Err())
			}
		})
	}
}

func TestTransferPreservesEmptyAndChunkedDownloads(t *testing.T) {
	for _, data := range [][]byte{nil, []byte("chunked")} {
		t.Run(fmt.Sprintf("size%d", len(data)), func(t *testing.T) {
			digest := fmt.Sprintf("sha256:%x", sha256.Sum256(data))
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				w.WriteHeader(200)
				w.(http.Flusher).Flush() // unknown HTTP Content-Length, known blob size
				_, _ = w.Write(data)
			}))
			defer server.Close()
			directory := t.TempDir()
			if err := Download(t.Context(), DownloadOptions{Blobs: []Blob{{Digest: digest, Size: int64(len(data))}}, BaseURL: server.URL, Client: server.Client(), DestDir: directory}); err != nil {
				t.Fatal(err)
			}
			got, err := os.ReadFile(filepath.Join(directory, digestToPath(digest)))
			if err != nil || !bytes.Equal(got, data) {
				t.Fatalf("chunked contents = %q, error=%v", got, err)
			}
		})
	}
}
