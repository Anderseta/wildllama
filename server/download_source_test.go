package server

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/transfer"
)

func TestBoundedDownloadLayout(t *testing.T) {
	const limit = maxDownloadCheckpoints * maxDownloadPartSize
	for _, total := range []int64{0, 1, 3 << 30, 90 << 30, limit, limit + 1, 1<<63 - 1} {
		size := downloadPartSize(total)
		if size <= 0 || (total > 0 && (total-1)/size >= maxDownloadCheckpoints) {
			t.Fatalf("too many parts for %d with size %d", total, size)
		}
		if total <= limit && size != max(minDownloadPartSize, min(total/numDownloadParts, maxDownloadPartSize)) {
			t.Fatalf("existing checkpoint layout changed for %d", total)
		}
	}
}

func TestDownloadRenewsSharedExpiredSource(t *testing.T) {
	for _, reject := range []bool{false, true} {
		t.Run(fmt.Sprint("reject_", reject), func(t *testing.T) {
			t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "0")
			var resolutions, expired, fresh atomic.Int32
			// Both workers must see the same expired URL before the refresh.
			gate := make(chan struct{})
			cdn := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get("Authorization") != "" {
					t.Error("unexpected registry authorization at storage")
				}
				if r.URL.Path == "/1" {
					if expired.Add(1) == 2 {
						close(gate)
					}
					select {
					case <-gate:
					case <-r.Context().Done():
						return
					}
					w.WriteHeader(403)
					return
				}
				fresh.Add(1)
				if reject {
					w.WriteHeader(http.StatusUnauthorized)
					return
				}
				var start, end int
				if n, err := fmt.Sscanf(r.Header.Get("Range"), "bytes=%d-%d", &start, &end); err != nil || n != 2 || start < 0 || end >= 8 || end < start {
					t.Errorf("bad range %s", r.Header.Get("Range"))
					w.WriteHeader(400)
					return
				}
				w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/8", start, end))
				w.WriteHeader(206)
				fmt.Fprint(w, "abcdefgh"[start:end+1])
			}))
			defer cdn.Close()
			registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get("Authorization") != "Bearer fixture" {
					t.Error("missing registry header")
				}
				http.Redirect(w, r, fmt.Sprintf("%s/%d", cdn.URL, resolutions.Add(1)), 307)
			}))
			defer registry.Close()
			u, _ := url.Parse(registry.URL)
			b := &blobDownload{Total: 8, Name: filepath.Join(t.TempDir(), "weight"), Digest: "sha256:" + strings.Repeat("0", 64)}
			for i := range 2 {
				b.Parts = append(b.Parts, &blobDownloadPart{N: i, Offset: int64(4 * i), Size: 4, blobDownload: b})
			}
			ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
			defer cancel()
			err := b.run(ctx, u, &registryOptions{Insecure: true, Token: "fixture"})
			if expired.Load() != 2 || resolutions.Load() != 2 || fresh.Load() == 0 || fresh.Load() > 2 {
				t.Fatalf("old %d / new %d / resolutions %d, err %v", expired.Load(), fresh.Load(), resolutions.Load(), err)
			}
			if reject {
				if err == nil || errors.Is(err, context.DeadlineExceeded) {
					t.Fatalf("unexpected rejection: %v", err)
				}
				if _, e := os.Stat(b.Name); !os.IsNotExist(e) {
					t.Error("published rejected download")
				}
				return
			}
			data, readErr := os.ReadFile(b.Name)
			if err != nil || readErr != nil || string(data) != "abcdefgh" || b.Completed.Load() != 8 {
				t.Fatalf("download: %v %v %q", err, readErr, data)
			}
		})
	}
}

func TestDownloadCappedParts(t *testing.T) {
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "0")
	for _, mode := range []string{"contiguous", "overrun", "noncontiguous", "one_byte_loop"} {
		t.Run(mode, func(t *testing.T) {
			const data = "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz"
			var calls atomic.Int32
			registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get("Range") == "" {
					w.WriteHeader(200)
					return
				}
				id := calls.Add(1)
				var start, end int
				if n, err := fmt.Sscanf(r.Header.Get("Range"), "bytes=%d-%d", &start, &end); n != 2 || err != nil || end != len(data)-1 {
					t.Error("bad range")
					w.WriteHeader(400)
					return
				}
				if mode == "noncontiguous" && id == 2 {
					start--
				}
				end = min(end, start+9)
				if mode == "one_byte_loop" {
					end = start
				}
				w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, end, len(data)))
				w.WriteHeader(206)
				w.(http.Flusher).Flush()
				fmt.Fprint(w, data[start:end+1])
				if mode == "overrun" && id == 2 {
					fmt.Fprint(w, "!")
				}
			}))
			defer registry.Close()
			u, _ := url.Parse(registry.URL)
			b := &blobDownload{Total: int64(len(data)), Name: filepath.Join(t.TempDir(), "blob"), Digest: "sha256:" + strings.Repeat("0", 64)}
			b.Parts = []*blobDownloadPart{{Size: b.Total, blobDownload: b}}
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			err := b.run(ctx, u, &registryOptions{Insecure: true})
			if mode == "contiguous" {
				got, readErr := os.ReadFile(b.Name)
				if err != nil || calls.Load() != 8 || string(got) != data || readErr != nil || b.Completed.Load() != b.Total {
					t.Fatalf("calls=%d data=%q %v %v", calls.Load(), got, err, readErr)
				}
				return
			}
			if !errors.Is(err, transfer.ErrInvalidDownloadRange) || calls.Load() > 33 {
				t.Fatalf("calls=%d err=%v", calls.Load(), err)
			}
			if mode != "one_byte_loop" && (b.Parts[0].Completed.Load() != 10 || b.Completed.Load() != 10) {
				t.Fatalf("lost good prefix or kept excess: %d", b.Completed.Load())
			}
		})
	}
}
