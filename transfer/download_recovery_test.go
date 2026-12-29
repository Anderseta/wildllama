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
	"testing/synctest"
	"time"
)

type idleBlobReader int

func (count *idleBlobReader) Read(p []byte) (int, error) {
	if *count > 0 {
		*count--
		return 0, nil
	}
	return copy(p, "x"), io.EOF
}

func TestDownloadStopsOnEmptyRegistryReads(t *testing.T) {
	for _, pauses := range []idleBlobReader{1, 1000} {
		ctx, cancel := context.WithCancelCause(t.Context())
		d := &downloader{speeds: &speedTracker{}}
		reader := pauses
		n, err := d.copy(ctx, cancel, io.Discard, &reader, io.Discard, 1)
		cancel(nil)
		if pauses == 1 && (n != 1 || err != nil) || pauses > 1 && (n != 0 || !errors.Is(err, io.ErrNoProgress)) {
			t.Fatalf("pauses=%d, received=%d, error=%v", pauses, n, err)
		}
	}
}

func TestDownloadStallTimeoutRestartsAtLastByte(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const timeout = 40 * time.Millisecond
		d := &downloader{stallTimeout: timeout, speeds: &speedTracker{}}
		ctx, cancel := context.WithCancelCause(t.Context())
		defer cancel(nil)
		reader, writer := io.Pipe()
		defer reader.Close()
		go func() {
			defer writer.Close()
			time.Sleep(timeout / 2)
			_, _ = writer.Write([]byte("a"))
			<-ctx.Done()
		}()
		start := time.Now()
		n, err := d.copy(ctx, cancel, io.Discard, reader, io.Discard, 2)
		if elapsed := time.Since(start); !errors.Is(err, errStalled) || n != 1 || elapsed != timeout+timeout/2 {
			t.Fatalf("received=%d, elapsed=%v, error=%v", n, elapsed, err)
		}
	})
}

func TestDownloadPreservesConcurrentWritesDuringResume(t *testing.T) {
	for _, tc := range []struct {
		name, body string
		offset     int64
	}{
		{"range", "def", 3},
		{"ignored", "abcdef", 0},
		{"interrupted replay", "ab", 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			blob := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("abcdef"))), Size: 6}
			d := &downloader{destDir: t.TempDir(), stallTimeout: time.Second}
			dest := filepath.Join(d.destDir, digestToPath(blob.Digest))
			tmp := dest + ".tmp"
			if err := os.WriteFile(tmp, []byte("abc"), 0600); err != nil {
				t.Fatal(err)
			}
			d.progress = newProgressTracker(blob.Size, func(done, _ int64) {
				if done > 0 && done <= 3 {
					f, err := os.OpenFile(tmp, os.O_APPEND|os.O_WRONLY, 0)
					if err != nil {
						t.Fatal(err)
					}
					defer f.Close()
					if _, err := f.WriteString("x"); err != nil {
						t.Fatal(err)
					}
				}
			})
			ctx, cancel := context.WithCancelCause(t.Context())
			defer cancel(nil)
			n, err := d.save(ctx, cancel, blob, bytes.NewBufferString(tc.body), 3, tc.offset, partialInfoForTest(t, tmp))
			got, readErr := os.ReadFile(tmp)
			if !errors.Is(err, errPartialChanged) || readErr != nil || string(got) != "abcx" || d.progress.completed.Load() != n {
				t.Fatalf("partial=%q read=%v progress=%d n=%d err=%v", got, readErr, d.progress.completed.Load(), n, err)
			}
		})
	}
}

func TestCompletePartialRequiresOriginalFile(t *testing.T) {
	dir := t.TempDir()
	blob, data := createTestBlob(t, dir, 256)
	path := filepath.Join(dir, digestToPath(blob.Digest))
	before, err := snapshotDownloadPartial(path)
	if err != nil {
		t.Fatal(err)
	}
	if err = os.Rename(path, path+".old"); err != nil {
		t.Fatal(err)
	}
	if err = os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	if err = os.Chtimes(path, before.ModTime(), before.ModTime()); err != nil {
		t.Fatal(err)
	}
	if _, err = verifyCompletePartial(t.Context(), path, blob, before); !errors.Is(err, errPartialChanged) {
		t.Fatalf("verified a replacement using a stale snapshot: %v", err)
	}
}

func TestDownloadPreservesTailBetweenWrites(t *testing.T) {
	for _, tc := range []struct {
		name, prefix, want string
		truncate           bool
	}{
		{"fresh", "", "dx", false},
		{"resume", "abc", "abcdx", false},
		{"truncate", "abc", "ab", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			prefix := tc.prefix
			blob := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte(prefix+"def"))), Size: int64(len(prefix) + 3)}
			d := &downloader{destDir: t.TempDir(), stallTimeout: time.Second}
			dest := filepath.Join(d.destDir, digestToPath(blob.Digest))
			tmp := dest + ".tmp"
			var before os.FileInfo
			if prefix != "" {
				if err := os.WriteFile(tmp, []byte(prefix), 0600); err != nil {
					t.Fatal(err)
				}
				before = partialInfoForTest(t, tmp)
			}
			offset := int64(len(prefix))
			d.progress = newProgressTracker(blob.Size, func(done, _ int64) {
				if done == offset+1 {
					if tc.truncate {
						if err := os.Truncate(tmp, 2); err != nil {
							t.Fatal(err)
						}
						return
					}
					f, err := os.OpenFile(tmp, os.O_APPEND|os.O_WRONLY, 0)
					if err != nil {
						t.Fatal(err)
					}
					defer f.Close()
					if _, err := f.WriteString("x"); err != nil {
						t.Fatal(err)
					}
				}
			})
			ctx, cancel := context.WithCancelCause(t.Context())
			defer cancel(nil)
			body := io.MultiReader(bytes.NewBufferString("d"), bytes.NewBufferString("ef"))
			n, err := d.save(ctx, cancel, blob, body, offset, offset, before)
			got, readErr := os.ReadFile(tmp)
			if !errors.Is(err, errPartialChanged) || readErr != nil || string(got) != tc.want || n != offset+1 {
				t.Fatalf("partial=%q read=%v n=%d err=%v", got, readErr, n, err)
			}
			if _, err := os.Stat(dest); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("unexpected publication: %v", err)
			}
		})
	}
}

func TestDownloadCancellationDuringReservationKeepsPartial(t *testing.T) {
	blob := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("abc"))), Size: 3}
	ctx, cancel := context.WithCancelCause(t.Context())
	defer cancel(nil)
	d := &downloader{destDir: t.TempDir(), reserveSpace: func(context.Context, string, int64) (DiskReservation, error) {
		cancel(context.Canceled)
		return nil, nil
	}}
	tmp := filepath.Join(d.destDir, digestToPath(blob.Digest)) + ".tmp"
	if err := os.WriteFile(tmp, []byte("ab"), 0600); err != nil {
		t.Fatal(err)
	}
	n, err := d.save(ctx, cancel, blob, bytes.NewBufferString("abc"), 0, 0, partialInfoForTest(t, tmp))
	got, readErr := os.ReadFile(tmp)
	if !errors.Is(err, context.Canceled) || readErr != nil || string(got) != "ab" || n != 0 {
		t.Fatalf("partial=%q read=%v n=%d err=%v", got, readErr, n, err)
	}
}

func TestDownloadPreservesFileCreatedDuringFailedReservation(t *testing.T) {
	dir := t.TempDir()
	blob := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("abc"))), Size: 3}
	tmp := filepath.Join(dir, digestToPath(blob.Digest)) + ".tmp"
	client := &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: http.StatusOK, ContentLength: 3, Body: io.NopCloser(bytes.NewBufferString("abc"))}, nil
	})}
	attempts := 0
	denied := errors.New("transient reservation failure")
	err := Download(t.Context(), DownloadOptions{DestDir: dir, BaseURL: "https://fixture.invalid", Client: client,
		Blobs: []Blob{blob}, ReserveSpace: func(context.Context, string, int64) (DiskReservation, error) {
			attempts++
			if attempts == 1 {
				if err := os.WriteFile(tmp, []byte("xy"), 0600); err != nil {
					return nil, err
				}
				return nil, denied
			}
			return nil, nil
		}})
	got, readErr := os.ReadFile(tmp)
	if !errors.Is(err, errPartialChanged) || !errors.Is(err, denied) || readErr != nil || string(got) != "xy" || attempts != 1 {
		t.Fatalf("partial=%q read=%v attempts=%d err=%v", got, readErr, attempts, err)
	}
}

type replacingDownloadBody struct {
	io.Reader
	replace func()
}

func (b replacingDownloadBody) Close() error { b.replace(); return nil }

type replacingReservation struct{ replace func() }

func (replacingReservation) Check() error  { return nil }
func (replacingReservation) Written(int64) {}
func (r replacingReservation) Close()      { r.replace() }

func TestDownloadPreservesReplacementDuringClose(t *testing.T) {
	for _, stage := range []string{"response", "reservation"} {
		for _, size := range []int64{6, resumeThreshold} {
			t.Run(fmt.Sprintf("%s/%d", stage, size), func(t *testing.T) {
				dir := t.TempDir()
				blob := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("abcdef"))), Size: size}
				tmp := filepath.Join(dir, digestToPath(blob.Digest)) + ".tmp"
				replace := func() {
					if err := os.Rename(tmp, tmp+".previous"); err != nil {
						t.Error(err)
						return
					}
					if err := os.WriteFile(tmp, []byte("xy"), 0600); err != nil {
						t.Error(err)
					}
				}
				var calls atomic.Int32
				client := &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
					if calls.Add(1) > 1 {
						return nil, context.Canceled
					}
					var body io.ReadCloser = io.NopCloser(bytes.NewBufferString("ab"))
					if stage == "response" {
						body = replacingDownloadBody{body, replace}
					}
					return &http.Response{StatusCode: http.StatusOK, ContentLength: -1, Body: body}, nil
				})}
				opts := DownloadOptions{DestDir: dir, BaseURL: "https://fixture.invalid", Client: client, Blobs: []Blob{blob}}
				if stage == "reservation" {
					opts.ReserveSpace = func(context.Context, string, int64) (DiskReservation, error) {
						return replacingReservation{replace}, nil
					}
				}
				err := Download(t.Context(), opts)
				got, readErr := os.ReadFile(tmp)
				if !errors.Is(err, errPartialChanged) || !errors.Is(err, io.ErrUnexpectedEOF) || readErr != nil || string(got) != "xy" || calls.Load() != 1 {
					t.Fatalf("replacement=%q read=%v requests=%d err=%v", got, readErr, calls.Load(), err)
				}
			})
		}
	}
}

func TestDownloadPreservesReplacementDuringRollback(t *testing.T) {
	for _, size := range []int64{6, resumeThreshold} {
		t.Run(fmt.Sprint(size), func(t *testing.T) {
			dir := t.TempDir()
			blob := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("abcdef"))), Size: size}
			tmp := filepath.Join(dir, digestToPath(blob.Digest)) + ".tmp"
			var requests atomic.Int32
			client := &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
				if requests.Add(1) > 1 {
					return nil, context.Canceled
				}
				return &http.Response{StatusCode: http.StatusOK, ContentLength: -1, Body: io.NopCloser(bytes.NewBufferString("ab"))}, nil
			})}
			var last int64
			err := Download(t.Context(), DownloadOptions{DestDir: dir, BaseURL: "https://fixture.invalid", Client: client,
				Blobs: []Blob{blob}, Progress: func(done, _ int64) {
					if last > 0 && done == 0 {
						if err := os.Rename(tmp, tmp+".previous"); err != nil {
							t.Error(err)
						}
						if err := os.WriteFile(tmp, []byte("xy"), 0600); err != nil {
							t.Error(err)
						}
					}
					last = done
				}})
			got, readErr := os.ReadFile(tmp)
			if !errors.Is(err, errPartialChanged) || readErr != nil || string(got) != "xy" || requests.Load() != 1 || last != 0 {
				t.Fatalf("replacement=%q read=%v requests=%d progress=%d err=%v", got, readErr, requests.Load(), last, err)
			}
		})
	}
}

func TestForceDownloadPreservesDestinationUntilDigestVerified(t *testing.T) {
	for _, format := range []string{"sha256:%x", "sha256:%X", "sha256-%x", "sha256-%X"} {
		t.Run(format, func(t *testing.T) {
			testForceDownloadReplacement(t, fmt.Sprintf(format, sha256.Sum256([]byte("new"))))
		})
	}
}

func testForceDownloadReplacement(t *testing.T, digest string) {
	dir := t.TempDir()
	blob := Blob{Digest: digest, Size: 3}
	dest := filepath.Join(dir, digestToPath(blob.Digest))
	if err := os.WriteFile(dest, []byte("old"), 0600); err != nil {
		t.Fatal(err)
	}
	for _, replacement := range []string{"bad", "new"} {
		var preflight, progress int64
		opts := DownloadOptions{
			Blobs: []Blob{blob}, DestDir: dir, BaseURL: "https://fixture.invalid", ForceDownload: true,
			CheckSpace:     func(_ context.Context, _ string, n int64) error { preflight = n; return nil },
			PermanentError: func(error) bool { return true },
			Progress: func(n, total int64) {
				progress = n
				if data, err := os.ReadFile(dest); err != nil || string(data) != "old" {
					t.Errorf("destination changed during transfer: %q, %v", data, err)
				}
			},
			Client: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
				return &http.Response{StatusCode: http.StatusOK, ContentLength: blob.Size, Body: io.NopCloser(bytes.NewBufferString(replacement))}, nil
			})},
		}
		err := Download(t.Context(), opts)
		got, readErr := os.ReadFile(dest)
		if preflight != blob.Size || readErr != nil {
			t.Fatalf("preflight=%d, read error=%v", preflight, readErr)
		}
		if replacement == "bad" {
			if err == nil || string(got) != "old" || progress != 0 {
				t.Fatalf("bad replacement: dest=%q, progress=%d, err=%v", got, progress, err)
			}
		} else if err != nil || string(got) != "new" || progress != blob.Size {
			t.Fatalf("good replacement: dest=%q, progress=%d, err=%v", got, progress, err)
		}
	}
}

func TestRecoverCompleteSmallBlobOffline(t *testing.T) {
	data := []byte("small tensor")
	for _, format := range []string{"sha256:%x", "sha256:%X", "sha256-%x", "sha256-%X"} {
		t.Run(format, func(t *testing.T) {
			testRecoverCompleteSmallBlob(t, fmt.Sprintf(format, sha256.Sum256(data)), data)
		})
	}
}

func testRecoverCompleteSmallBlob(t *testing.T, digest string, data []byte) {
	dir := t.TempDir()
	blob := Blob{Digest: digest, Size: int64(len(data))}
	dest := filepath.Join(dir, digestToPath(blob.Digest))
	if err := os.WriteFile(dest+".tmp", data, 0600); err != nil {
		t.Fatal(err)
	}
	var progress int64
	err := Download(t.Context(), DownloadOptions{
		Blobs: []Blob{blob}, DestDir: dir, BaseURL: "https://fixture.invalid",
		CheckSpace: func(context.Context, string, int64) error { return errors.New("no room for another copy") },
		Client: &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
			t.Error("complete partial should require no network")
			return nil, context.Canceled
		})},
		Progress: func(done, total int64) { progress = done },
	})
	if err != nil || progress != blob.Size {
		t.Fatalf("offline recovery: progress=%d err=%v", progress, err)
	}
	got, err := os.ReadFile(dest)
	if err != nil || !bytes.Equal(got, data) {
		t.Fatalf("recovered blob = %q: %v", got, err)
	}
}

func TestIgnoredRangePreservesPartialOnInterruptedBody(t *testing.T) {
	for _, wire := range []string{"ab", "abcdef"} {
		t.Run(wire, func(t *testing.T) {
			blob := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("fixture"))), Size: resumeThreshold}
			dir := t.TempDir()
			tmp := filepath.Join(dir, digestToPath(blob.Digest)+".tmp")
			if err := os.WriteFile(tmp, []byte("abcd"), 0600); err != nil {
				t.Fatal(err)
			}
			var reserved int64
			d := &downloader{destDir: dir, baseURL: "https://fixture.invalid", progress: newProgressTracker(blob.Size, nil),
				stallTimeout: time.Second, speeds: &speedTracker{},
				reserveSpace: func(_ context.Context, _ string, n int64) (DiskReservation, error) {
					reserved = n
					return nil, nil
				},
				client: &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
					return &http.Response{StatusCode: http.StatusOK, ContentLength: -1, Body: io.NopCloser(bytes.NewBufferString(wire))}, nil
				})},
			}
			n, err := d.downloadOnce(t.Context(), blob)
			if !errors.Is(err, io.ErrUnexpectedEOF) || d.progress.completed.Load() != n {
				t.Fatalf("interrupted response: n=%d err=%v", n, err)
			}
			got, err := os.ReadFile(tmp)
			if err != nil || string(got) != "abcdef"[:max(4, len(wire))] || reserved != blob.Size-4 {
				t.Fatalf("partial = %q (reserved %d): %v", got, reserved, err)
			}
		})
	}
}

func partialInfoForTest(t *testing.T, path string) os.FileInfo {
	t.Helper()
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	return info
}

func TestIgnoredRangeHashesRetainedBytes(t *testing.T) {
	for _, prefix := range []string{"abc", "bad"} {
		t.Run(prefix, func(t *testing.T) {
			d := &downloader{destDir: t.TempDir(), stallTimeout: time.Second, progress: newProgressTracker(6, nil)}
			blob := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("abcdef"))), Size: 6}
			dest := filepath.Join(d.destDir, digestToPath(blob.Digest))
			if err := os.WriteFile(dest+".tmp", []byte(prefix), 0600); err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithCancelCause(t.Context())
			defer cancel(nil)
			n, err := d.save(ctx, cancel, blob, bytes.NewBufferString("abcdef"), 3, 0, partialInfoForTest(t, dest+".tmp"))
			if n != 6 || d.progress.completed.Load() != 6 {
				t.Fatalf("counted replayed bytes twice: %d/%d", n, d.progress.completed.Load())
			}
			got, readErr := os.ReadFile(dest)
			if prefix == "bad" {
				if err == nil || !errors.Is(readErr, os.ErrNotExist) {
					t.Fatalf("published a corrupt prefix: %q, %v", got, err)
				}
			} else if err != nil || readErr != nil || string(got) != "abcdef" {
				t.Fatalf("resumed content = %q: %v, %v", got, err, readErr)
			}
		})
	}
}

func TestRangeResumeRejectsChangedPartialLength(t *testing.T) {
	d := &downloader{destDir: t.TempDir(), stallTimeout: time.Second, progress: newProgressTracker(6, nil)}
	blob := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("abcdef"))), Size: 6}
	dest := filepath.Join(d.destDir, digestToPath(blob.Digest))
	if err := os.WriteFile(dest+".tmp", []byte("abc-extension"), 0600); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancelCause(t.Context())
	defer cancel(nil)
	if _, err := d.save(ctx, cancel, blob, bytes.NewBufferString("def"), 3, 3, partialInfoForTest(t, dest+".tmp")); err == nil {
		t.Fatal("published bytes beyond the verified range")
	}
	if _, err := os.Stat(dest); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("unexpected destination: %v", err)
	}
}

func TestDownloadPreservesReplacedPartialDuringDiscovery(t *testing.T) {
	for _, tc := range []struct {
		name   string
		resume bool
		status int
	}{
		{"new", false, http.StatusOK},
		{"resume", true, http.StatusOK},
		{"failed discovery", false, http.StatusServiceUnavailable},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			blob := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("abcdef"))), Size: 6}
			dest := filepath.Join(dir, digestToPath(blob.Digest))
			tmp := dest + ".tmp"
			if tc.resume {
				blob.Size = resumeThreshold
				if err := os.WriteFile(tmp, []byte("old"), 0600); err != nil {
					t.Fatal(err)
				}
			}
			var calls atomic.Int32
			client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if calls.Add(1) == 1 {
					if tc.resume {
						if err := os.Rename(tmp, tmp+".previous"); err != nil {
							return nil, err
						}
					}
					if err := os.WriteFile(tmp, []byte("new"), 0600); err != nil {
						return nil, err
					}
				}
				return &http.Response{StatusCode: tc.status, ContentLength: -1, Body: io.NopCloser(bytes.NewBufferString("abcdef"))}, nil
			})}
			err := Download(t.Context(), DownloadOptions{BaseURL: "https://fixture.invalid", DestDir: dir, Client: client, Blobs: []Blob{blob}})
			got, readErr := os.ReadFile(tmp)
			if !errors.Is(err, errPartialChanged) || readErr != nil || string(got) != "new" || calls.Load() > 2 {
				t.Fatalf("replacement=%q read=%v requests=%d err=%v", got, readErr, calls.Load(), err)
			}
			if _, err := os.Stat(dest); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("unexpected destination: %v", err)
			}
		})
	}
}

func TestDownloadRejectsUnhashedTailBeforePublication(t *testing.T) {
	d := &downloader{destDir: t.TempDir(), stallTimeout: time.Second}
	blob := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("abc"))), Size: 3}
	dest := filepath.Join(d.destDir, digestToPath(blob.Digest))
	d.progress = newProgressTracker(3, func(completed, total int64) {
		if completed == total {
			if err := os.Truncate(dest+".tmp", 4); err != nil {
				t.Errorf("extend partial: %v", err)
			}
		}
	})
	ctx, cancel := context.WithCancelCause(t.Context())
	defer cancel(nil)
	if _, err := d.save(ctx, cancel, blob, bytes.NewBufferString("abc"), 0, 0, nil); err == nil {
		t.Fatal("published a file containing unverified bytes")
	}
	if _, err := os.Stat(dest); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("unexpected destination: %v", err)
	}
}

func TestDownloadPlanCoalescesPhysicalAliases(t *testing.T) {
	a := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("abc"))), Size: 3}
	b := Blob{Digest: digestToPath(a.Digest), Size: 3, From: "previous"}
	list, total, err := planBlobs(t.Context(), []Blob{a, b})
	if err != nil || total != 3 || len(list) != 1 || list[0].Digest != a.Digest || list[0].From != b.From {
		t.Fatalf("aliased blobs=%v total=%d error=%v", list, total, err)
	}
	b.Size = 4
	if _, _, err := planBlobs(t.Context(), []Blob{a, b}); err == nil {
		t.Fatal("conflicting sizes for the same physical blob")
	}
}

func TestDownloadProgressCannotPublishStaleCompletion(t *testing.T) {
	started, release, finished := make(chan struct{}), make(chan struct{}), make(chan struct{})
	var last atomic.Int64
	tracker := newProgressTracker(2, func(done, _ int64) {
		if done == 1 {
			close(started)
			<-release
		}
		last.Store(done)
	})
	go func() {
		tracker.add(1)
		close(finished)
	}()
	<-started
	second := make(chan struct{})
	go func() {
		tracker.add(1)
		close(second)
	}()
	select {
	case <-second:
	case <-time.After(time.Second):
		t.Error("a slow callback blocked the second transfer worker")
	}
	close(release)
	<-finished
	<-second
	if last.Load() != 2 {
		t.Fatal("an older callback replaced the final progress update")
	}
}

func TestDownloadCancellationAfterCacheHit(t *testing.T) {
	blob := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("abc"))), Size: 3}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, digestToPath(blob.Digest)), []byte("abc"), 0600); err != nil {
		t.Fatal(err)
	}
	err := Download(ctx, DownloadOptions{DestDir: dir, Blobs: []Blob{blob}, Progress: func(_, _ int64) { cancel() }})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected cancellation after callback, got %v", err)
	}
}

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
		if hits.Add(1) == 1 {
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
	if hits.Load() != 1 {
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
	if hits.Load() != 1 || err != nil || string(data) != "abcdef" {
		t.Fatalf("published %q requests=%d err=%v", data, hits.Load(), err)
	}
}

func TestFailedTransferDoesNotRollBackAnotherWritersBytes(t *testing.T) {
	for _, wire := range []string{"ab", "abcdefg"} {
		t.Run(wire, func(t *testing.T) {
			d := &downloader{destDir: t.TempDir(), stallTimeout: time.Second}
			blob := Blob{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256([]byte("abcdef"))), Size: 6}
			tmp := filepath.Join(d.destDir, digestToPath(blob.Digest)) + ".tmp"
			d.progress = newProgressTracker(blob.Size, func(n, _ int64) {
				if n > 0 {
					if err := os.Truncate(tmp, 9); err != nil {
						t.Errorf("extend partial: %v", err)
					}
				}
			})
			ctx, cancel := context.WithCancelCause(t.Context())
			defer cancel(nil)
			_, err := d.save(ctx, cancel, blob, bytes.NewBufferString(wire), 0, 0, nil)
			if !errors.Is(err, errPartialChanged) {
				t.Fatalf("unprotected rollback: %v", err)
			}
			if info, err := os.Stat(tmp); err != nil || info.Size() != 9 {
				t.Fatalf("partial altered: %v, %v", info, err)
			}
		})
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
			n, err := d.save(ctx, cancel, blob, bytes.NewReader([]byte(tc.wire)), 0, 0, nil)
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
				n, err = d.save(ctx, cancel, blob, bytes.NewReader([]byte("cdef")), 2, 2, partialInfoForTest(t, target+".tmp"))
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
			n, err := d.save(ctx, cancel, b, body, 3, 3, partialInfoForTest(t, tmp))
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
	if files.Load() != 1 || end != blob.Size {
		t.Fatalf("direct requests=%d progress=%d", files.Load(), end)
	}
	end = 0
	if err := Download(ctx, opts); err != nil || end != blob.Size || files.Load() != 1 {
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
