package transfer

import (
	"context"
	"crypto/sha256"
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
)

func TestUploadUsesMountSourceFromDuplicate(t *testing.T) {
	for _, mode := range []string{"mounted", "mismatched receipt", "fallback"} {
		t.Run(mode, func(t *testing.T) {
			dir := t.TempDir()
			blob, _ := createTestBlob(t, dir, 32)
			source := blob
			source.From = "registry.example/library/base:v1"
			if mode != "fallback" {
				dir = t.TempDir() // Mounting must work without a local copy.
			}
			var mounts, patches, commits atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.Method {
				case http.MethodHead:
					w.WriteHeader(http.StatusNotFound)
				case http.MethodPost:
					mounts.Add(1)
					q := r.URL.Query()
					if q.Get("digest") != blob.Digest || q.Get("mount") != blob.Digest || q.Get("from") != "library/base" {
						t.Errorf("mount query = %v", q)
					}
					if mode == "fallback" {
						w.Header().Set("Location", "/session")
						w.WriteHeader(http.StatusAccepted)
						return
					}
					digest := blob.Digest
					if mode == "mismatched receipt" {
						digest = "sha256:" + strings.Repeat("a", 64)
					}
					w.Header().Set("Docker-Content-Digest", digest)
					w.WriteHeader(http.StatusCreated)
				case http.MethodPatch:
					patches.Add(1)
					io.Copy(io.Discard, r.Body)
					w.Header().Set("Location", "/session")
					w.WriteHeader(http.StatusAccepted)
				case http.MethodPut:
					commits.Add(1)
					w.WriteHeader(http.StatusCreated)
				}
			}))
			defer srv.Close()
			var last int64
			err := Upload(t.Context(), UploadOptions{SrcDir: dir, BaseURL: srv.URL, Client: srv.Client(),
				Blobs: []Blob{blob, source}, Progress: func(done, total int64) {
					if total != blob.Size || done > total {
						t.Errorf("progress=%d/%d", done, total)
					}
					last = done
				}})
			var wantBodies int32
			if mode == "fallback" {
				wantBodies = 1
			}
			if mounts.Load() != 1 || patches.Load() != wantBodies || commits.Load() != wantBodies {
				t.Fatalf("mounts=%d patches=%d commits=%d", mounts.Load(), patches.Load(), commits.Load())
			}
			if mode == "mismatched receipt" {
				if !errors.Is(err, errUploadReceipt) || last != 0 {
					t.Fatalf("progress=%d err=%v", last, err)
				}
			} else if err != nil || last != blob.Size {
				t.Fatalf("progress=%d err=%v", last, err)
			}
		})
	}
}

func TestUploadManifestRequiresDestinationBeforeBlobs(t *testing.T) {
	blob, _ := createTestBlob(t, t.TempDir(), 8)
	for _, missing := range []string{"repository", "reference", "media type"} {
		t.Run(missing, func(t *testing.T) {
			var hits atomic.Int32
			registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				hits.Add(1)
				w.WriteHeader(http.StatusOK)
			}))
			defer registry.Close()
			opts := UploadOptions{BaseURL: registry.URL, Repository: "library/tiny", Blobs: []Blob{blob},
				Manifest: []byte("{}"), ManifestRef: "latest", ManifestMediaType: "application/json"}
			switch missing {
			case "repository":
				opts.Repository = ""
			case "reference":
				opts.ManifestRef = ""
			case "media type":
				opts.ManifestMediaType = ""
			}
			if err := Upload(t.Context(), opts); err == nil || hits.Load() != 0 {
				t.Fatalf("missing %s: err=%v requests=%d", missing, err, hits.Load())
			}
		})
	}
}

func TestUploadManifestReceipt(t *testing.T) {
	for _, mode := range []string{"matching", "conflicting digest", "redirect to GET"} {
		t.Run(mode, func(t *testing.T) {
			registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodPut {
					t.Errorf("manifest request followed as %s", r.Method)
					return
				}
				body, err := io.ReadAll(r.Body)
				if err != nil {
					t.Error(err)
				}
				if mode == "redirect to GET" {
					http.Redirect(w, r, "/landing", http.StatusSeeOther)
					return
				}
				w.Header().Set("Docker-Content-Digest", fmt.Sprintf("sha256:%x", sha256.Sum256(body)))
				if mode == "conflicting digest" {
					w.Header().Add("Docker-Content-Digest", "sha256:"+strings.Repeat("a", 64))
				}
				w.WriteHeader(http.StatusCreated)
			}))
			defer registry.Close()
			err := Upload(t.Context(), UploadOptions{BaseURL: registry.URL, Client: registry.Client(), Repository: "library/tiny",
				Manifest: []byte("{ \"schemaVersion\": 2 }\n"), ManifestRef: "latest", ManifestMediaType: "application/json"})
			if (err == nil) != (mode == "matching") {
				t.Fatalf("%s: err=%v", mode, err)
			}
		})
	}
}

func TestPartReleasesConnectionBeforeFollowup(t *testing.T) {
	for _, status := range []int{http.StatusUnauthorized, http.StatusTemporaryRedirect, http.StatusPermanentRedirect} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			client := &http.Client{
				Transport:     &http.Transport{MaxConnsPerHost: 1},
				CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
			}
			defer client.CloseIdleConnections()
			var stores atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				io.Copy(io.Discard, r.Body)
				if r.URL.Path == "/session" {
					w.Header().Set("Docker-Upload-Location", "/next")
					w.Header().Set("Location", "/store")
					http.Error(w, "body occupies this connection until closed", status)
					return
				}
				if r.URL.Path == "/store" {
					w.Header().Set("Location", "/storage")
					w.WriteHeader(http.StatusPermanentRedirect)
					return
				}
				if r.URL.Path == "/storage" && r.Method == http.MethodPut {
					stores.Add(1)
				}
				w.WriteHeader(http.StatusOK)
			}))
			defer srv.Close()
			dir := t.TempDir()
			blob, _ := createTestBlob(t, dir, 32)
			f, err := os.Open(filepath.Join(dir, digestToPath(blob.Digest)))
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			u := &uploader{baseURL: srv.URL, client: client, allowPrivate: true, getToken: func(ctx context.Context, _ AuthChallenge) (string, error) {
				req, _ := http.NewRequestWithContext(ctx, http.MethodGet, srv.URL+"/token", nil)
				resp, err := client.Do(req)
				if err != nil {
					return "", err
				}
				resp.Body.Close()
				return "renewed", nil
			}}
			ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
			defer cancel()
			session, _ := url.Parse(srv.URL + "/session")
			next, sum, n, err := u.uploadOnePart(ctx, session, &uploadPart{size: blob.Size}, f, true)
			if status == http.StatusUnauthorized {
				if !errors.Is(err, errUploadTokenRefreshed) {
					t.Fatalf("token renewal failed: %v", err)
				}
			} else if err != nil || n != blob.Size || len(sum) == 0 || next == nil || next.Path != "/next" || stores.Load() != 1 {
				t.Fatalf("next=%v bytes=%d hash=%x stores=%d err=%v", next, n, sum, stores.Load(), err)
			}
		})
	}
}

func TestPartRejectsEarlySuccessAndStopsReading(t *testing.T) {
	for _, operation := range []string{"patch", "cdn", "direct"} {
		t.Run(operation, func(t *testing.T) {
			var requestBody io.ReadCloser
			client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				// An HTTP transport may still hold the body after it returns a response.
				requestBody = r.Body
				if _, err := io.ReadFull(requestBody, make([]byte, 1)); err != nil {
					t.Fatal(err)
				}
				return &http.Response{StatusCode: http.StatusCreated, Header: http.Header{"Location": {"/next"}},
					Body: http.NoBody, Request: r}, nil
			})}
			dir := t.TempDir()
			blob, _ := createTestBlob(t, dir, 32)
			f, err := os.Open(filepath.Join(dir, digestToPath(blob.Digest)))
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			u := &uploader{baseURL: "https://registry.example", client: client}
			session, _ := url.Parse(u.baseURL + "/session")
			part := &uploadPart{size: blob.Size}
			switch operation {
			case "patch":
				_, _, _, err = u.uploadOnePart(t.Context(), session, part, f, false)
			case "cdn":
				_, _, err = u.putPartToCDN(t.Context(), session, part, f)
			case "direct":
				_, err = u.streamPutBody(t.Context(), uploadEndpoint{directUploadURL: session.String()}, f, blob)
			}
			if err == nil {
				t.Fatal("accepted a short upload")
			}
			if n, err := requestBody.Read(make([]byte, 1)); n != 0 || !errors.Is(err, io.ErrClosedPipe) {
				t.Fatalf("late read consumed %d bytes: %v", n, err)
			}
		})
	}
}

func TestUploadPartRedirectKeepsSessionUntilFinalReceipt(t *testing.T) {
	for _, wrong := range []bool{false, true} {
		dir := t.TempDir()
		blob, _ := createTestBlob(t, dir, 32)
		var stored, commits atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			io.Copy(io.Discard, r.Body)
			switch r.Method {
			case http.MethodHead:
				w.WriteHeader(http.StatusNotFound)
			case http.MethodPost:
				w.Header().Set("Location", "/session?part=1")
				w.WriteHeader(http.StatusAccepted)
			case http.MethodPatch:
				w.Header().Set("Location", "/storage")
				w.WriteHeader(http.StatusTemporaryRedirect)
			case http.MethodPut:
				if r.URL.Path == "/storage" && !r.URL.Query().Has("digest") {
					stored.Add(1)
				} else if r.URL.Path == "/session" && r.URL.Query().Get("part") == "1" && r.URL.Query().Get("digest") == blob.Digest {
					commits.Add(1)
					digest := blob.Digest
					if wrong {
						digest = "sha256:" + strings.Repeat("c", 64)
					}
					w.Header().Set("Docker-Content-Digest", digest)
				} else {
					t.Errorf("unexpected PUT %s", r.URL)
				}
				w.WriteHeader(http.StatusCreated)
			}
		}))
		ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
		err := Upload(ctx, UploadOptions{BaseURL: srv.URL, SrcDir: dir, Blobs: []Blob{blob}, AllowPrivateHosts: true})
		cancel()
		srv.Close()
		if stored.Load() != 1 || commits.Load() != 1 || wrong && !errors.Is(err, errUploadReceipt) || !wrong && err != nil {
			t.Fatalf("wrong=%t stored=%d commits=%d err=%v", wrong, stored.Load(), commits.Load(), err)
		}
	}
}

func TestUploadRequiresFullAcknowledgement(t *testing.T) {
	for _, tc := range []struct {
		name    string
		head    bool
		status  int
		receipt string
		wantErr bool
	}{
		{"partial HEAD reported as OK", true, http.StatusOK, "bytes 0-15/32", true},
		{"partial PATCH", false, http.StatusPartialContent, "", true},
		{"short range", false, http.StatusAccepted, "0-10", true},
		{"valid registry range", false, http.StatusAccepted, "0-15", false},
		{"valid byte range", false, http.StatusAccepted, "bytes=0-15", false},
		{"no optional range", false, http.StatusAccepted, "", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			blob, _ := createTestBlob(t, dir, 16)
			var parts, commits atomic.Int32
			var last atomic.Int64
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				io.Copy(io.Discard, r.Body)
				switch r.Method {
				case http.MethodHead:
					if tc.head {
						w.Header().Set("Content-Range", tc.receipt)
						w.Header().Set("Content-Length", "16")
						w.WriteHeader(tc.status)
					} else {
						w.WriteHeader(http.StatusNotFound)
					}
				case http.MethodPost:
					w.Header().Set("Location", "/session")
					w.WriteHeader(http.StatusAccepted)
				case http.MethodPatch:
					parts.Add(1)
					w.Header().Set("Location", "/next")
					if tc.receipt != "" {
						w.Header().Set("Range", tc.receipt)
					}
					w.WriteHeader(tc.status)
				case http.MethodPut:
					commits.Add(1)
					w.WriteHeader(http.StatusCreated)
				}
			}))
			defer srv.Close()
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			err := Upload(ctx, UploadOptions{BaseURL: srv.URL, SrcDir: dir, Blobs: []Blob{blob}, AllowPrivateHosts: true,
				Progress: func(n, _ int64) { last.Store(n) }})
			if tc.wantErr {
				if !errors.Is(err, errUploadReceipt) || commits.Load() != 0 || parts.Load() > 1 || last.Load() != 0 {
					t.Fatalf("incorrect receipt: parts=%d commits=%d progress=%d err=%v", parts.Load(), commits.Load(), last.Load(), err)
				}
			} else if err != nil || commits.Load() != 1 || parts.Load() != 1 || last.Load() != 16 {
				t.Fatalf("valid receipt: parts=%d commits=%d progress=%d err=%v", parts.Load(), commits.Load(), last.Load(), err)
			}
		})
	}
}

func TestUploadReceiptsCheckAllReportedDigests(t *testing.T) {
	digest := "sha256:" + strings.Repeat("a", 64)
	resp := &http.Response{Header: http.Header{}, StatusCode: http.StatusOK, ContentLength: 16}
	resp.Header.Add("Docker-Content-Digest", digest)
	resp.Header.Add("Docker-Content-Digest", strings.ToUpper(digest))
	if err := ValidateBlobLookup(resp, digest, 16); err != nil {
		t.Fatal(err)
	}
	resp.Header.Add("Docker-Content-Digest", "sha256:"+strings.Repeat("b", 64))
	if !errors.Is(ValidateBlobLookup(resp, digest, 16), errUploadReceipt) ||
		!errors.Is(ValidateBlobReceipt(resp, digest, 0), errUploadReceipt) {
		t.Fatal("a conflicting receipt allowed a blob to be skipped or committed")
	}
}

func TestUploadRejectsInvalidLocalSourceBeforeCommit(t *testing.T) {
	for _, direct := range []bool{false, true} {
		for _, change := range []string{"larger", "truncated", "wrong content"} {
			name := "chunked"
			if direct {
				name = "direct"
			}
			t.Run(name+"/"+change, func(t *testing.T) {
				dir := t.TempDir()
				blob, data := createTestBlob(t, dir, 16)
				switch change {
				case "larger":
					data = append(data, 0)
				case "truncated":
					data = data[:len(data)-1]
				case "wrong content":
					data[0]++
				}
				if err := os.WriteFile(filepath.Join(dir, digestToPath(blob.Digest)), data, 0600); err != nil {
					t.Fatal(err)
				}
				var sessions, bodies, commits atomic.Int32
				var progress atomic.Int64
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					switch {
					case r.Method == http.MethodHead:
						w.WriteHeader(http.StatusNotFound)
					case r.Method == http.MethodPost:
						sessions.Add(1)
						w.Header().Set("Location", "/session")
						if direct {
							w.Header().Set("X-Direct-Upload-URL", "http://"+r.Host+"/storage")
						}
						w.WriteHeader(http.StatusAccepted)
					case r.Method == http.MethodPatch || r.URL.Path == "/storage":
						bodies.Add(1)
						io.Copy(io.Discard, r.Body)
						w.Header().Set("Location", "/session")
						w.WriteHeader(http.StatusOK)
					default:
						commits.Add(1)
						w.WriteHeader(http.StatusCreated)
					}
				}))
				defer srv.Close()
				ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
				defer cancel()
				err := Upload(ctx, UploadOptions{BaseURL: srv.URL, SrcDir: dir, Blobs: []Blob{blob}, AllowPrivateHosts: true,
					Progress: func(n, _ int64) { progress.Store(n) }})
				if err == nil || sessions.Load() > 1 || commits.Load() != 0 || progress.Load() != 0 || change != "wrong content" && bodies.Load() != 0 {
					t.Fatalf("sessions=%d bodies=%d commits=%d progress=%d err=%v", sessions.Load(), bodies.Load(), commits.Load(), progress.Load(), err)
				}
			})
		}
	}
}

func TestUploadCancelledAfterExistingBlob(t *testing.T) {
	dir := t.TempDir()
	blob, _ := createTestBlob(t, dir, 16)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodHead {
			t.Errorf("unexpected request %s", r.Method)
		}
		w.Header().Set("Content-Length", "16")
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	err := Upload(ctx, UploadOptions{BaseURL: srv.URL, SrcDir: dir, Blobs: []Blob{blob}, AllowPrivateHosts: true,
		Progress: func(n, total int64) {
			if n == total {
				cancel()
			}
		}})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("final callback cancelled, got %v", err)
	}
}

func TestFailedBlobLookupDoesNotStartUpload(t *testing.T) {
	for _, status := range []int{http.StatusForbidden, http.StatusServiceUnavailable} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method != http.MethodHead {
					t.Errorf("unexpected %s after failed blob lookup", r.Method)
					w.WriteHeader(http.StatusCreated)
					return
				}
				w.WriteHeader(status)
			}))
			defer srv.Close()
			dir := t.TempDir()
			blob, _ := createTestBlob(t, dir, 16)
			if err := Upload(t.Context(), UploadOptions{BaseURL: srv.URL, SrcDir: dir, Blobs: []Blob{blob}}); err == nil {
				t.Fatal("failed blob lookup was reported as a successful upload")
			}
		})
	}
}

func TestUploadDoesNotReplayRejectedRegistryWrites(t *testing.T) {
	for _, tc := range []struct {
		method string
		status int
		retry  bool
	}{
		{http.MethodPost, http.StatusForbidden, false},
		{http.MethodPatch, http.StatusRequestEntityTooLarge, false},
		{http.MethodPut, http.StatusUnprocessableEntity, false},
		{http.MethodPost, http.StatusTooManyRequests, true},
		{http.MethodPut, http.StatusRequestEntityTooLarge, true},
		{http.MethodPatch, http.StatusServiceUnavailable, true},
	} {
		t.Run(tc.method+"/"+http.StatusText(tc.status), func(t *testing.T) {
			dir := t.TempDir()
			blob, _ := createTestBlob(t, dir, 8)
			var attempts, inits atomic.Int32
			client := &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
				if req.Body != nil {
					io.Copy(io.Discard, req.Body)
					req.Body.Close()
				}
				if req.Method == http.MethodPost {
					inits.Add(1)
				}
				status := http.StatusAccepted
				switch req.Method {
				case http.MethodHead:
					status = http.StatusNotFound
				case http.MethodPut:
					status = http.StatusCreated
				}
				header := http.Header{"Location": {"/session"}}
				if req.Method == tc.method && attempts.Add(1) == 1 {
					status = tc.status
					if tc.retry && status == http.StatusRequestEntityTooLarge {
						header.Set("Retry-After", "0")
					}
				}
				return &http.Response{StatusCode: status, Header: header, Body: http.NoBody}, nil
			})}
			var progress int64
			err := Upload(t.Context(), UploadOptions{BaseURL: "https://fixture.invalid", Client: client, SrcDir: dir,
				Blobs: []Blob{blob}, Progress: func(done, total int64) { progress = done }})
			if tc.retry {
				wantInits := int32(1)
				if tc.method == http.MethodPost {
					wantInits = 2
				}
				if err != nil || attempts.Load() != 2 || progress != blob.Size || inits.Load() != wantInits {
					t.Fatalf("transient error: %v, attempts=%d inits=%d progress=%d", err, attempts.Load(), inits.Load(), progress)
				}
			} else if err == nil || !strings.Contains(err.Error(), fmt.Sprint(tc.status)) || attempts.Load() != 1 || progress != 0 || inits.Load() != 1 {
				t.Fatalf("rejected write: %v, attempts=%d inits=%d progress=%d", err, attempts.Load(), inits.Load(), progress)
			}
		})
	}
}

func TestUploadStopsAfterRejectedRefresh(t *testing.T) {
	for _, method := range []string{http.MethodHead, http.MethodPost, http.MethodPatch, http.MethodPut} {
		t.Run(method, func(t *testing.T) {
			var requests atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method == http.MethodHead && (method == http.MethodPost || method == http.MethodPatch) {
					w.WriteHeader(http.StatusNotFound)
					return
				}
				if r.Method == http.MethodPost && method == http.MethodPatch {
					w.Header().Set("Location", "/session")
					w.WriteHeader(http.StatusAccepted)
					return
				}
				// Bound the old client's retries as well, without a test timeout.
				if r.Method != method || requests.Add(1) > 2 {
					w.WriteHeader(http.StatusCreated)
					return
				}
				http.Error(w, "token expired", http.StatusUnauthorized)
			}))
			defer srv.Close()
			opts := UploadOptions{BaseURL: srv.URL, Repository: "library/tiny", GetToken: func(context.Context, AuthChallenge) (string, error) { return "replacement", nil }}
			if method == http.MethodPut {
				opts.Manifest, opts.ManifestRef, opts.ManifestMediaType = []byte("{}"), "latest", "application/json"
			} else {
				opts.SrcDir = t.TempDir()
				blob, _ := createTestBlob(t, opts.SrcDir, 32)
				opts.Blobs = []Blob{blob}
			}
			err := Upload(t.Context(), opts)
			if err == nil || !strings.Contains(err.Error(), "401") || requests.Load() != 2 {
				t.Fatalf("got %d %s requests and error %v", requests.Load(), method, err)
			}
		})
	}
}

func TestUploadToStorageSession(t *testing.T) {
	var patches, commits atomic.Int32
	storage := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "" {
			t.Error("unexpected registry credentials at the storage service")
		}
		switch r.Method {
		case http.MethodPatch:
			io.Copy(io.Discard, r.Body)
			w.Header().Set("Location", "/storage-session")
			patches.Add(1)
			w.WriteHeader(http.StatusAccepted)
		case http.MethodPut:
			commits.Add(1)
			w.WriteHeader(http.StatusCreated)
		default:
			w.WriteHeader(http.StatusMethodNotAllowed)
		}
	}))
	defer storage.Close()
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer registry-test-token" {
			t.Error("registry credentials missing at registry")
		}
		if r.Method == http.MethodHead {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		w.Header().Set("Location", storage.URL+"/storage-session")
		w.WriteHeader(http.StatusAccepted)
	}))
	defer registry.Close()
	dir := t.TempDir()
	blob, _ := createTestBlob(t, dir, 32)
	err := Upload(t.Context(), UploadOptions{BaseURL: registry.URL, Repository: "library/tiny", SrcDir: dir, Blobs: []Blob{blob}, Token: "registry-test-token", AllowPrivateHosts: true})
	if err != nil || patches.Load() != 1 || commits.Load() != 1 {
		t.Fatalf("patches %d, commits %d, error %v", patches.Load(), commits.Load(), err)
	}
}

func TestManifestRefreshReleasesConnectionAndReplaysBody(t *testing.T) {
	const data = "{\"schemaVersion\":2}"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		got, err := io.ReadAll(r.Body)
		if err != nil || string(got) != data {
			t.Errorf("manifest payload %q: %v", got, err)
		}
		if r.Header.Get("Authorization") != "Bearer replacement" {
			http.Error(w, "expired", http.StatusUnauthorized)
			return
		}
		w.WriteHeader(http.StatusCreated)
	}))
	defer srv.Close()
	tr := &http.Transport{MaxConnsPerHost: 1}
	defer tr.CloseIdleConnections()
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()
	if err := Upload(ctx, UploadOptions{BaseURL: srv.URL, Repository: "library/tiny", Manifest: []byte(data), ManifestRef: "latest", ManifestMediaType: "application/json", Client: &http.Client{Transport: tr}, GetToken: func(context.Context, AuthChallenge) (string, error) { return "replacement", nil }}); err != nil {
		t.Fatal(err)
	}
}

func TestUploadSessionRelativeLocation(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Location", "session-one")
		w.WriteHeader(http.StatusAccepted)
	}))
	defer srv.Close()
	u := &uploader{client: srv.Client(), baseURL: srv.URL, repository: "library/tiny"}
	ep, err := u.initUpload(t.Context(), Blob{})
	if want := srv.URL + "/v2/library/tiny/blobs/uploads/session-one"; err != nil || ep.sessionURL != want {
		t.Fatalf("session URL %q, want %q: %v", ep.sessionURL, want, err)
	}
}

func TestRejectedDirectUploadCommitRollsBackProgress(t *testing.T) {
	var stored atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodHead:
			w.WriteHeader(http.StatusNotFound)
		case r.Method == http.MethodPost:
			w.Header().Set("Location", "/commit")
			w.Header().Set("X-Direct-Upload-URL", "http://"+r.Host+"/store")
			w.WriteHeader(http.StatusAccepted)
		case r.URL.Path == "/store":
			n, _ := io.Copy(io.Discard, r.Body)
			stored.Add(n)
			w.WriteHeader(http.StatusCreated)
		default:
			w.WriteHeader(http.StatusUnauthorized)
		}
	}))
	defer srv.Close()
	dir := t.TempDir()
	blob, _ := createTestBlob(t, dir, 32)
	var progress atomic.Int64
	err := Upload(t.Context(), UploadOptions{
		BaseURL: srv.URL, Repository: "library/tiny", SrcDir: dir, Blobs: []Blob{blob}, AllowPrivateHosts: true,
		Progress: func(done, total int64) { progress.Store(done) },
	})
	if err == nil || !strings.Contains(err.Error(), "401") || stored.Load() != blob.Size || progress.Load() != 0 {
		t.Fatalf("stored %d bytes, progress %d, error %v", stored.Load(), progress.Load(), err)
	}
}
