package transfer

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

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
