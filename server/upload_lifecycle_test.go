package server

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
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func uploadFixture(t *testing.T, registry string) (model.Name, manifest.Layer, string) {
	t.Helper()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	data := []byte("small model blob")
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256(data))
	path, err := manifest.BlobsPath(digest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	u, _ := url.Parse(registry)
	n := model.Name{ProtocolScheme: "http", Host: u.Host, Namespace: "library", Model: "upload"}
	return n, manifest.Layer{Digest: digest, Size: int64(len(data))}, string(data)
}

func uploadKey(n model.Name, digest string) string {
	return n.BaseURL().JoinPath("v2", n.DisplayNamespaceModel(), "blobs", digest).String()
}

func waitUploadReferences(t *testing.T, key string, count int32) {
	t.Helper()
	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) {
		if value, ok := blobUploadManager.Load(key); ok && value.(*blobUpload).references.Load() == count {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatalf("upload did not acquire %d consumers", count)
}

func waitUploadGone(t *testing.T, key string) {
	t.Helper()
	deadline := time.Now().Add(500 * time.Millisecond)
	for time.Now().Before(deadline) {
		if _, ok := blobUploadManager.Load(key); !ok {
			return
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatal("cancelled upload kept its background worker")
}

func TestSharedUploadPreparationFailureReachesEveryConsumer(t *testing.T) {
	started, release := make(chan struct{}), make(chan struct{})
	var once sync.Once
	t.Cleanup(func() { once.Do(func() { close(release) }) })
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodHead {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		close(started)
		select {
		case <-release:
			w.WriteHeader(http.StatusNotFound)
		case <-r.Context().Done():
		}
	}))
	t.Cleanup(registry.Close)
	n, layer, _ := uploadFixture(t, registry.URL)
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	results := make(chan error, 2)
	run := func() {
		results <- uploadBlob(ctx, n, layer, &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
	}
	go run()
	<-started
	go run()
	waitUploadReferences(t, uploadKey(n, layer.Digest), 2)
	once.Do(func() { close(release) })
	for range 2 {
		if err := <-results; !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("preparation error = %v", err)
		}
	}
}

func TestSharedUploadCancellationPreservesOtherConsumer(t *testing.T) {
	started, release := make(chan struct{}), make(chan struct{})
	var posts atomic.Int32
	var once sync.Once
	t.Cleanup(func() { once.Do(func() { close(release) }) })
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodHead {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		posts.Add(1)
		close(started)
		select {
		case <-release:
			w.WriteHeader(http.StatusCreated)
		case <-r.Context().Done():
		}
	}))
	t.Cleanup(registry.Close)
	n, layer, _ := uploadFixture(t, registry.URL)
	first, cancel := context.WithCancel(t.Context())
	second, stop := context.WithTimeout(t.Context(), 3*time.Second)
	defer stop()
	results := make(chan error, 2)
	go func() {
		results <- uploadBlob(first, n, layer, &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
	}()
	<-started
	go func() {
		results <- uploadBlob(second, n, layer, &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
	}()
	waitUploadReferences(t, uploadKey(n, layer.Digest), 2)
	cancel()
	if err := <-results; !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled consumer: %v", err)
	}
	once.Do(func() { close(release) })
	if err := <-results; err != nil {
		t.Fatalf("remaining consumer: %v", err)
	}
	if posts.Load() != 1 {
		t.Fatalf("sessions=%d, want 1", posts.Load())
	}
}

func TestSharedUploadLastConsumerCancelsPreparationAndCanRetry(t *testing.T) {
	started, cancelled := make(chan struct{}), make(chan struct{})
	var posts atomic.Int32
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodHead {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		if posts.Add(1) == 1 {
			close(started)
			<-r.Context().Done()
			close(cancelled)
			return
		}
		w.WriteHeader(http.StatusCreated)
	}))
	t.Cleanup(registry.Close)
	n, layer, _ := uploadFixture(t, registry.URL)
	ctx, cancel := context.WithCancel(t.Context())
	result := make(chan error, 1)
	go func() {
		result <- uploadBlob(ctx, n, layer, &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
	}()
	<-started
	cancel()
	if err := <-result; !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	select {
	case <-cancelled:
	case <-time.After(time.Second):
		t.Fatal("preparation was not cancelled")
	}
	ctx, stop := context.WithTimeout(t.Context(), 3*time.Second)
	defer stop()
	if err := uploadBlob(ctx, n, layer, &registryOptions{Insecure: true}, func(api.ProgressResponse) {}); err != nil {
		t.Fatal(err)
	}
	if posts.Load() != 2 {
		t.Fatalf("sessions=%d, want 2", posts.Load())
	}
}

func TestSharedUploadTargetsAreIndependent(t *testing.T) {
	started, release := make(chan string, 2), make(chan struct{})
	var once sync.Once
	t.Cleanup(func() { once.Do(func() { close(release) }) })
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodHead {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		started <- r.URL.Path
		select {
		case <-release:
			w.WriteHeader(http.StatusCreated)
		case <-r.Context().Done():
		}
	}))
	t.Cleanup(registry.Close)
	n, layer, _ := uploadFixture(t, registry.URL)
	other := n
	other.Model = "different"
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	results := make(chan error, 2)
	for _, target := range []model.Name{n, other} {
		go func() {
			results <- uploadBlob(ctx, target, layer, &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
		}()
	}
	paths := map[string]bool{}
	for range 2 {
		select {
		case path := <-started:
			paths[path] = true
		case <-ctx.Done():
			t.Fatal("different targets shared the same upload")
		}
	}
	if len(paths) != 2 {
		t.Fatalf("targets = %v", paths)
	}
	once.Do(func() { close(release) })
	for range 2 {
		if err := <-results; err != nil {
			t.Fatal(err)
		}
	}
}

func TestUploadRedirectChainKeepsRegistryCommitURL(t *testing.T) {
	for _, second := range []int{http.StatusTemporaryRedirect, http.StatusPermanentRedirect} {
		t.Run(http.StatusText(second), func(t *testing.T) {
			var put, commits atomic.Int32
			registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				data, _ := io.ReadAll(r.Body)
				switch {
				case r.Method == http.MethodHead:
					w.WriteHeader(http.StatusNotFound)
				case r.Method == http.MethodPost:
					w.Header().Set("Location", "/patch")
					w.WriteHeader(http.StatusAccepted)
				case r.Method == http.MethodPatch && r.URL.Path == "/patch":
					w.Header().Set("Docker-Upload-Location", "/commit")
					w.Header().Set("Location", "/redirect")
					w.WriteHeader(http.StatusTemporaryRedirect)
				case r.Method == http.MethodPut && r.URL.Path == "/redirect":
					w.Header().Set("Location", "/final")
					w.WriteHeader(second)
				case r.Method == http.MethodPut && r.URL.Path == "/final" && string(data) == "small model blob":
					put.Add(1)
					w.WriteHeader(http.StatusOK)
				case r.Method == http.MethodPut && r.URL.Path == "/commit" && r.URL.Query().Has("digest"):
					commits.Add(1)
					w.WriteHeader(http.StatusCreated)
				default:
					t.Errorf("unexpected %s %s", r.Method, r.URL)
					w.WriteHeader(http.StatusBadRequest)
				}
			}))
			defer registry.Close()
			n, layer, _ := uploadFixture(t, registry.URL)
			ctx, cancel := context.WithTimeout(t.Context(), time.Second)
			defer cancel()
			err := uploadBlob(ctx, n, layer, &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
			if err != nil || put.Load() != 1 || commits.Load() != 1 {
				t.Fatalf("stored=%d committed=%d err=%v", put.Load(), commits.Load(), err)
			}
		})
	}
}

func TestUploadChecksPartAcknowledgementBeforeCommit(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		ack    string
		wantOK bool
	}{
		{"accepted", http.StatusAccepted, "0-15", true},
		{"byte range", http.StatusAccepted, "bytes=0-15", true},
		{"missing optional range", http.StatusAccepted, "", true},
		{"short", http.StatusAccepted, "0-10", false},
		{"past end", http.StatusAccepted, "0-16", false},
		{"partial", http.StatusPartialContent, "", false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var patches, commits atomic.Int32
			registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.Method {
				case http.MethodPost:
					w.Header().Set("Location", "/session")
					w.WriteHeader(http.StatusAccepted)
				case http.MethodPatch:
					io.Copy(io.Discard, r.Body)
					if patches.Add(1) == 1 {
						w.Header().Set("Range", "0-7")
						w.WriteHeader(http.StatusAccepted)
						return
					}
					if tc.ack != "" {
						w.Header().Set("Range", tc.ack)
					}
					w.WriteHeader(tc.status)
				case http.MethodPut:
					commits.Add(1)
					w.WriteHeader(http.StatusCreated)
				}
			}))
			defer registry.Close()
			_, layer, _ := uploadFixture(t, registry.URL)
			b := &blobUpload{Layer: layer}
			opts := &registryOptions{Insecure: true}
			address, _ := url.Parse(registry.URL)
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			if err := b.Prepare(ctx, address, opts); err != nil {
				t.Fatal(err)
			}
			b.Parts = []blobUploadPart{{Size: 8}, {N: 1, Offset: 8, Size: 8}}
			err := b.run(ctx, opts)
			wantProgress, wantCommits := int64(8), int32(0)
			if tc.wantOK {
				wantProgress, wantCommits = 16, 1
			}
			if (err == nil) != tc.wantOK || ctx.Err() != nil || b.Completed.Load() != wantProgress || patches.Load() != 2 || commits.Load() != wantCommits {
				t.Fatalf("patches=%d commits=%d progress=%d err=%v", patches.Load(), commits.Load(), b.Completed.Load(), err)
			}
		})
	}
}

func TestUploadSessionMovesBetweenOrigins(t *testing.T) {
	for _, tc := range []struct {
		move         string
		allowPrivate bool
	}{
		{"start", true}, {"commit", true},
		{"start", false}, {"commit", false},
	} {
		t.Run(fmt.Sprintf("%s/private=%v", tc.move, tc.allowPrivate), func(t *testing.T) {
			var requests, commits atomic.Int32
			storage := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				requests.Add(1)
				if r.Header.Get("Authorization") != "" {
					t.Errorf("storage received registry credentials on %s", r.Method)
				}
				if r.Method == http.MethodPatch {
					io.Copy(io.Discard, r.Body)
					w.Header().Set("Location", "/finish")
					w.WriteHeader(http.StatusAccepted)
					return
				}
				if r.Method == http.MethodPut && r.URL.Query().Has("digest") {
					commits.Add(1)
					w.WriteHeader(http.StatusCreated)
					return
				}
				t.Errorf("unexpected storage request: %s", r.Method)
			}))
			defer storage.Close()
			registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Header.Get("Authorization") != "Bearer fixture" {
					t.Errorf("missing registry authorization on %s", r.Method)
				}
				if r.Method == http.MethodHead {
					w.WriteHeader(http.StatusNotFound)
					return
				}
				io.Copy(io.Discard, r.Body)
				if r.Method == http.MethodPost && tc.move == "commit" {
					w.Header().Set("Location", "/session")
				} else {
					w.Header().Set("Docker-Upload-Location", storage.URL+"/session")
				}
				w.WriteHeader(http.StatusAccepted)
			}))
			defer registry.Close()
			n, layer, _ := uploadFixture(t, registry.URL)
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			err := uploadBlob(ctx, n, layer, &registryOptions{Token: "fixture", Insecure: tc.allowPrivate}, nil)
			if !tc.allowPrivate {
				if !errors.Is(err, errUploadSession) || requests.Load() != 0 {
					t.Fatalf("private storage requests=%d err=%v", requests.Load(), err)
				}
			} else if err != nil || commits.Load() != 1 {
				t.Fatalf("commits=%d err=%v", commits.Load(), err)
			}
		})
	}
}

func TestBlobUploadRelativeLocationsPreserveBytesAndCommit(t *testing.T) {
	var uploaded atomic.Value
	var committed atomic.Bool
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case http.MethodHead:
			w.WriteHeader(http.StatusNotFound)
		case http.MethodPost:
			w.Header().Set("Location", "/upload/session")
			w.WriteHeader(http.StatusAccepted)
		case http.MethodPatch:
			data, _ := io.ReadAll(r.Body)
			uploaded.Store(string(data))
			w.Header().Set("Location", "/upload/session")
			w.WriteHeader(http.StatusAccepted)
		case http.MethodPut:
			if r.URL.Path != "/upload/session" || !strings.HasPrefix(r.URL.Query().Get("digest"), "sha256:") {
				t.Error("invalid commit URL")
			}
			committed.Store(true)
			w.WriteHeader(http.StatusCreated)
		}
	}))
	t.Cleanup(registry.Close)
	n, layer, body := uploadFixture(t, registry.URL)
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	if err := uploadBlob(ctx, n, layer, &registryOptions{Insecure: true}, func(api.ProgressResponse) {}); err != nil {
		t.Fatal(err)
	}
	if uploaded.Load() != body || !committed.Load() {
		t.Fatalf("uploaded=%q committed=%v", uploaded.Load(), committed.Load())
	}
}

func TestBlobUploadMountedBlobPublishesFinalProgress(t *testing.T) {
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodHead {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		if r.Method != http.MethodPost {
			t.Errorf("mounted blob unexpectedly sent %s", r.Method)
		}
		w.WriteHeader(http.StatusCreated)
	}))
	t.Cleanup(registry.Close)
	n, layer, _ := uploadFixture(t, registry.URL)
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	var latest api.ProgressResponse
	if err := uploadBlob(ctx, n, layer, &registryOptions{Insecure: true}, func(value api.ProgressResponse) {
		latest = value
	}); err != nil {
		t.Fatal(err)
	}
	if latest.Digest != layer.Digest || latest.Total != layer.Size || latest.Completed != layer.Size {
		t.Fatalf("mounted blob lost completion progress: %+v", latest)
	}
	if err := uploadBlob(ctx, n, layer, &registryOptions{Insecure: true}, nil); err != nil {
		t.Fatal(err)
	}
}

func TestBlobUploadCancellationInterruptsRetryBackoff(t *testing.T) {
	failed := make(chan struct{})
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case http.MethodHead:
			w.WriteHeader(http.StatusNotFound)
		case http.MethodPost:
			w.Header().Set("Location", "/upload/session")
			w.WriteHeader(http.StatusAccepted)
		case http.MethodPatch:
			close(failed)
			w.WriteHeader(http.StatusInternalServerError)
		}
	}))
	t.Cleanup(registry.Close)
	n, layer, _ := uploadFixture(t, registry.URL)
	ctx, cancel := context.WithCancel(t.Context())
	result := make(chan error, 1)
	go func() {
		result <- uploadBlob(ctx, n, layer, &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
	}()
	<-failed
	cancel()
	if err := <-result; !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	waitUploadGone(t, uploadKey(n, layer.Digest))
}

func TestUploadRejectsUnverifiedOrTruncatedBlob(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func([]byte) []byte
	}{
		{"truncated", func(data []byte) []byte { return data[:len(data)-1] }},
		{"pending", func(data []byte) []byte { data[0] ^= 1; return data }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var started atomic.Bool
			registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method == http.MethodHead {
					w.WriteHeader(http.StatusNotFound)
					return
				}
				started.Store(true)
				w.WriteHeader(http.StatusCreated)
			}))
			defer registry.Close()
			n, layer, body := uploadFixture(t, registry.URL)
			path, err := manifest.BlobsPath(layer.Digest)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path, tc.change([]byte(body)), 0600); err != nil {
				t.Fatal(err)
			}
			if tc.name == "pending" {
				if err := markBlobVerificationPending(layer.Digest); err != nil {
					t.Fatal(err)
				}
			}
			if err := uploadBlob(t.Context(), n, layer, &registryOptions{Insecure: true}, func(api.ProgressResponse) {}); err == nil || started.Load() {
				t.Fatalf("invalid blob started upload=%v, err=%v", started.Load(), err)
			}
		})
	}
}

func TestUploadCancellationAtFinalProgress(t *testing.T) {
	for _, exists := range []bool{true, false} {
		t.Run(fmt.Sprintf("exists=%v", exists), func(t *testing.T) {
			registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.Method {
				case http.MethodHead:
					if !exists {
						w.WriteHeader(http.StatusNotFound)
					}
				case http.MethodPost:
					w.WriteHeader(http.StatusCreated)
				default:
					t.Errorf("unexpected %s request", r.Method)
				}
			}))
			defer registry.Close()
			n, layer, _ := uploadFixture(t, registry.URL)
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			err := uploadBlob(ctx, n, layer, &registryOptions{Insecure: true}, func(p api.ProgressResponse) {
				if p.Completed == layer.Size {
					cancel()
				}
			})
			if !errors.Is(err, context.Canceled) {
				t.Fatalf("final progress cancellation ignored: %v", err)
			}
		})
	}
}

func TestUploadCancelledWithSessionReady(t *testing.T) {
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			t.Errorf("unexpected request after cancellation: %s", r.Method)
		}
		w.Header().Set("Location", "/upload/session")
		w.WriteHeader(http.StatusAccepted)
	}))
	defer registry.Close()
	_, layer, _ := uploadFixture(t, registry.URL)
	upload := &blobUpload{Layer: layer}
	opts := &registryOptions{Insecure: true}
	start, _ := url.Parse(registry.URL)
	if err := upload.Prepare(t.Context(), start, opts); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	// Both the session URL and cancellation are ready. Neither dispatch
	// nor commit should consume an unstarted part.
	for range 32 {
		if err := upload.run(ctx, opts); !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled upload: %v", err)
		}
		if len(upload.nextURL) != 1 || upload.Completed.Load() != 0 {
			t.Fatal("cancelled upload started a part or advanced the session")
		}
	}
}

func TestUploadRejectsReplacedSourceBeforeSending(t *testing.T) {
	var patches atomic.Int32
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			patches.Add(1)
		}
		w.Header().Set("Location", "/upload/session")
		w.WriteHeader(http.StatusAccepted)
	}))
	defer registry.Close()
	_, layer, body := uploadFixture(t, registry.URL)
	upload := &blobUpload{Layer: layer}
	opts := &registryOptions{Insecure: true}
	start, _ := url.Parse(registry.URL)
	if err := upload.Prepare(t.Context(), start, opts); err != nil {
		t.Fatal(err)
	}
	path, err := manifest.BlobsPath(layer.Digest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(path, path+".previous"); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(strings.ToUpper(body)), 0600); err != nil {
		t.Fatal(err)
	}
	if err := upload.run(t.Context(), opts); err == nil || patches.Load() != 0 {
		t.Fatalf("replacement accepted: requests=%d err=%v", patches.Load(), err)
	}
}

func TestUploadRenewsOncePerPart(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	writeTestOllamaPrivateKey(t, home)
	for _, tc := range []struct {
		name, response string
		accept         bool
		parts          int32
	}{
		{"accepted", `{"token":"test-only"}`, true, 2},
		{"denied", `{"token":"test-only"}`, false, 2},
		{"empty", `{"token":""}`, false, 1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var renewals, patches, commits atomic.Int32
			registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				switch r.Method {
				case http.MethodHead:
					w.WriteHeader(http.StatusNotFound)
				case http.MethodGet:
					if r.URL.Path != "/token" {
						t.Errorf("unexpected GET %s", r.URL.Path)
					}
					renewals.Add(1)
					_, _ = io.WriteString(w, tc.response)
				case http.MethodPatch:
					patches.Add(1)
					if !tc.accept || r.Header.Get("Authorization") != "Bearer test-only" {
						w.Header().Set("WWW-Authenticate", fmt.Sprintf(`Bearer realm="http://%s/token"`, r.Host))
						w.WriteHeader(http.StatusUnauthorized)
						return
					}
					fallthrough
				case http.MethodPost:
					w.Header().Set("Location", "/session")
					w.WriteHeader(http.StatusAccepted)
				case http.MethodPut:
					commits.Add(1)
					w.WriteHeader(http.StatusCreated)
				}
			}))
			defer registry.Close()
			n, layer, _ := uploadFixture(t, registry.URL)
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			err := uploadBlob(ctx, n, layer, &registryOptions{Insecure: true}, nil)
			if (err == nil) != tc.accept || (!tc.accept && !errors.Is(err, errUnauthorized)) ||
				renewals.Load() != 1 || patches.Load() != tc.parts || (tc.accept && commits.Load() != 1) || (!tc.accept && commits.Load() != 0) {
				t.Fatalf("attempts=%d renewals=%d commits=%d error=%v", patches.Load(), renewals.Load(), commits.Load(), err)
			}
		})
	}
}

func TestRegistryUploadRetryHonorsRejection(t *testing.T) {
	for _, tc := range []struct {
		method string
		code   int
		retry  bool
	}{
		{http.MethodPatch, http.StatusForbidden, false},
		{http.MethodPut, http.StatusUnprocessableEntity, false},
		{http.MethodPatch, http.StatusRequestEntityTooLarge, true},
		{http.MethodPut, http.StatusRequestEntityTooLarge, true},
	} {
		t.Run(fmt.Sprintf("%s-%d", tc.method, tc.code), func(t *testing.T) {
			var attempts, committed atomic.Int32
			registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				if r.Method == tc.method && attempts.Add(1) == 1 {
					if tc.retry {
						w.Header().Set("Retry-After", "1")
					}
					http.Error(w, "registry decision", tc.code)
					return
				}
				switch r.Method {
				case http.MethodHead:
					w.WriteHeader(http.StatusNotFound)
				case http.MethodPost, http.MethodPatch:
					w.Header().Set("Location", "/session")
					w.WriteHeader(http.StatusAccepted)
				case http.MethodPut:
					committed.Add(1)
					w.WriteHeader(http.StatusCreated)
				default:
					t.Errorf("unexpected method %s", r.Method)
				}
			}))
			defer registry.Close()
			n, layer, _ := uploadFixture(t, registry.URL)
			ctx, cancel := context.WithTimeout(t.Context(), 6*time.Second)
			defer cancel()
			err := uploadBlob(ctx, n, layer, &registryOptions{Insecure: true}, nil)
			if tc.retry {
				if err != nil || attempts.Load() != 2 || committed.Load() != 1 {
					t.Fatalf("temporary error should recover: attempts=%d committed=%d err=%v", attempts.Load(), committed.Load(), err)
				}
			} else if err == nil || !strings.Contains(err.Error(), "registry decision") || attempts.Load() != 1 || committed.Load() != 0 {
				t.Fatalf("repeated rejection: attempts=%d committed=%d err=%v", attempts.Load(), committed.Load(), err)
			}
		})
	}
}

func TestUploadRejectsCommitRedirectToGET(t *testing.T) {
	var gets atomic.Int32
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case http.MethodHead:
			w.WriteHeader(http.StatusNotFound)
		case http.MethodPost, http.MethodPatch:
			_, _ = io.Copy(io.Discard, r.Body)
			w.Header().Set("Location", "/session")
			w.WriteHeader(http.StatusAccepted)
		case http.MethodPut:
			http.Redirect(w, r, "/page", http.StatusSeeOther)
		case http.MethodGet:
			gets.Add(1)
			w.WriteHeader(http.StatusOK)
		}
	}))
	defer registry.Close()
	n, layer, _ := uploadFixture(t, registry.URL)
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()
	err := uploadBlob(ctx, n, layer, &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
	if err == nil || ctx.Err() != nil || gets.Load() != 0 {
		t.Fatalf("commit followed GET or retried: gets=%d err=%v", gets.Load(), err)
	}
}

func TestUploadRequiresRegistryAcknowledgement(t *testing.T) {
	for _, stage := range []string{"head", "partial", "size", "digest", "start", "commit", "commit digest"} {
		t.Run(stage, func(t *testing.T) {
			var commits atomic.Int32
			registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.Method {
				case http.MethodHead:
					switch stage {
					case "head":
						w.WriteHeader(http.StatusAccepted)
					case "partial":
						w.Header().Set("Content-Range", "bytes 0-15/32")
						w.Header().Set("Content-Length", "16")
					case "size":
						w.Header().Set("Content-Length", "900")
					case "digest":
						w.Header().Set("Docker-Content-Digest", "sha256:"+strings.Repeat("c", 64))
					default:
						w.WriteHeader(http.StatusNotFound)
					}
				case http.MethodPost:
					if stage != "start" {
						w.Header().Set("Location", "/session")
					}
					w.WriteHeader(http.StatusAccepted)
				case http.MethodPatch:
					io.Copy(io.Discard, r.Body)
					w.WriteHeader(http.StatusAccepted)
				case http.MethodPut:
					commits.Add(1)
					if stage == "commit" {
						w.WriteHeader(http.StatusAccepted)
					} else {
						w.Header().Set("Docker-Content-Digest", "sha256:"+strings.Repeat("c", 64))
						w.WriteHeader(http.StatusCreated)
					}
				}
			}))
			defer registry.Close()
			n, layer, _ := uploadFixture(t, registry.URL)
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			err := uploadBlob(ctx, n, layer, &registryOptions{Insecure: true}, nil)
			if err == nil || ctx.Err() != nil || commits.Load() > 1 || stage == "start" && commits.Load() > 0 {
				t.Fatalf("unexpected acknowledgement or retry: commits=%d err=%v", commits.Load(), err)
			}
		})
	}
}

func TestUploadRedirectWithoutNextSessionKeepsOriginalCommit(t *testing.T) {
	var committed, misplaced atomic.Bool
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		switch r.Method {
		case http.MethodHead:
			w.WriteHeader(http.StatusNotFound)
		case http.MethodPost:
			w.Header().Set("Location", "/session?part=abc")
			w.WriteHeader(http.StatusAccepted)
		case http.MethodPatch:
			w.Header().Set("Location", "/storage")
			w.WriteHeader(http.StatusTemporaryRedirect)
		case http.MethodPut:
			if r.URL.Query().Has("digest") {
				if r.URL.Path == "/session" && r.URL.Query().Get("part") == "abc" {
					committed.Store(true)
				} else {
					misplaced.Store(true)
				}
			}
			w.WriteHeader(http.StatusCreated)
		}
	}))
	defer server.Close()
	n, layer, _ := uploadFixture(t, server.URL)
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	if err := uploadBlob(ctx, n, layer, &registryOptions{Insecure: true}, nil); err != nil || !committed.Load() || misplaced.Load() {
		t.Fatalf("commit=%v misplaced=%v err=%v", committed.Load(), misplaced.Load(), err)
	}
}

func TestUploadTensorChecksPendingBlobBeforeNetwork(t *testing.T) {
	var calls atomic.Int32
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()
	n, layer, _ := uploadFixture(t, server.URL)
	n.Tag = "latest"
	layer.MediaType = manifest.MediaTypeImageTensor
	if err := markBlobVerificationPending(layer.Digest); err != nil {
		t.Fatal(err)
	}
	path, _ := manifest.BlobsPath(layer.Digest)
	if err := os.WriteFile(path, []byte(strings.Repeat("x", int(layer.Size))), 0600); err != nil {
		t.Fatal(err)
	}
	err := pushWithTransfer(t.Context(), n, []manifest.Layer{layer}, []byte("{}"), manifest.MediaTypeManifest, &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
	if err == nil || calls.Load() != 0 {
		t.Fatalf("unverified upload: calls=%d err=%v", calls.Load(), err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Fatal("a push must not remove the local file", err)
	}
}

func TestPushModelWaitsForManifestConfirmation(t *testing.T) {
	for _, tc := range []struct {
		status  int
		receipt string
		want    bool
	}{
		{http.StatusCreated, "missing", true},
		{http.StatusOK, "matching", true},
		{http.StatusAccepted, "missing", false},
		{http.StatusCreated, "conflicting", false},
	} {
		t.Run(http.StatusText(tc.status)+"/"+tc.receipt, func(t *testing.T) {
			var writes atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch r.Method {
				case http.MethodHead:
					w.WriteHeader(http.StatusOK)
				case http.MethodPut:
					data, err := io.ReadAll(r.Body)
					if err != nil || !strings.Contains(string(data), "application/vnd.ollama.image.model") {
						t.Error("missing manifest", err)
					}
					writes.Add(1)
					if tc.receipt != "missing" {
						w.Header().Set("Docker-Content-Digest", fmt.Sprintf("sha256:%x", sha256.Sum256(data)))
					}
					if tc.receipt == "conflicting" {
						w.Header().Add("Docker-Content-Digest", "sha256:"+strings.Repeat("a", 64))
					}
					w.WriteHeader(tc.status)
				default:
					t.Errorf("unexpected method %s", r.Method)
					w.WriteHeader(http.StatusBadRequest)
				}
			}))
			defer server.Close()
			n, layer, _ := uploadFixture(t, server.URL)
			n.Tag = "latest"
			layer.MediaType = "application/vnd.ollama.image.model"
			if err := manifest.WriteManifest(n, manifest.Layer{}, []manifest.Layer{layer}); err != nil {
				t.Fatal(err)
			}
			var success bool
			ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
			defer cancel()
			err := PushModel(ctx, n.String(), &registryOptions{Insecure: true}, func(p api.ProgressResponse) {
				success = success || p.Status == "success"
			})
			if writes.Load() != 1 || success != tc.want || (err == nil) != tc.want {
				t.Fatalf("manifest writes=%d success=%v err=%v", writes.Load(), success, err)
			}
		})
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := PushModel(ctx, "cancelled", nil, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled push: %v", err)
	}
}

func TestUploadRejectsInvalidLayerBeforeNetwork(t *testing.T) {
	var calls atomic.Int32
	registry := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.WriteHeader(http.StatusBadRequest)
	}))
	defer registry.Close()
	n, layer, _ := uploadFixture(t, registry.URL)
	for _, bad := range []manifest.Layer{{Digest: "bad", Size: layer.Size}, {Digest: layer.Digest, Size: -1}} {
		if err := uploadBlob(t.Context(), n, bad, &registryOptions{Insecure: true}, func(api.ProgressResponse) {}); err == nil {
			t.Errorf("accepted invalid layer %+v", bad)
		}
	}
	if calls.Load() != 0 {
		t.Errorf("invalid layers generated %d requests", calls.Load())
	}
}
