package server

import (
	"context"
	"crypto/sha256"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/manifest"
	"github.com/stretchr/testify/require"
)

func TestInterruptedBlobImportReleasesDownloadCleanup(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "0")
	router := gin.New()
	router.POST("/api/blobs/:digest", (&Server{}).CreateBlobHandler)
	const data = "GGUF upload fixture"
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256([]byte(data)))
	path := "/api/blobs/" + digest
	for _, size := range []int64{int64(len(data)) - 1, int64(len(data)) + 1} {
		req := httptest.NewRequest("POST", path, strings.NewReader(data))
		req.ContentLength = size
		w := httptest.NewRecorder()
		router.ServeHTTP(w, req)
		require.Equal(t, http.StatusBadRequest, w.Code, w.Body.String())
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	body, source := io.Pipe()
	defer source.Close()
	req := httptest.NewRequestWithContext(ctx, "POST", path, body)
	done := make(chan int, 1)
	go func() {
		defer body.Close()
		w := httptest.NewRecorder()
		router.ServeHTTP(w, req)
		done <- w.Code
	}()
	_, err := source.Write([]byte(data[:2]))
	require.NoError(t, err)
	cancel()
	select {
	case code := <-done:
		require.Equal(t, 499, code)
	case <-time.After(2 * time.Second):
		t.Fatal("cancelled upload still holding the cleanup gate")
	}
	require.True(t, downloadCleanupGate.TryLock())
	downloadCleanupGate.Unlock()
	dir, err := manifest.BlobsPath("")
	require.NoError(t, err)
	files, err := os.ReadDir(dir)
	require.NoError(t, err)
	require.Empty(t, files)
	w := httptest.NewRecorder()
	router.ServeHTTP(w, httptest.NewRequest("POST", path, io.NopCloser(strings.NewReader(data))))
	require.Equal(t, http.StatusCreated, w.Code, w.Body.String())
}

type transferReplyProbe struct {
	*httptest.ResponseRecorder
	checked, free bool
}

func (w *transferReplyProbe) Write(data []byte) (int, error) {
	w.checked = true
	if downloadCleanupGate.TryLock() {
		w.free = true
		downloadCleanupGate.Unlock()
	}
	return w.ResponseRecorder.Write(data)
}

func TestTransferRepliesReleaseCleanupGateBeforeWriting(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	s := &Server{}
	router := gin.New()
	router.POST("/api/blobs/:digest", s.CreateBlobHandler)
	router.DELETE("/api/download", s.DiscardDownloadHandler)
	for _, tc := range []struct {
		method, path, body string
		status             int
	}{
		{"POST", "/api/blobs/bad-digest", "invalid", 400},
		{"DELETE", "/api/download", "{\"model\":\"example\"}", 200},
	} {
		w := &transferReplyProbe{ResponseRecorder: httptest.NewRecorder()}
		router.ServeHTTP(w, httptest.NewRequest(tc.method, tc.path, strings.NewReader(tc.body)))
		require.Equal(t, tc.status, w.Code, w.Body.String())
		require.True(t, w.checked && w.free, tc.path)
	}
}
