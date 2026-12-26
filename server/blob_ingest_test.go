package server

import (
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/stretchr/testify/require"
)

func TestLocalBlobImportOverHTTP(t *testing.T) {
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "0")
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	s := &Server{}
	router := gin.New()
	router.HEAD("/api/blobs/:digest", s.HeadBlobHandler)
	router.POST("/api/blobs/:digest", s.CreateBlobHandler)
	ts := httptest.NewServer(router)
	defer ts.Close()
	base, err := url.Parse(ts.URL)
	require.NoError(t, err)
	client := api.NewClient(base, ts.Client())

	const data = "GGUF original shard"
	size := int64(len(data))
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256([]byte(data)))
	path, err := manifest.BlobsPath(digest)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(path, []byte("GGUF"), 0600))
	// Legacy clients check only existence. A size-aware client must repair.
	found, err := client.HeadBlob(t.Context(), digest)
	require.NoError(t, err)
	require.True(t, found)
	found, err = client.HeadBlobWithSize(t.Context(), digest, size)
	require.NoError(t, err)
	require.False(t, found)

	// A bad replacement must leave the previous bytes available for retry.
	require.Error(t, client.CreateBlobWithSize(t.Context(), digest, strings.NewReader(strings.Repeat("x", len(data))), size))
	saved, err := os.ReadFile(path)
	require.NoError(t, err)
	require.Equal(t, "GGUF", string(saved))
	require.NoError(t, client.CreateBlobWithSize(t.Context(), digest, strings.NewReader(data), size))
	found, err = client.HeadBlobWithSize(t.Context(), digest, size)
	require.NoError(t, err)
	require.True(t, found)
	saved, err = os.ReadFile(path)
	require.NoError(t, err)
	require.Equal(t, data, string(saved))
}

func TestLocalBlobPublication(t *testing.T) {
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "0")
	s := &Server{}
	route := gin.New()
	route.POST("/api/blobs/:digest", s.CreateBlobHandler)
	const payload = "verified weights"
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256([]byte(payload)))
	post := func(digest, body string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		route.ServeHTTP(w, httptest.NewRequest("POST", "/api/blobs/"+digest, strings.NewReader(body)))
		return w
	}
	t.Run("wrong hash never published", func(t *testing.T) {
		t.Setenv("OLLAMA_MODELS", t.TempDir())
		require.Equal(t, http.StatusBadRequest, post(digest, "wrong weights").Code)
		dir, err := manifest.BlobsPath("")
		require.NoError(t, err)
		files, err := os.ReadDir(dir)
		require.NoError(t, err)
		require.Empty(t, files)
	})
	t.Run("different spelling", func(t *testing.T) {
		t.Setenv("OLLAMA_MODELS", t.TempDir())
		alt := "sha256-" + strings.ToUpper(digest[7:])
		require.Equal(t, http.StatusCreated, post(alt, payload).Code)
		require.Equal(t, http.StatusOK, headBlobRequest(t, s, alt).Code)
		require.Equal(t, http.StatusOK, post(digest, payload).Code)
	})
	t.Run("interrupted verification", func(t *testing.T) {
		t.Setenv("OLLAMA_MODELS", t.TempDir())
		path, err := manifest.BlobsPath(digest)
		require.NoError(t, err)
		bad := strings.Repeat("x", len(payload))
		require.NoError(t, os.WriteFile(path, []byte(bad), 0600))
		require.NoError(t, markBlobVerificationPending(digest))
		require.Equal(t, http.StatusNotFound, headBlobRequest(t, s, digest).Code)
		require.Equal(t, http.StatusBadRequest, post(digest, "invalid").Code)
		content, err := os.ReadFile(path)
		require.NoError(t, err)
		require.Equal(t, bad, string(content))
		require.Equal(t, http.StatusCreated, post(digest, payload).Code)
		content, err = os.ReadFile(path)
		require.NoError(t, err)
		require.Equal(t, payload, string(content))
		pending, err := blobVerificationPending(digest)
		require.NoError(t, err)
		require.False(t, pending)
	})
	t.Run("pending valid blob survives", func(t *testing.T) {
		t.Setenv("OLLAMA_MODELS", t.TempDir())
		require.Equal(t, http.StatusCreated, post(digest, payload).Code)
		require.NoError(t, markBlobVerificationPending(digest))
		require.Equal(t, http.StatusOK, headBlobRequest(t, s, digest).Code)
		pending, err := blobVerificationPending(digest)
		require.NoError(t, err)
		require.False(t, pending)
		require.Equal(t, http.StatusOK, post(digest, "old client").Code)
		content, err := os.ReadFile(filepath.Join(os.Getenv("OLLAMA_MODELS"), "blobs", "sha256-"+digest[7:]))
		require.NoError(t, err)
		require.Equal(t, payload, string(content))
	})
	t.Run("truncated on disk", func(t *testing.T) {
		t.Setenv("OLLAMA_MODELS", t.TempDir())
		path, err := manifest.BlobsPath(digest)
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(path, []byte("truncated"), 0600))
		// The desktop decides whether to send a replacement from this HEAD.
		head := headBlobRequest(t, s, digest)
		require.Equal(t, http.StatusOK, head.Code)
		require.Equal(t, "9", head.Header().Get("Content-Length"))
		require.Equal(t, http.StatusCreated, post(digest, payload).Code)
		require.Equal(t, fmt.Sprint(len(payload)), headBlobRequest(t, s, digest).Header().Get("Content-Length"))
		content, err := os.ReadFile(path)
		require.NoError(t, err)
		require.Equal(t, payload, string(content))
	})
	t.Run("direct create checks pending uploads", func(t *testing.T) {
		t.Setenv("OLLAMA_MODELS", t.TempDir())
		path, err := manifest.BlobsPath(digest)
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(path, []byte("incomplete"), 0600))
		require.NoError(t, markBlobVerificationPending(digest))
		for _, r := range []api.CreateRequest{{Model: "test", Files: map[string]string{"x.gguf": digest}}, {Model: "test", DraftFiles: map[string]string{"aux.gguf": digest}}} {
			resp := createRequest(t, s.CreateHandler, r)
			require.Equal(t, http.StatusBadRequest, resp.Code)
			require.Contains(t, resp.Body.String(), "digest mismatch")
		}
	})
}
