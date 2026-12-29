package server

import (
	"bytes"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/klauspost/compress/zstd"
	"github.com/stretchr/testify/require"
)

func TestCompressedInferenceReservation(t *testing.T) {
	enc, err := zstd.NewWriter(nil, zstd.WithEncoderConcurrency(1))
	require.NoError(t, err)
	defer enc.Close()
	body := []byte("{\"model\":\"local\",\"input\":\"" + strings.Repeat("A", 1024) + "\"}")
	wire := enc.EncodeAll(body, nil)
	require.Less(t, len(wire), 128)
	for _, tc := range []struct {
		path, encoding string
		chunked, over  bool
	}{
		{"/v1/chat/completions", "zstd", false, false},
		{"/v1/chat/completions", "zstd", false, true},
		{"/v1/messages", "zstd", true, false},
		{"/v1/embeddings", "zstd", false, false},
		{"/v1/responses", "ZSTD", true, false},
		{"/v1/responses", "zstd", false, true},
		{"/v1/responses/compact", "zstd", true, true},
	} {
		t.Run(tc.path+"/"+tc.encoding+"/"+strconv.FormatBool(tc.over), func(t *testing.T) {
			s := &Server{}
			a := s.requestAdmission()
			a.limits = admissionLimits()
			a.limits.BodyBytes = 4096
			a.limits.MemoryBytes = inferenceInputWeight(2048)
			if tc.path == "/v1/embeddings" {
				a.limits.MemoryBytes += 3 * a.limits.OutputBytes
			}
			if tc.over {
				a.limits.BodyBytes = 128
			}
			r := gin.New()
			r.Use(s.inferenceGuard())
			r.Use(func(c *gin.Context) {
				if !tc.over {
					require.Equal(t, a.limits.MemoryBytes, a.bytes, "must reserve before decompression")
				}
				c.Next()
			})
			if tc.path == "/v1/responses" {
				r.Use(s.responsesCompactionMiddleware())
			}
			if tc.path == "/v1/responses/compact" {
				r.POST(tc.path, s.ResponsesCompactHandler)
			} else {
				r.POST(tc.path, cloudPassthroughMiddleware("test"), func(c *gin.Context) {
					if tc.over {
						t.Error("oversized decoded request reached inference")
						return
					}
					data, err := io.ReadAll(c.Request.Body)
					require.NoError(t, err)
					require.Equal(t, body, data)
					require.Empty(t, c.GetHeader("Content-Encoding"))
					require.Equal(t, int64(len(data)), c.Request.ContentLength)
					require.Equal(t, strconv.Itoa(len(data)), c.GetHeader("Content-Length"))
					want := inferenceInputWeight(int64(len(body)))
					if tc.path == "/v1/embeddings" {
						require.NoError(t, shrinkEmbeddingReservation(c, 16))
						want = inferenceInputWeight(2048) + 3*16
					}
					require.Equal(t, want, a.bytes)
					c.Status(204)
				})
			}
			req := httptest.NewRequest("POST", tc.path, bytes.NewReader(wire))
			req.Header.Set("Content-Encoding", tc.encoding)
			if tc.chunked {
				req.ContentLength = -1
			}
			rec := httptest.NewRecorder()
			r.ServeHTTP(rec, req)
			expected := 204
			if tc.over {
				expected = http.StatusRequestEntityTooLarge
			}
			require.Equal(t, expected, rec.Code, rec.Body.String())
			require.Zero(t, a.bytes)
			require.Zero(t, a.active)
		})
	}
}

func TestCompressedRequestReplayRetainsEncoding(t *testing.T) {
	dir := t.TempDir()
	logger := &inferenceRequestLogger{dir: dir}
	route := "/v1/chat/completions"
	r := gin.New()
	r.POST(route, logger.middleware(route), cloudPassthroughMiddleware("test"), func(c *gin.Context) { c.Status(204) })
	enc, err := zstd.NewWriter(nil, zstd.WithEncoderConcurrency(1))
	require.NoError(t, err)
	defer enc.Close()
	wire := enc.EncodeAll([]byte("{\"model\":\"local\"}"), nil)
	req := httptest.NewRequest("POST", route, bytes.NewReader(wire))
	req.Header.Set("Content-Encoding", "zstd")
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, req)
	require.Equal(t, 204, rec.Code)
	for pattern, check := range map[string][]byte{"*_request.sh": []byte("Content-Encoding: zstd"), "*_body.json": wire} {
		files, err := filepath.Glob(filepath.Join(dir, pattern))
		require.NoError(t, err)
		require.Len(t, files, 1)
		data, err := os.ReadFile(files[0])
		require.NoError(t, err)
		require.True(t, bytes.Contains(data, check), pattern)
	}
}
