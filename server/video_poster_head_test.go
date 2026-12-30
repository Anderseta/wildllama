package server

import (
	"bytes"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestVideoGalleryPosterHeadMatchesGet(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	r := videoRecord{ID: "thumb", Frames: 5, Path: filepath.Join(v.root, "out", "thumb", "video.webm")}
	require.NoError(t, os.MkdirAll(filepath.Dir(r.Path), 0700))
	fixture, err := os.ReadFile(filepath.Join("..", "imagegen", "testdata", "wan-five-frames.webm"))
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(r.Path, fixture, 0600))
	require.NoError(t, writeImageJSON(v.videoRecordPath(r.ID), r))
	request := func(method, byteRange string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, "/api/videos/posters/thumb", nil)
		if byteRange != "" {
			req.Header.Set("Range", byteRange)
		}
		w := httptest.NewRecorder()
		router.ServeHTTP(w, req)
		return w
	}
	for _, byteRange := range []string{"", "bytes=1-10", "bytes=-5", "bytes=999999999-"} {
		head, get := request("HEAD", byteRange), request("GET", byteRange)
		require.Equal(t, get.Code, head.Code, byteRange)
		for _, key := range []string{"Content-Length", "Content-Range", "Content-Type", "Last-Modified", "Accept-Ranges"} {
			require.Equal(t, get.Header().Get(key), head.Header().Get(key), "%s %s", byteRange, key)
		}
		if get.Code < 400 {
			require.Empty(t, head.Body.Bytes())
		}
	}

	// Keep block offsets intact but invalidate every VP8 start code.
	broken := bytes.ReplaceAll(fixture, []byte{0x9d, 1, 0x2a}, []byte{0, 1, 0x2a})
	require.NoError(t, os.WriteFile(r.Path, broken, 0600))
	for _, method := range []string{"HEAD", "GET"} {
		require.Equal(t, 422, request(method, "").Code)
	}
}
