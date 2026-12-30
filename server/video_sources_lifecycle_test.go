package server

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestMiniMaxVideoSourceReplacedWhileFlushing(t *testing.T) {
	for _, stage := range []string{"progress", "acknowledgement"} {
		t.Run(stage, func(t *testing.T) {
			_, v, router, _, _ := newImageTestService(t)
			t.Setenv("PATH", t.TempDir())
			dir := filepath.Join(v.root, "video-inputs")
			var path string
			replace := func() {
				info, err := os.Stat(path)
				require.NoError(t, err)
				require.NoError(t, os.Rename(path, path+".original"))
				require.NoError(t, os.WriteFile(path, []byte("second"), 0600))
				require.NoError(t, os.Chtimes(path, info.ModTime(), info.ModTime()))
			}
			if stage == "progress" {
				w := videoGalleryTestWriter{httptest.NewRecorder(), func() {
					files, err := os.ReadDir(dir)
					require.NoError(t, err)
					require.Len(t, files, 1)
					path = filepath.Join(dir, files[0].Name())
					replace()
				}}
				router.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/api/videos/sources", bytes.NewBufferString("upload")))
				require.Contains(t, w.Body.String(), errChangedVideoSource.Error())
			} else {
				meta := imagegen.VideoSource{ID: "clip", Width: 64, Height: 64, Frames: 48}
				path = v.sourcePath(meta.ID)
				require.NoError(t, os.MkdirAll(dir, 0700))
				require.NoError(t, os.WriteFile(path, []byte("upload"), 0600))
				require.NoError(t, v.publishVideoSource(t.Context(), meta, func(gin.H) error {
					replace()
					return io.ErrClosedPipe
				}))
				require.NoFileExists(t, path+".detached")
			}
			data, err := os.ReadFile(path)
			require.NoError(t, err)
			require.Equal(t, "second", string(data))
		})
	}
}

type cancellingVideoPreview struct {
	*httptest.ResponseRecorder
	cancel   context.CancelFunc
	deadline time.Time
	bounded  bool
}

func TestMiniMaxPreparedSourceIdentitySurvivesQueue(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	meta := imagegen.VideoSource{ID: "clip", Width: 64, Height: 64, Frames: 48}
	file := v.sourcePath(meta.ID)
	require.NoError(t, os.MkdirAll(filepath.Dir(file), 0700))
	require.NoError(t, os.WriteFile(file, []byte("original"), 0600))
	require.NoError(t, v.publishVideoSource(t.Context(), meta, func(reply gin.H) error {
		require.Equal(t, meta, reply["source"])
		return nil
	}))
	body, err := os.ReadFile(file + ".json")
	require.NoError(t, err)
	var saved storedVideoSource
	require.NoError(t, json.Unmarshal(body, &saved))
	if saved.Stamp == "" {
		t.Skip("filesystem does not report change stamps")
	}
	got, err := v.preparedVideoSource(meta.ID)
	require.NoError(t, err)
	require.Equal(t, meta, got)
	require.NoError(t, os.Rename(file, file+".old"))
	require.NoError(t, os.WriteFile(file, []byte("replaced"), 0600))
	when := time.Unix(0, saved.ModifiedNS)
	require.NoError(t, os.Chtimes(file, when, when))
	_, err = v.preparedVideoSource(meta.ID)
	require.ErrorIs(t, err, errChangedVideoSource)
	response := httptest.NewRecorder()
	router.ServeHTTP(response, httptest.NewRequest(http.MethodGet, "/api/videos/sources/clip", nil))
	require.Equal(t, http.StatusNotFound, response.Code)
	require.ErrorIs(t, v.detachVideoSource(meta.ID), errChangedVideoSource)
	require.NoError(t, os.WriteFile(file+".detached", nil, 0600))
	v.removeDetachedVideoSource(meta.ID)
	replacement, err := os.ReadFile(file)
	require.NoError(t, err)
	require.Equal(t, "replaced", string(replacement))
}

func (w *cancellingVideoPreview) SetWriteDeadline(d time.Time) error {
	w.deadline = d
	return nil
}

func (w *cancellingVideoPreview) Write(b []byte) (int, error) {
	w.bounded = w.deadline.After(time.Now())
	w.cancel()
	return w.ResponseRecorder.Write(b)
}

func TestMiniMaxVideoSourcePreviewStopsOnCancellation(t *testing.T) {
	for _, mode := range []string{"request", "shutdown"} {
		t.Run(mode, func(t *testing.T) {
			_, v, router, _, _ := newImageTestService(t)
			path := preparedVideoFixture(t, v.root, "clip")
			const size = 128 << 10
			require.NoError(t, os.Truncate(path, size))
			require.NoError(t, writeImageJSON(path+".json", imagegen.VideoSource{ID: "clip", Width: 64, Height: 64, Frames: 48}))
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			w := &cancellingVideoPreview{ResponseRecorder: httptest.NewRecorder(), cancel: cancel}
			if mode == "shutdown" {
				w.cancel = v.shutdownCancel
			}
			router.ServeHTTP(w, httptest.NewRequestWithContext(ctx, http.MethodGet, "/api/videos/sources/clip", nil))
			require.True(t, w.bounded)
			require.True(t, w.deadline.IsZero())
			require.Positive(t, w.Body.Len())
			require.Less(t, w.Body.Len(), size)
			require.NoError(t, v.detachVideoSource("clip"))
			require.NoFileExists(t, path)
		})
	}
}
