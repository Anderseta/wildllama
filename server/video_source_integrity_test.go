package server

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestVideoSourceCancelledBodyReleasesSlot(t *testing.T) {
	s, v, router, _, _ := newImageTestService(t)
	reader, writer := io.Pipe()
	defer writer.Close()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	r := httptest.NewRequestWithContext(ctx, "POST", "/api/videos/sources", reader)
	r.ContentLength = 1024
	done := make(chan struct{})
	go func() {
		defer close(done)
		router.ServeHTTP(httptest.NewRecorder(), r)
	}()
	_, err := writer.Write([]byte("partial"))
	require.NoError(t, err)
	cancel()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		writer.Close()
		<-done
		t.Fatal("cancelled upload did not release video preparation")
	}
	require.NoError(t, s.prepareMediaShutdown(true, "idle"))
	files, err := os.ReadDir(filepath.Join(v.root, "video-inputs"))
	require.NoError(t, err)
	require.Empty(t, files)
}

func TestVideoSourceStalledUploadReleasesSlot(t *testing.T) {
	s, v, router, _, _ := newImageTestService(t)
	reader, writer := io.Pipe()
	require.NoError(t, writer.CloseWithError(os.ErrDeadlineExceeded))
	r := httptest.NewRequest("POST", "/api/videos/sources", reader)
	r.ContentLength = 1024
	w := httptest.NewRecorder()
	router.ServeHTTP(w, r)
	require.Equal(t, http.StatusRequestTimeout, w.Code)
	require.NoError(t, s.prepareMediaShutdown(true, "idle"))
	files, err := os.ReadDir(filepath.Join(v.root, "video-inputs"))
	require.NoError(t, err)
	require.Empty(t, files)
}

func TestVideoSourceDetectsChangedPreviewBeforePlaybackAndResume(t *testing.T) {
	_, v, router, events, _ := newImageTestService(t)
	v.workerStarted = true
	job := pausedVideoFixture(v.root, "attempt", "clip")
	v.jobs = []*imageJob{job}
	path := preparedVideoFixture(t, v.root, "clip")
	fi, err := os.Stat(path)
	require.NoError(t, err)
	require.NoError(t, writeImageJSON(path+".json", map[string]any{
		"id": "clip", "frames": job.Video.History.Frames, "width": job.Generation.Profile.Width,
		"height": job.Generation.Profile.Height, "bytes": fi.Size(), "modified_ns": fi.ModTime().UnixNano(),
	}))
	preview := func() *httptest.ResponseRecorder {
		r := httptest.NewRequest("GET", "/api/videos/sources/clip", nil)
		r.Header.Set("Range", "bytes=1-2")
		w := httptest.NewRecorder()
		router.ServeHTTP(w, r)
		return w
	}
	w := preview()
	require.Equal(t, http.StatusPartialContent, w.Code)
	require.Equal(t, "li", w.Body.String())
	require.NoError(t, os.Truncate(path, 2))
	_, err = v.preparedVideoSource("clip")
	require.Error(t, err)
	require.Equal(t, http.StatusNotFound, preview().Code)
	code, _ := v.resumeVideo(job.ID)
	require.Equal(t, http.StatusConflict, code)
	require.Same(t, job, v.jobs[0])
	require.Empty(t, v.queue)
	require.Empty(t, events.snapshot())
	require.NoError(t, os.WriteFile(path, []byte("data"), 0600))
	old := fi.ModTime().Add(-time.Hour)
	require.NoError(t, os.Chtimes(path, old, old))
	_, err = v.preparedVideoSource("clip")
	require.Error(t, err)
}

type brokenPreparationWriter struct {
	*httptest.ResponseRecorder
	writes int
}

func (w *brokenPreparationWriter) Write(_ []byte) (int, error) {
	w.writes++
	return 0, errors.New("reader disconnected")
}

func TestVideoSourceEarlyDisconnectStopsBeforeConversion(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	t.Setenv("PATH", t.TempDir())
	r := httptest.NewRequest("POST", "/api/videos/sources", bytes.NewReader(make([]byte, 64)))
	w := &brokenPreparationWriter{ResponseRecorder: httptest.NewRecorder()}
	router.ServeHTTP(w, r)
	require.Equal(t, 1, w.writes)
	require.False(t, w.Flushed)
	entries, err := os.ReadDir(filepath.Join(v.root, "video-inputs"))
	require.NoError(t, err)
	require.Empty(t, entries)
}
