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

func TestVideoSourceCleanupChecksOwnership(t *testing.T) {
	for _, mode := range []string{"direct", "recovery", "last job", "foreign metadata", "missing metadata", "damaged metadata"} {
		t.Run(mode, func(t *testing.T) {
			_, v, router, _, _ := newImageTestService(t)
			path := preparedVideoFixture(t, v.root, "clip")
			fi, err := os.Stat(path)
			require.NoError(t, err)
			require.NoError(t, writeImageJSON(path+".json", map[string]any{
				"id": "clip", "frames": 48, "width": 512, "height": 512,
				"bytes": fi.Size(), "modified_ns": fi.ModTime().UnixNano(),
			}))
			if mode == "last job" {
				v.jobs = []*imageJob{pausedVideoFixture(v.root, "paused", "clip")}
				require.NoError(t, v.detachVideoSource("clip"))
			}
			want := "clip"
			switch mode {
			case "foreign metadata":
				require.NoError(t, writeImageJSON(path+".json", map[string]string{"id": "other"}))
			case "missing metadata":
				require.NoError(t, os.Remove(path+".json"))
			case "damaged metadata":
				require.NoError(t, os.WriteFile(path+".json", []byte("{"), 0600))
			default:
				want = "data"
				require.NoError(t, os.WriteFile(path, []byte(want), 0600))
				require.NoError(t, os.Chtimes(path, time.Unix(42, 0), time.Unix(42, 0)))
			}
			switch mode {
			case "last job":
				require.Equal(t, 200, imageTestHTTP(router, "DELETE", "/api/videos/jobs/paused/history", nil, "").Code)
			case "recovery", "missing metadata":
				require.NoError(t, os.WriteFile(path+".detached", nil, 0600))
				v.recoverDetachedVideoSources()
			default:
				require.Equal(t, 409, imageTestHTTP(router, "DELETE", "/api/videos/sources/clip", nil, "").Code)
				require.NoFileExists(t, path+".detached")
			}
			body, err := os.ReadFile(path)
			require.NoError(t, err)
			require.Equal(t, want, string(body))
			if mode != "missing metadata" {
				require.FileExists(t, path+".json")
			}
		})
	}
}

func TestVideoSourceInterruptedCleanupFinishes(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	for _, id := range []string{"metadata", "marker"} {
		path := preparedVideoFixture(t, v.root, id)
		require.NoError(t, os.Remove(path))
		if id == "marker" {
			require.NoError(t, os.Remove(path+".json"))
		}
		require.NoError(t, os.WriteFile(path+".detached", nil, 0600))
		v.recoverDetachedVideoSources()
		require.NoFileExists(t, path+".detached")
		require.NoFileExists(t, path+".json")
	}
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
