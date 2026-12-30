package server

import (
	"bytes"
	"context"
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

type failedVideoFlush struct {
	*httptest.ResponseRecorder
	deadline time.Time
	bounded  bool
}

func (w *failedVideoFlush) SetWriteDeadline(d time.Time) error {
	w.deadline = d
	return nil
}

func (w *failedVideoFlush) FlushError() error {
	w.bounded = w.deadline.After(time.Now())
	return io.ErrClosedPipe
}

func TestVideoSourceProgressFlushStopsBeforeConversion(t *testing.T) {
	s, v, router, _, _ := newImageTestService(t)
	t.Setenv("PATH", t.TempDir())
	w := &failedVideoFlush{ResponseRecorder: httptest.NewRecorder()}
	r := httptest.NewRequest(http.MethodPost, "/api/videos/sources", bytes.NewReader([]byte("upload")))
	router.ServeHTTP(w, r)
	require.True(t, w.bounded)
	require.JSONEq(t, `{"progress":0}`, w.Body.String())
	require.NoError(t, s.prepareMediaShutdown(true, "idle"))
	entries, err := os.ReadDir(filepath.Join(v.root, "video-inputs"))
	require.NoError(t, err)
	require.Empty(t, entries)
}

func TestVideoSourceCancelledUploadPreservesReplacement(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	t.Setenv("PATH", t.TempDir())
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	var path string
	w := videoGalleryTestWriter{httptest.NewRecorder(), func() {
		cancel()
		dir := filepath.Join(v.root, "video-inputs")
		entries, err := os.ReadDir(dir)
		require.NoError(t, err)
		require.Len(t, entries, 1)
		path = filepath.Join(dir, entries[0].Name())
		info, err := os.Stat(path)
		require.NoError(t, err)
		require.NoError(t, os.Rename(path, path+".saved"))
		require.NoError(t, os.WriteFile(path, []byte("second"), 0600))
		require.NoError(t, os.Chtimes(path, info.ModTime(), info.ModTime()))
	}}
	r := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/videos/sources", bytes.NewReader([]byte("upload")))
	router.ServeHTTP(w, r)
	data, err := os.ReadFile(path)
	require.NoError(t, err)
	require.Equal(t, "second", string(data))
}

func TestVideoSourceFailedAcknowledgementChecksOwnership(t *testing.T) {
	for _, mode := range []string{"unclaimed", "paused", "replaced", "cancelled"} {
		t.Run(mode, func(t *testing.T) {
			_, v, _, _, _ := newImageTestService(t)
			meta := imagegen.VideoSource{ID: "clip", Width: 64, Height: 64, Frames: 48}
			file := v.sourcePath(meta.ID)
			require.NoError(t, os.MkdirAll(filepath.Dir(file), 0700))
			require.NoError(t, os.WriteFile(file, []byte("original"), 0600))
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			if mode == "cancelled" {
				cancel()
			}
			err := v.publishVideoSource(ctx, meta, func(message gin.H) error {
				require.NotEqual(t, "cancelled", mode)
				require.Equal(t, meta, message["source"])
				got, err := v.preparedVideoSource(meta.ID)
				require.NoError(t, err)
				require.Equal(t, meta, got)
				switch mode {
				case "paused":
					v.jobs = []*imageJob{pausedVideoFixture(v.root, "owner", meta.ID)}
				case "replaced":
					require.NoError(t, os.WriteFile(file, []byte("replacement"), 0600))
				}
				return io.ErrClosedPipe
			})
			if mode == "cancelled" {
				require.ErrorIs(t, err, context.Canceled)
			} else {
				require.NoError(t, err)
			}
			switch mode {
			case "paused":
				require.FileExists(t, file+".detached")
				require.FileExists(t, file+".json")
				require.FileExists(t, file)
				v.jobs = nil
				v.releaseVideoSourceLocked(meta.ID)
			case "replaced":
				data, err := os.ReadFile(file)
				require.NoError(t, err)
				require.Equal(t, "replacement", string(data))
				require.NoFileExists(t, file+".detached")
				return
			}
			for _, suffix := range []string{"", ".json", ".detached"} {
				require.NoFileExists(t, file+suffix)
			}
		})
	}
}

func TestVideoSourceJobCompletionWaitsForVideoJournal(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	file := preparedVideoFixture(t, v.root, "clip")
	v.videoDeleteOpen = true
	require.NoError(t, v.detachVideoSource("clip"))
	v.releaseFinishedVideoInputsLocked(pausedVideoFixture(v.root, "finished", "clip"))
	require.FileExists(t, file)
	require.FileExists(t, file+".detached")
	require.NoError(t, v.recoverVideoDeletionLocked())
	require.NoFileExists(t, file)
	require.NoFileExists(t, file+".detached")
}
