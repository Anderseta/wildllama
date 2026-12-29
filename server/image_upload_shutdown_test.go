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

	"github.com/stretchr/testify/require"
)

func TestImageUploadShutdownAndCancelReleaseSlot(t *testing.T) {
	for _, shutdown := range []bool{false, true} {
		name := "client"
		if shutdown {
			name = "server"
		}
		t.Run(name, func(t *testing.T) {
			s, v, router, _, _ := newImageTestService(t)
			src, send := io.Pipe()
			defer send.Close()
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			path := imageUploadURI("pending-image", "my-session")
			req := httptest.NewRequestWithContext(ctx, http.MethodPost, path, src)
			req.Header.Set("Content-Type", "image/png")
			result := make(chan int, 1)
			go func() {
				defer src.Close()
				w := httptest.NewRecorder()
				router.ServeHTTP(w, req)
				result <- w.Code
			}()
			_, err := send.Write([]byte("not-yet-complete"))
			require.NoError(t, err)
			if shutdown {
				require.ErrorIs(t, s.prepareMediaShutdown(true, "idle"), errMediaBusy)
				done := make(chan error, 1)
				go func() { done <- s.shutdownMedia() }()
				select {
				case err := <-done:
					require.NoError(t, err)
				case <-time.After(3 * time.Second):
					t.Fatal("shutdown did not interrupt upload")
				}
			} else {
				cancel()
			}
			select {
			case code := <-result:
				require.Equal(t, 499, code)
			case <-time.After(2 * time.Second):
				t.Fatal("upload reader did not exit")
			}
			require.Empty(t, v.assets)
			entries, err := os.ReadDir(filepath.Join(v.config.OutputDir, "inputs"))
			require.NoError(t, err)
			require.Empty(t, entries)
			got := imageTestHTTP(router, "POST", path, imageUploadFixture(t, 8), "image/png")
			if shutdown {
				require.Equal(t, http.StatusConflict, got.Code)
			} else {
				require.Equal(t, http.StatusCreated, got.Code)
			}
		})
	}
}

func TestImageUploadLengthChecksApplyToRetries(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	path := imageUploadURI("retry-size", "session")
	body := imageUploadFixture(t, 10)
	for _, step := range []struct {
		length int64
		want   int
	}{
		{int64(len(body)) + 1, 400}, {int64(len(body)) - 1, 400}, {-1, 201}, {int64(len(body)) + 1, 400}, {int64(len(body)), 200},
	} {
		req := httptest.NewRequest("POST", path, bytes.NewReader(body))
		req.ContentLength = step.length
		req.Header.Set("Content-Type", "image/png")
		res := httptest.NewRecorder()
		router.ServeHTTP(res, req)
		require.Equal(t, step.want, res.Code, res.Body.String())
	}
	require.Len(t, v.assets, 1)
}
