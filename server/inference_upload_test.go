package server

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/stretchr/testify/require"
)

type recordingRequestDeadlines struct {
	*httptest.ResponseRecorder
	reads, writes []time.Time
}

func (w *recordingRequestDeadlines) SetReadDeadline(d time.Time) error {
	w.reads = append(w.reads, d)
	return nil
}
func (w *recordingRequestDeadlines) SetWriteDeadline(d time.Time) error {
	w.writes = append(w.writes, d)
	return nil
}

func TestImageDeletionRejectsInvalidBodyBeforeMutation(t *testing.T) {
	_, v, r, _, _ := newImageTestService(t)
	a := deletionFixture(t, v, "input", "image.png", true)
	v.assets[a.AssetID] = a
	url := "/api/images/assets/" + a.AssetID
	for _, invalid := range []string{"null", "{} []", "{\"typo\":1}", "[]", "{\"session_id\":"} {
		w := imageTestHTTP(r, "DELETE", url, []byte(invalid), "application/json")
		require.Equal(t, 400, w.Code, w.Body.String())
		require.Contains(t, v.assets, a.AssetID)
	}
	w := imageTestHTTP(r, "DELETE", url, []byte("{}"+strings.Repeat(" ", 1<<20)), "application/json")
	require.Equal(t, 413, w.Code, w.Body.String())
	require.Contains(t, v.assets, a.AssetID)
	w = imageTestHTTP(r, "DELETE", url, []byte("{} \n"), "application/json")
	require.Equal(t, 200, w.Code, w.Body.String())
	require.Empty(t, v.assets)
}

func TestPromptUploadDeadlineEndsBeforeGeneration(t *testing.T) {
	const prompt = "{\"model\":\"fixture\"}"
	for _, size := range []int64{int64(len(prompt)), -1, int64(len(prompt) - 1), int64(len(prompt) + 1)} {
		w := &recordingRequestDeadlines{ResponseRecorder: httptest.NewRecorder()}
		r, _ := limitsRouter(func(c *gin.Context) {
			var input map[string]string
			if bindInferenceJSON(c, &input) {
				require.Equal(t, "fixture", input["model"])
				require.GreaterOrEqual(t, len(w.reads), 2)
				require.True(t, w.reads[0].After(time.Now()))
				require.True(t, w.reads[len(w.reads)-1].IsZero())
				require.Empty(t, w.writes)
				c.Status(http.StatusOK)
			}
		})
		req := httptest.NewRequest(http.MethodPost, "/api/chat", strings.NewReader(prompt))
		req.ContentLength = size
		r.ServeHTTP(w, req)
		want := http.StatusOK
		if size >= 0 && size != int64(len(prompt)) {
			want = http.StatusBadRequest
		}
		require.Equal(t, want, w.Code, w.Body.String())
	}
}

type pausedUpload struct {
	io.Reader
	pauses int
}

func (u *pausedUpload) Read(p []byte) (int, error) {
	if u.pauses > 0 {
		u.pauses--
		return 0, nil
	}
	return u.Reader.Read(p)
}

func TestPromptUploadAllowsTransientEmptyRead(t *testing.T) {
	for _, count := range []int{1, 1000} {
		body := &pausedUpload{Reader: strings.NewReader("data"), pauses: count}
		r := &uploadReader{ctx: t.Context(), controller: http.NewResponseController(httptest.NewRecorder()), body: body, remaining: 4}
		b, err := io.ReadAll(r)
		if count == 1 {
			require.NoError(t, err)
			require.Equal(t, "data", string(b))
		} else {
			require.ErrorIs(t, err, io.ErrNoProgress)
		}
	}
}

func TestCancelledPromptReleasesQueueWithoutWaitingForEOF(t *testing.T) {
	s := &Server{}
	s.requestAdmission().limits = admissionLimits()
	router := gin.New()
	router.Use(s.imageInferenceGate(), s.inferenceGuard())
	router.POST("/api/chat", func(c *gin.Context) {
		var input any
		if bindInferenceJSON(c, &input) {
			c.Status(http.StatusOK)
		}
	})
	source, send := io.Pipe()
	defer send.Close()
	defer source.Close()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	req := httptest.NewRequestWithContext(ctx, http.MethodPost, "/api/chat", source)
	done := make(chan int, 1)
	go func() {
		w := httptest.NewRecorder()
		router.ServeHTTP(w, req)
		done <- w.Code
	}()
	_, err := send.Write([]byte("{\"model\":"))
	require.NoError(t, err)
	require.Equal(t, 1, s.requestAdmission().snapshot()["active"])
	cancel()
	select {
	case code := <-done:
		require.Equal(t, 499, code)
	case <-time.After(2 * time.Second):
		t.Fatal("cancelled request still blocked reading a partial prompt")
	}
	require.Zero(t, s.requestAdmission().snapshot()["reserved_bytes"])
	leaseCtx, stop := context.WithTimeout(t.Context(), time.Second)
	defer stop()
	release, err := s.imageService().gate.exclusive(leaseCtx, "after-chat")
	require.NoError(t, err)
	release()
}
