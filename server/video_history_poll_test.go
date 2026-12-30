package server

import (
	"context"
	"encoding/json"
	"io"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestMiniMaxHistoryPollKeepsSnapshotAndWireFormat(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	older := &imageJob{
		Kind: "video", ID: "old", RequestID: "one", Status: "paused",
		Video: &imagegen.VideoOptions{WindowPrompts: []string{"river\n", "sky & sea"}},
	}
	newer := &imageJob{
		Kind: "video", ID: "new", RequestID: "two", Status: "paused",
		Video: &imagegen.VideoOptions{Story: strings.Repeat("<scene>\n", 2048)},
	}
	v.jobs = []*imageJob{older, newer}
	v.videoRevision = 1<<63 + 17
	want, err := json.Marshal(map[string]any{
		"gallery_revision": v.videoRevision,
		"jobs":             []*imageJob{newer, older},
	})
	require.NoError(t, err)
	w := videoGalleryTestWriter{httptest.NewRecorder(), func() {
		require.True(t, v.mu.TryLock(), "writing a storyboard must not block progress updates")
		older.Video.WindowPrompts[0] = "updated"
		v.mu.Unlock()
	}}
	router.ServeHTTP(w, httptest.NewRequest("GET", "/api/videos/jobs", nil))
	require.Equal(t, 200, w.Code)
	require.Equal(t, want, w.Body.Bytes())

	empty := imageTestHTTP(router, "GET", "/api/videos/jobs?queue=true&request_id=missing", nil, "")
	require.Equal(t, 200, empty.Code)
	require.Equal(t, `{"gallery_revision":9223372036854775825,"jobs":[],"media_busy":false,"queue_complete":false}`, empty.Body.String())
}

type videoHistoryWriter func([]byte) (int, error)

func (write videoHistoryWriter) Write(p []byte) (int, error) { return write(p) }

func TestVideoHistoryStopsBeforeNextStoryboard(t *testing.T) {
	response := videoJobsResponse{Jobs: []*imageJob{
		{Video: &imagegen.VideoOptions{Story: strings.Repeat("x", 16<<10)}},
		{Video: &imagegen.VideoOptions{Story: "next storyboard"}},
	}}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	var received strings.Builder
	err := response.writeHistory(ctx, videoHistoryWriter(func(p []byte) (int, error) {
		cancel()
		return received.Write(p)
	}))
	require.ErrorIs(t, err, context.Canceled)
	require.NotZero(t, received.Len())
	require.NotContains(t, received.String(), "next storyboard")

	err = response.writeHistory(t.Context(), videoHistoryWriter(func([]byte) (int, error) {
		return 0, io.ErrClosedPipe
	}))
	require.ErrorIs(t, err, io.ErrClosedPipe)
}
