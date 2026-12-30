package server

import (
	"bytes"
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestVideoPlaybackRepeatedRangesVerifyRecordAndOutput(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	clip := *integrityClip(t, v, "ranges").VideoFile
	path := v.videoRecordPath(clip.ID)
	record := storedVideo{videoRecord: clip, Details: &videoDetails{Story: strings.Repeat("long story ", 2048)}}
	require.NoError(t, writeImageJSON(path, record))
	endpoint := "/api/videos/files/" + clip.ID

	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	stopped := httptest.NewRecorder()
	router.ServeHTTP(stopped, httptest.NewRequestWithContext(ctx, "GET", endpoint, nil))
	require.Empty(t, stopped.Body.Bytes())
	require.Nil(t, v.videoPlayback.scratch)

	require.Equal(t, http.StatusOK, imageTestHTTP(router, "HEAD", endpoint, nil, "").Code)
	scratch := v.videoPlayback.scratch
	require.NotEmpty(t, scratch)
	require.Equal(t, clip, v.videoPlayback.record)
	for _, part := range []struct{ span, expected string }{{"0-4", "video"}, {"6-", "fixture"}} {
		req := httptest.NewRequest("GET", endpoint, nil)
		req.Header.Set("Range", "bytes="+part.span)
		reply := httptest.NewRecorder()
		router.ServeHTTP(reply, req)
		require.Equal(t, http.StatusPartialContent, reply.Code)
		require.Equal(t, part.expected, reply.Body.String())
		require.Same(t, &scratch[0], &v.videoPlayback.scratch[0])
		require.True(t, bytes.Equal(scratch, make([]byte, len(scratch))), "story retained after playback")
	}

	// Identical content under a different ID must still fail ownership checks.
	data, err := os.ReadFile(path)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(v.videoRecordPath("other"), data, 0600))
	require.Equal(t, http.StatusNotFound, imageTestHTTP(router, "GET", "/api/videos/files/other", nil, "").Code)

	// Even a same-size record with the original timestamp can be corrupt.
	info, err := os.Stat(path)
	require.NoError(t, err)
	damaged := bytes.Clone(data)
	damaged[len(damaged)-1] = '{'
	require.NoError(t, os.WriteFile(path, damaged, 0600))
	require.NoError(t, os.Chtimes(path, info.ModTime(), info.ModTime()))
	require.Equal(t, http.StatusNotFound, imageTestHTTP(router, "GET", endpoint, nil, "").Code)
	require.True(t, bytes.Equal(scratch, make([]byte, len(scratch))))
	require.NoError(t, os.WriteFile(path, data, 0600))
	require.NoError(t, os.WriteFile(clip.Path, []byte("truncated"), 0600))
	require.Equal(t, http.StatusNotFound, imageTestHTTP(router, "GET", endpoint, nil, "").Code)
}

func TestVideoPlaybackCacheLimitsAndFallback(t *testing.T) {
	v := &imageService{root: t.TempDir()}
	record := storedVideo{videoRecord: videoRecord{ID: "clip", Path: filepath.Join(v.root, "clip", "video.webm")}}
	path := v.videoRecordPath(record.ID)
	require.NoError(t, writeImageJSON(path, record))
	_, err := v.readVideoPlayback(record.ID)
	require.NoError(t, err)
	require.Nil(t, v.videoPlayback.scratch)

	record.AttentionUsed = strings.Repeat("a", 32<<10)
	require.NoError(t, writeImageJSON(path, record))
	summary, err := v.readVideoPlayback(record.ID)
	require.NoError(t, err)
	require.Equal(t, record, summary)
	require.Empty(t, v.videoPlayback.record.ID)

	record.AttentionUsed = ""
	record.Details = &videoDetails{Story: strings.Repeat("b", 32<<10)}
	require.NoError(t, writeImageJSON(path, record))
	v.videoPlayback.mu.Lock()
	defer v.videoPlayback.mu.Unlock()
	summary, err = v.readVideoPlayback(record.ID)
	require.NoError(t, err)
	require.Equal(t, record.videoRecord, summary.videoRecord)
	require.Nil(t, summary.Details)
	require.Empty(t, v.videoPlayback.record.ID)
}

func BenchmarkVideoPlaybackRecord(b *testing.B) {
	v := &imageService{root: b.TempDir()}
	record := storedVideo{
		videoRecord: videoRecord{ID: "clip", Path: filepath.Join(v.root, "clip", "video.webm")},
		Details:     &videoDetails{WindowPrompts: []string{strings.Repeat("<", 64<<10)}},
	}
	path := v.videoRecordPath(record.ID)
	require.NoError(b, writeImageJSON(path, record))
	_, err := v.readVideoPlayback(record.ID)
	require.NoError(b, err)
	for _, mode := range []string{"summary", "playback"} {
		b.Run(mode, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				var err error
				if mode == "summary" {
					_, err = v.readVideoFile(record.ID, path)
				} else {
					_, err = v.readVideoPlayback(record.ID)
				}
				if err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
