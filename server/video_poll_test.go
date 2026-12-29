package server

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestVideoPollRequestFingerprintCompatibility(t *testing.T) {
	restore := false
	req := videoJobRequest{
		RequestID: "retry", Prompt: "a\nb <c> & \"d\"", RestoreText: &restore,
		VoiceReference: []byte{0, 1, 2, 255}, WindowPrompts: []string{"rio", "pôr do sol\n"},
	}
	require.Equal(t, imageFingerprint([]any{"video", "i2v", req}), req.fingerprint("i2v", ""))
	for _, recipe := range []string{imagegen.MiniMaxVideoPackageID, imagegen.MiniMaxTinyPackageID} {
		require.Equal(t, imageFingerprint([]any{"video", "t2v", recipe, req}), req.fingerprint("t2v", recipe))
	}
}

func TestVideoPollQueuedConfigOmitsImageProfiles(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	v.workerStarted, v.transferStarted = true, true // Inspect admission without launching a worker.
	v.config.Profiles[0].LoRAs = []imagegen.LoRA{{Path: "unrelated.safetensors"}}
	v.config.MinFreeDiskMiB = 77
	p := defaultMiniMaxVideoProfile()
	path := v.config.Profiles[0].DiffusionModel
	p.Diffusion, p.Encoder, p.VAE, p.AudioVAE = path, path, path, path
	require.NoError(t, writeImageJSON(v.videoProfilePath("t2v", p.Recipe), p))
	endpoint := "?mode=t2v&recipe=" + p.Recipe
	install := imageTestHTTP(router, "POST", "/api/videos/install"+endpoint, []byte(`{"request_id":"install"}`), "application/json")
	require.Equal(t, 202, install.Code, install.Body.String())
	start := imageTestHTTP(router, "POST", "/api/videos/jobs"+endpoint, []byte(`{"request_id":"start","prompt":"sunrise"}`), "application/json")
	require.Equal(t, 202, start.Code, start.Body.String())
	require.Len(t, v.jobs, 2)
	want := v.config
	want.Profiles = nil
	require.Equal(t, want, v.jobs[0].Config)
	want.OutputDir = filepath.Join(want.OutputDir, "videos")
	require.Equal(t, want, v.jobs[1].Config)
	require.Len(t, v.config.Profiles[0].LoRAs, 1)
}

func TestVideoPollJSONAndCancellation(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	job := &imageJob{
		ID: "clip", Kind: "video", RequestID: "request", Status: "failed",
		Video:      &imagegen.VideoOptions{WindowPrompts: []string{"rio\nágua", "<dawn>"}},
		Generation: &imageGenerationSummary{Prompt: "ocean"},
	}
	v.jobs = []*imageJob{job, {Kind: "generate", Status: "running"}}
	v.videoRevision = 17
	for query, view := range map[string]imageJobView{"": videoHistoryView, "?queue=true": videoQueueView, "?request_id=request": jobDetail} {
		want := map[string]any{"jobs": []*imageJob{cloneImageJobViewLocked(job, view)}, "gallery_revision": v.videoRevision}
		if view == videoQueueView {
			want["queue_complete"], want["media_busy"] = true, true
		}
		body, err := json.Marshal(want)
		require.NoError(t, err)
		w := videoGalleryTestWriter{httptest.NewRecorder(), func() {
			require.True(t, v.mu.TryLock(), "a slow poll must not hold the queue lock")
			v.mu.Unlock()
		}}
		router.ServeHTTP(w, httptest.NewRequest("GET", "/api/videos/jobs"+query, nil))
		require.Equal(t, 200, w.Code)
		require.Equal(t, "application/json; charset=utf-8", w.Header().Get("Content-Type"))
		require.Equal(t, body, w.Body.Bytes())
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	w := httptest.NewRecorder()
	router.ServeHTTP(w, httptest.NewRequestWithContext(ctx, "GET", "/api/videos/jobs?queue=true", nil))
	require.Empty(t, w.Body.Bytes())
}

func TestVideoPollRecordBounds(t *testing.T) {
	v := &imageService{root: t.TempDir()}
	r := storedVideo{
		videoRecord: videoRecord{ID: "clip", Path: filepath.Join(v.root, "clip", "video.webm")},
		Details:     &videoDetails{WindowPrompts: []string{strings.Repeat("<", 256<<10)}},
	}
	path := v.videoRecordPath(r.ID)
	require.NoError(t, writeImageJSON(path, r))
	summary, err := v.readVideoFile(r.ID, path)
	require.NoError(t, err)
	require.Equal(t, r.videoRecord, summary.videoRecord)
	require.Nil(t, summary.Details)
	full, err := v.readVideo(r.ID)
	require.NoError(t, err)
	require.Equal(t, r, full)
	data, err := json.Marshal(r.videoRecord)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(path, append(data, []byte("{}")...), 0600))
	_, err = v.readVideoFile(r.ID, path)
	require.Error(t, err, "a valid prefix does not authorize playback or deletion")
	require.NoError(t, os.Truncate(path, (4<<20)+1))
	_, err = v.readVideoFile(r.ID, path)
	require.ErrorContains(t, err, "tamanho")
}
