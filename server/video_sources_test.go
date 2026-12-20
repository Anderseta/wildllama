package server

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"testing"
	"time"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestVideoSourceUploadQueueAndRelease(t *testing.T) {
	for _, tool := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(tool); err != nil {
			t.Skip(tool)
		}
	}
	_, svc, router, _, runner := newImageTestService(t)
	runner.wait = true
	runner.entered = make(chan struct{})
	runner.status = &imagegen.RunnerStatus{Ready: true, MiniMaxVideoWindows: true, MiniMaxVideoHistory: true}
	p := defaultMiniMaxVideoProfile()
	weights := svc.config.Profiles[0].DiffusionModel
	p.Diffusion, p.VAE, p.Encoder, p.AudioVAE = weights, weights, weights, weights
	path := "?mode=i2v&recipe=" + p.Recipe
	body, _ := json.Marshal(p)
	saved := imageTestHTTP(router, "PUT", "/api/videos/config"+path, body, "application/json")
	require.Equal(t, 200, saved.Code, saved.Body.String())
	clip, err := exec.Command("ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=size=326x260:rate=24:duration=2", "-c:v", "libvpx", "-threads", "1", "-f", "webm", "pipe:1").Output()
	require.NoError(t, err)
	res := imageTestHTTP(router, "POST", "/api/videos/sources", clip, "application/octet-stream")
	require.Equal(t, 200, res.Code, res.Body.String())
	require.True(t, res.Flushed)
	lines := bytes.Split(bytes.TrimSpace(res.Body.Bytes()), []byte("\n"))
	var reply struct{ Source imagegen.VideoSource }
	require.NoError(t, json.Unmarshal(lines[len(lines)-1], &reply))
	meta := reply.Source
	require.NotEmpty(t, meta.ID, res.Body.String())
	require.Equal(t, 48, meta.Frames)
	endpoint := "/api/videos/sources/" + meta.ID
	preview := imageTestHTTP(router, "GET", endpoint, nil, "")
	require.Equal(t, 200, preview.Code)
	require.NotEmpty(t, preview.Body.Bytes())
	req := map[string]any{"request_id": "test-history", "prompt": "Lake", "source_id": meta.ID, "include_source": true,
		"extension": imagegen.LongVideoOptions{Enabled: true, Method: "motion", Window: 141, Seconds: 1, Overlap: 22}}
	submit := func() int {
		body, _ := json.Marshal(req)
		r := imageTestHTTP(router, "POST", "/api/videos/jobs"+path, body, "application/json")
		if r.Code != 202 {
			t.Log(r.Body.String())
		}
		return r.Code
	}
	req["input_asset_id"] = "another"
	require.Equal(t, 400, submit())
	delete(req, "input_asset_id")
	require.Equal(t, 202, submit())
	select {
	case <-runner.entered:
	case <-time.After(4 * time.Second):
		t.Fatal(imageTestHTTP(router, "GET", "/api/videos/jobs", nil, "").Body.String())
	}
	require.Equal(t, 320, runner.profile.Width)
	require.Equal(t, 256, runner.profile.Height)
	require.Equal(t, 72, runner.request.Video.PublishedFrames())
	require.Equal(t, svc.sourcePath(meta.ID), runner.request.HistoryFile)
	require.Empty(t, runner.request.ReferenceImages)
	require.Equal(t, 204, imageTestHTTP(router, "DELETE", endpoint, nil, "").Code)
	_, err = os.Stat(runner.request.HistoryFile)
	require.NoError(t, err)
	require.Equal(t, 202, submit())
	imageTestHTTP(router, "POST", "/api/videos/jobs/"+svc.jobs[0].ID+"/cancel", nil, "")
	require.Eventually(t, func() bool { _, err := os.Stat(runner.request.HistoryFile); return os.IsNotExist(err) }, 3*time.Second, 20*time.Millisecond)
	profile, err := svc.loadVideoRecipe("i2v", p.Recipe)
	require.NoError(t, err)
	require.Nil(t, profile.History)
	require.Equal(t, p.Width, profile.Width)
}
