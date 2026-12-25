package server

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func preparedVideoFixture(t *testing.T, root, id string) string {
	t.Helper()
	file := filepath.Join(root, "video-inputs", id+".webm")
	require.NoError(t, os.MkdirAll(filepath.Dir(file), 0700))
	require.NoError(t, os.WriteFile(file, []byte("clip"), 0600))
	require.NoError(t, writeImageJSON(file+".json", imagegen.VideoSource{ID: id}))
	return file
}

func pausedVideoFixture(root, id, source string) *imageJob {
	p := defaultMiniMaxVideoProfile()
	p.Long = &imagegen.LongVideoOptions{Enabled: true, Method: "motion", Window: 141, Seconds: 4, Overlap: 22, Resume: true}
	p.History = &imagegen.VideoHistory{ID: source, Frames: 48, Prefix: 22}
	return &imageJob{ID: id, Kind: "video", Status: "paused", Video: &p.VideoOptions, VideoWorkDir: root,
		Generation: &imageGenerationSummary{Profile: p.runtimeProfile("t2v")}}
}

func TestVideoResumeChecksOriginalSourceBeforeRequeue(t *testing.T) {
	_, v, _, events, _ := newImageTestService(t)
	v.workerStarted = true
	job := pausedVideoFixture(v.root, "attempt", "private")
	v.jobs = []*imageJob{job}
	f := preparedVideoFixture(t, v.root, "private")
	require.NoError(t, v.detachVideoSource("private"))
	meta := imagegen.VideoSource{ID: "private", Width: job.Generation.Profile.Width, Height: job.Generation.Profile.Height, Frames: 33}
	require.NoError(t, writeImageJSON(f+".json", meta))
	code, _ := v.resumeVideo(job.ID)
	require.Equal(t, 409, code)
	meta.Frames = job.Video.History.Frames
	require.NoError(t, writeImageJSON(f+".json", meta))
	require.NoError(t, os.Remove(f))
	code, _ = v.resumeVideo(job.ID)
	require.Equal(t, 409, code)
	require.Empty(t, v.queue)
	require.Same(t, job, v.jobs[0])
	require.Empty(t, events.snapshot())
	require.NoError(t, os.WriteFile(f, []byte("restored clip"), 0600))
	code, response := v.resumeVideo(job.ID)
	require.Equal(t, 202, code, response)
	require.Len(t, v.queue, 1)
	require.FileExists(t, f+".detached")
}

func TestVideoSourceDetachedUntilLastPausedAttemptIsDiscarded(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	f := preparedVideoFixture(t, v.root, "shared")
	v.jobs = []*imageJob{pausedVideoFixture(v.root, "first", "shared"), pausedVideoFixture(v.root, "last", "shared")}
	require.True(t, v.jobs[1].canResumeVideo())
	require.Equal(t, 204, imageTestHTTP(router, "DELETE", "/api/videos/sources/shared", nil, "").Code)
	require.FileExists(t, f+".detached")
	require.Equal(t, 204, imageTestHTTP(router, "DELETE", "/api/videos/sources/shared", nil, "").Code)
	require.Equal(t, 200, imageTestHTTP(router, "DELETE", "/api/videos/jobs/first/history", nil, "").Code)
	require.FileExists(t, f)
	require.Equal(t, 200, imageTestHTTP(router, "DELETE", "/api/videos/jobs/last/history", nil, "").Code)
	for _, suffix := range []string{"", ".json", ".detached"} {
		require.NoFileExists(t, f+suffix)
	}
}

func TestVideoSourceDetachedRecovery(t *testing.T) {
	root := t.TempDir()
	t.Setenv("WILDLLAMA_IMAGES_DIR", root)
	s := &Server{}
	t.Cleanup(s.stopImageJobs)
	orphan := preparedVideoFixture(t, root, "orphan")
	paused := preparedVideoFixture(t, root, "paused")
	draft := preparedVideoFixture(t, root, "draft")
	unrecognized := preparedVideoFixture(t, root, "unrecognized")
	require.NoError(t, os.WriteFile(unrecognized+".detached", []byte("unrelated"), 0600))
	for _, f := range []string{orphan, paused} {
		require.NoError(t, os.WriteFile(f+".detached", nil, 0600))
	}
	require.NoError(t, writeImageJSON(filepath.Join(root, "jobs.json"), []*imageJob{pausedVideoFixture(root, "saved", "paused")}))
	v := s.imageService()
	require.NoError(t, v.jobHistoryError)
	require.True(t, v.jobs[0].canResumeVideo())
	require.FileExists(t, paused)
	require.FileExists(t, draft)
	require.Error(t, v.detachVideoSource("unrecognized"))
	require.FileExists(t, unrecognized)
	contents, err := os.ReadFile(unrecognized + ".detached")
	require.NoError(t, err)
	require.Equal(t, "unrelated", string(contents))
	require.NoFileExists(t, orphan)
	require.NoFileExists(t, orphan+".json")
	require.NoFileExists(t, orphan+".detached")
}

func TestVideoSourcePreservedWithUnreadableHistory(t *testing.T) {
	root := t.TempDir()
	t.Setenv("WILDLLAMA_IMAGES_DIR", root)
	s := &Server{}
	t.Cleanup(s.stopImageJobs)
	file := preparedVideoFixture(t, root, "keep")
	detached := preparedVideoFixture(t, root, "detached")
	require.NoError(t, os.WriteFile(detached+".detached", nil, 0600))
	require.NoError(t, os.WriteFile(filepath.Join(root, "jobs.json"), []byte("{"), 0600))
	router := gin.New()
	s.registerVideoRoutes(router)
	require.Equal(t, 500, imageTestHTTP(router, "DELETE", "/api/videos/sources/keep", nil, "").Code)
	require.FileExists(t, file)
	require.FileExists(t, detached)
	require.NoFileExists(t, file+".detached")
}

func TestVideoPreparationShutdown(t *testing.T) {
	s, v, router, _, _ := newImageTestService(t)
	reader, writer := io.Pipe()
	defer writer.Close()
	endpoint := "/api/videos/sources"
	request := httptest.NewRequest("POST", endpoint, reader)
	request.ContentLength = 1024
	served := make(chan struct{})
	go func() {
		defer close(served)
		defer reader.Close()
		router.ServeHTTP(httptest.NewRecorder(), request)
	}()
	_, err := writer.Write([]byte("incomplete"))
	require.NoError(t, err)
	require.ErrorIs(t, s.prepareMediaShutdown(true, "idle"), errMediaBusy)
	stopped := make(chan error, 1)
	go func() { stopped <- s.shutdownMedia() }()
	select {
	case err = <-stopped:
		require.NoError(t, err)
	case <-time.After(5 * time.Second):
		t.Fatal("shutdown blocked on a stalled upload")
	}
	select {
	case <-served:
	case <-time.After(time.Second):
		t.Fatal("handler still reading after shutdown")
	}
	files, err := os.ReadDir(filepath.Join(v.root, "video-inputs"))
	require.NoError(t, err)
	require.Empty(t, files)
	require.Equal(t, 409, imageTestHTTP(router, "POST", endpoint, []byte("closed"), "").Code)
}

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
