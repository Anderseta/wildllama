package server

import (
	"context"
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestMediaShutdownRequiresOwningTicketAndLiveRequest(t *testing.T) {
	s, v, r, _, _ := newImageTestService(t)
	post := func(ticket string, cancelled bool) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		req := httptest.NewRequest("POST", "/api/videos/prepare-shutdown", nil)
		req.RemoteAddr = "127.0.0.1:12345"
		req.Header.Set("X-Wildgoose-Shutdown", ticket)
		if cancelled {
			ctx, cancel := context.WithCancel(req.Context())
			cancel()
			req = req.WithContext(ctx)
		}
		r.ServeHTTP(w, req)
		return w
	}
	jobCtx, cancel := context.WithCancel(v.ctx)
	defer cancel()
	post("gone", true)
	require.NoError(t, jobCtx.Err(), "a disconnected client must not stop active work")
	receipt := post("owner", false)
	require.Equal(t, 200, receipt.Code)
	require.JSONEq(t, `{"saved":true,"ticket":"owner"}`, receipt.Body.String())
	require.Equal(t, 409, post("", false).Code)
	require.Equal(t, 409, post("another", false).Code)
	post("owner", true)
	require.True(t, v.closed)
	require.True(t, v.abortMediaShutdown("owner"))
	require.False(t, v.closed)
	require.JSONEq(t, `{"saved":true}`, post("", false).Body.String())
	require.NoError(t, s.shutdownMedia())
}

func TestMediaShutdownCannotConfirmLostPause(t *testing.T) {
	s, v, _, _, _ := newImageTestService(t)
	job := pausedVideoFixture(v.root, "pending", "unused")
	job.Video.History = nil
	job.Status, job.Phase = "running", "sampling"
	v.jobs = []*imageJob{job}
	require.NoError(t, v.persistJobsLocked())
	history := filepath.Join(v.root, "jobs.json")
	recovery := filepath.Join(v.root, "job-state", job.ID+".json")
	require.NoError(t, os.Rename(history, history+".old"))
	require.NoError(t, os.Mkdir(history, 0700))
	require.NoError(t, os.MkdirAll(recovery, 0700))
	now := time.Now().UTC()
	job.Status, job.Phase, job.FinishedAt = "paused", "paused", &now
	v.persistImageJobStateLocked(job)
	require.Contains(t, job.PersistenceError, "recovery record failed")
	require.Error(t, s.prepareMediaShutdown(false, "first"))
	require.False(t, v.closed)
	require.True(t, job.canResumeVideo())
	require.NoError(t, os.Remove(history))
	require.NoError(t, os.Rename(history+".old", history))
	require.NoError(t, s.prepareMediaShutdown(false, "retry"))
	data, err := os.ReadFile(history)
	require.NoError(t, err)
	var jobs []imageJob
	require.NoError(t, json.Unmarshal(data, &jobs))
	require.Len(t, jobs, 1)
	require.True(t, jobs[0].canResumeVideo())
	require.Empty(t, jobs[0].PersistenceError)
	require.True(t, v.abortMediaShutdown("retry"))
}

func TestMediaShutdownFailureReopensAdmission(t *testing.T) {
	s, v, r, _, _ := newImageTestService(t)
	r.Use(s.imageInferenceGate(), s.inferenceGuard())
	for _, p := range []string{"/api/chat", "/api/embed"} {
		r.POST(p, func(c *gin.Context) { c.Status(200) })
	}
	post := func(path string) *httptest.ResponseRecorder {
		w := httptest.NewRecorder()
		req := httptest.NewRequest("POST", path, nil)
		req.RemoteAddr = "127.0.0.1:12345"
		r.ServeHTTP(w, req)
		return w
	}
	if post("/api/chat").Code != 200 || post("/api/embed").Code != 200 {
		t.Fatal("baseline")
	}
	p := defaultMiniMaxVideoProfile()
	p.Long = &imagegen.LongVideoOptions{Enabled: true, Method: "motion", Seconds: 3, Window: 39, Overlap: 22, Resume: true}
	sample := make([]byte, 1024)
	j := &imageJob{ID: "fixture", Kind: "video", Status: "paused", Video: &p.VideoOptions, VideoWorkDir: v.root, Generation: &imageGenerationSummary{Profile: p.runtimeProfile("t2v")}, VoiceDigest: videoVoiceDigest(sample), voiceReference: sample}
	v.jobs = append(v.jobs, j)
	if !j.canResumeVideo() {
		t.Fatal("expected resumable")
	}
	blocker := filepath.Join(v.root, "video-checkpoints")
	if err := os.WriteFile(blocker, []byte("fixture"), 0600); err != nil {
		t.Fatal(err)
	}
	stop := post("/api/videos/prepare-shutdown")
	require.Equal(t, 500, stop.Code)
	require.Equal(t, 200, post("/api/chat").Code)
	require.Equal(t, 200, post("/api/embed").Code)
	require.False(t, v.closed)
	require.True(t, j.canResumeVideo())
	require.Equal(t, sample, j.voiceReference)
	if err := os.Remove(blocker); err != nil {
		t.Fatal(err)
	}
	require.NoError(t, s.prepareMediaShutdown(true, "ticket"))
	require.True(t, v.closed)
	require.False(t, v.abortMediaShutdown("other"))
	require.True(t, v.abortMediaShutdown("ticket"))
	require.Equal(t, 200, post("/api/chat").Code)
	require.True(t, j.canResumeVideo())
	require.Equal(t, 200, post("/api/videos/prepare-shutdown").Code)
}

func TestVideoDeletionScrubsAndRollsBackLockedDay(t *testing.T) {
	_, v, r, _, _ := newImageTestService(t)
	day := "2026-12-10"
	makeJob := func(id string, hour int) *imageJob {
		record := videoRecord{ID: id, Created: time.Date(2026, 12, 10, hour, 0, 0, 0, time.UTC), Path: filepath.Join(v.root, "output", id, "video.webm")}
		if err := os.MkdirAll(filepath.Dir(record.Path), 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(record.Path, []byte("video fixture"), 0600); err != nil {
			t.Fatal(err)
		}
		if err := writeImageJSON(v.videoRecordPath(id), storedVideo{videoRecord: record}); err != nil {
			t.Fatal(err)
		}
		j := &imageJob{ID: id, Kind: "video", RequestID: "req" + id, Status: "completed", Phase: "completed", VideoFile: &record, Video: &imagegen.VideoOptions{WindowPrompts: []string{"sample-script-" + id}}, Generation: &imageGenerationSummary{Prompt: "sample-text-" + id, UserPrompt: "sample-text-" + id, NegativePrompt: "negative-" + id}}
		v.jobs = append(v.jobs, j)
		return j
	}
	j := makeJob("one", 1)
	path := j.VideoFile.Path
	res := imageTestHTTP(r, "DELETE", "/api/videos/records/one", nil, "")
	b, err := os.ReadFile(filepath.Join(v.root, "jobs.json"))
	if err != nil {
		t.Fatal(err)
	}
	_, fileErr := os.Stat(path)
	require.Equal(t, 200, res.Code)
	require.True(t, os.IsNotExist(fileErr))
	for _, secret := range []string{"sample-text-one", "negative-one", "sample-script-one"} {
		require.NotContains(t, string(b), secret)
	}
	require.Contains(t, string(b), "reqone")
	old := makeJob("two", 2).VideoFile.Path
	recent := makeJob("three", 3).VideoFile.Path
	if err := v.loadVideoGalleryLocked(); err != nil {
		t.Fatal(err)
	}
	token := videoDayToken(day, "UTC", v.dayVideosLocked(day, time.UTC))
	if runtime.GOOS == "windows" {
		f, err := os.Open(old)
		if err != nil {
			t.Fatal(err)
		}
		res = imageTestHTTP(r, "DELETE", "/api/videos/gallery?tz=UTC&day="+day+"&token="+token, nil, "")
		f.Close()
		_, one := os.Stat(recent)
		_, two := os.Stat(old)
		require.Equal(t, 409, res.Code)
		require.NoError(t, one)
		require.NoError(t, two)
		require.FileExists(t, v.videoRecordPath("three"))
		require.NoFileExists(t, v.videoDeletionPath())
	}
	require.Equal(t, 200, imageTestHTTP(r, "DELETE", "/api/videos/gallery?tz=UTC&day="+day+"&token="+token, nil, "").Code)
	require.NoFileExists(t, recent)
	require.NoFileExists(t, old)
}

func TestMediaShutdownGuardPreservesActiveVideo(t *testing.T) {
	s, svc, r, _, runner := newImageTestService(t)
	runner.wait = true
	runner.entered = make(chan struct{})
	runner.status = &imagegen.RunnerStatus{Ready: true, MiniMaxLiveProjection: true, MiniMaxNormalProjection: true}
	p := defaultMiniMaxVideoProfile()
	weights := svc.config.Profiles[0].DiffusionModel
	p.Diffusion, p.VAE, p.Encoder, p.AudioVAE = weights, weights, weights, weights
	path := "?mode=t2v&recipe=" + p.Recipe
	data, _ := json.Marshal(p)
	res := imageTestHTTP(r, "PUT", "/api/videos/config"+path, data, "application/json")
	if res.Code != 200 {
		t.Fatal(res.Body.String())
	}
	req, _ := json.Marshal(map[string]string{"request_id": "normal", "prompt": "test"})
	res = imageTestHTTP(r, "POST", "/api/videos/jobs"+path, req, "application/json")
	if res.Code != 202 {
		t.Fatal(res.Body.String())
	}
	select {
	case <-runner.entered:
	case <-time.After(3 * time.Second):
		t.Fatal("runner")
	}
	require.ErrorIs(t, s.prepareMediaShutdown(true, "profile"), errMediaBusy)
	svc.mu.Lock()
	running := !svc.closed && svc.jobs[0].Status == "running" && svc.jobs[0].ctx.Err() == nil
	svc.mu.Unlock()
	require.True(t, running)
	receipt := imageTestHTTP(r, "GET", "/api/videos/jobs?request_id=normal", nil, "")
	require.Equal(t, 200, receipt.Code)
	require.Contains(t, receipt.Body.String(), "normal")
	require.NotContains(t, imageTestHTTP(r, "GET", "/api/videos/jobs?request_id=other", nil, "").Body.String(), "normal")
	require.NoError(t, s.shutdownMedia())
}

func TestVideoDeletionRecovery(t *testing.T) {
	for _, commit := range []bool{false, true} {
		_, v, _, _, _ := newImageTestService(t)
		id := "interrupted"
		tx := videoDeletion{Token: "stage", IDs: []string{id}, Committed: commit}
		record := videoRecord{ID: id, Path: filepath.Join(v.root, "out", id, "video.webm")}
		require.NoError(t, os.MkdirAll(filepath.Dir(record.Path), 0700))
		require.NoError(t, os.WriteFile(record.Path+".stage", []byte("fixture"), 0600))
		require.NoError(t, writeImageJSON(v.videoRecordPath(id)+".stage", storedVideo{videoRecord: record}))
		require.NoError(t, writeImageJSON(v.videoDeletionPath(), tx))
		v.videoDeleteOpen = true
		require.NoError(t, v.recoverVideoDeletionLocked())
		require.NoFileExists(t, v.videoDeletionPath())
		require.NoFileExists(t, record.Path+".stage")
		if commit {
			require.NoFileExists(t, record.Path)
			require.NoFileExists(t, v.videoRecordPath(id))
		} else {
			require.FileExists(t, record.Path)
			require.FileExists(t, v.videoRecordPath(id))
		}
	}
}

func TestMediaShutdownGuardPreservesReader(t *testing.T) {
	s, v, _, _, _ := newImageTestService(t)
	release, err := v.gate.reader(context.Background())
	require.NoError(t, err)
	require.ErrorIs(t, s.prepareMediaShutdown(true, "test"), errMediaBusy)
	release()
	require.NoError(t, s.prepareMediaShutdown(true, "test"))
	require.True(t, v.abortMediaShutdown("test"))
}

func TestVideoClearedHistoryPurgesPrivateFields(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	job := &imageJob{ID: "cleared", RequestID: "previous", Kind: "video", Status: "failed",
		Generation: &imageGenerationSummary{Prompt: "private prompt"}, Video: &imagegen.VideoOptions{Story: "private story"}}
	v.jobs = []*imageJob{job}
	state := filepath.Join(v.root, "job-state", job.ID+".json")
	require.NoError(t, writeImageJSON(state, job))
	code, _ := v.clearVideoHistory(job.ID)
	require.Equal(t, 200, code)
	require.NoFileExists(t, state)
	data, err := os.ReadFile(filepath.Join(v.root, "jobs.json"))
	require.NoError(t, err)
	require.NotContains(t, string(data), "private")
	require.Contains(t, string(data), "previous")
	code, _ = v.clearVideoHistory(job.ID)
	require.Equal(t, 200, code)
}

func TestMediaShutdownQueueAndEffectiveModelLimit(t *testing.T) {
	s, v, r, _, _ := newImageTestService(t)
	s.sched = &Scheduler{}
	s.sched.runnerLimit.Store(4)
	r.GET("/api/ps", s.PsHandler)
	require.JSONEq(t, `{"models":[],"max_loaded_models":4}`, imageTestHTTP(r, "GET", "/api/ps", nil, "").Body.String())
	v.jobs = []*imageJob{{ID: "active", Kind: "generate", Status: "running"}, {ID: "done", Kind: "video", Status: "completed", VideoFile: &videoRecord{ID: "done"}}}
	body := imageTestHTTP(r, "GET", "/api/videos/jobs?queue=true", nil, "").Body.String()
	require.Contains(t, body, `"media_busy":true`)
	require.Contains(t, body, `"queue_complete":true`)
	require.NotContains(t, body, "done")
	post := func(route string) int {
		w := httptest.NewRecorder()
		req := httptest.NewRequest("POST", route, nil)
		req.RemoteAddr = "127.0.0.1:55123"
		req.Header.Set("X-Wildgoose-Idle-Only", "1")
		req.Header.Set("X-Wildgoose-Shutdown", "ticket")
		r.ServeHTTP(w, req)
		return w.Code
	}
	require.Equal(t, 409, post("/api/videos/prepare-shutdown"))
	require.False(t, v.closed)
	v.jobs[0].Status = "completed"
	require.Equal(t, 200, post("/api/videos/prepare-shutdown"))
	require.True(t, v.closed)
	require.Equal(t, 200, post("/api/videos/abort-shutdown"))
	require.False(t, v.closed)
}
