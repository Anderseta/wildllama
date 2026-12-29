package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestMiniMaxCancelBeforeShutdownStaysCancelled(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	job := pausedVideoFixture(v.root, "active", "clip")
	job.ctx, job.cancel = context.WithCancel(v.ctx)
	job.Status, job.Phase, job.executing = "running", "sampling", true
	v.jobs = []*imageJob{job}
	res := imageTestHTTP(router, "POST", "/api/videos/jobs/active/cancel", nil, "")
	require.Equal(t, 200, res.Code)
	v.updateImageProgress(job, imagegen.Progress{Phase: "sampling", VideoETASeconds: 42})
	job.executing = false
	job.finishVideoInterruption(true)
	require.Equal(t, "cancelled", job.Status)
	require.False(t, job.canResumeVideo())
	require.Zero(t, job.Progress.VideoETASeconds)
}

func BenchmarkMiniMaxVideoRequestFingerprint(b *testing.B) {
	req := videoJobRequest{RequestID: "clip", VoiceReference: make([]byte, 640044),
		WindowPrompts: []string{strings.Repeat("x", 256<<10)}}
	recipe := imagegen.MiniMaxVideoPackageID
	b.Run("both_formats", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			imageFingerprint([]any{"video", "t2v", req})
			imageFingerprint([]any{"video", "t2v", recipe, req})
		}
	})
	b.Run("selected_format", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			req.fingerprint("t2v", recipe)
		}
	})
}

func TestMiniMaxPauseStopsLiveProgress(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	job := pausedVideoFixture(v.root, "active", "clip")
	job.ctx, job.cancel = context.WithCancel(v.ctx)
	job.Status, job.Phase, job.executing = "running", "sampling", true
	job.Progress = imageProgress{VideoPercent: 37, VideoETASeconds: 50, Message: "sampling", Current: 3, Total: 8}
	v.jobs = []*imageJob{job}
	res := imageTestHTTP(router, "POST", "/api/videos/jobs/active/pause", nil, "")
	require.Equal(t, 202, res.Code)
	var ack struct{ Job imageJob }
	require.NoError(t, json.Unmarshal(res.Body.Bytes(), &ack))
	require.ErrorIs(t, job.ctx.Err(), context.Canceled)
	v.updateImageProgress(job, imagegen.Progress{Phase: "sampling", VideoPercent: 41, VideoETASeconds: 42, PeakRSSBytes: 1234})
	for _, snapshot := range []*imageJob{&ack.Job, cloneImageJobLocked(job)} {
		require.Equal(t, "pausing", snapshot.Phase)
		require.False(t, snapshot.CanPause)
		require.Zero(t, snapshot.Progress.VideoETASeconds)
		require.Empty(t, snapshot.Progress.Message)
		require.Equal(t, 37, snapshot.Progress.VideoPercent)
	}
	require.Equal(t, uint64(1234), job.Memory.PeakRSSBytes)
	job.executing = false
	job.finishVideoInterruption(false)
	require.Equal(t, "paused", job.Status)
	require.True(t, job.canResumeVideo())
}

func TestMiniMaxSourceAdmissionUnlocksBeforeHTTPWrite(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	v.workerStarted = true
	p := defaultMiniMaxVideoProfile()
	weights := v.config.Profiles[0].DiffusionModel
	p.Diffusion, p.VAE, p.Encoder, p.AudioVAE = weights, weights, weights, weights
	require.NoError(t, writeImageJSON(v.videoProfilePath("i2v", p.Recipe), p))
	path := preparedVideoFixture(t, v.root, "clip")
	require.NoError(t, writeImageJSON(path+".json", imagegen.VideoSource{ID: "clip", Width: p.Width, Height: p.Height, Frames: 48}))
	for _, tc := range []struct {
		id     string
		status int
	}{{"missing", 400}, {"clip", 202}} {
		data, err := json.Marshal(map[string]any{"request_id": tc.id, "prompt": "river", "source_id": tc.id,
			"extension": imagegen.LongVideoOptions{Enabled: true, Method: "motion", Window: 141, Seconds: 2, Overlap: 22}})
		require.NoError(t, err)
		rec := videoGalleryTestWriter{httptest.NewRecorder(), func() {
			require.True(t, v.videoSourceMu.TryLock(), "slow HTTP clients must not block detach or the next submission")
			v.videoSourceMu.Unlock()
		}}
		router.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/videos/jobs?mode=i2v&recipe="+p.Recipe, bytes.NewReader(data)))
		require.Equal(t, tc.status, rec.Code, rec.Body.String())
	}
	require.Len(t, v.queue, 1)
	require.NoError(t, v.detachVideoSource("clip"))
	require.FileExists(t, path)
}

type checkpointRestoreText struct {
	*imageTestText
	beforeRestore func()
}

func (r *checkpointRestoreText) Restore(ctx context.Context, states []imageTextState) []string {
	r.beforeRestore()
	return r.imageTestText.Restore(ctx, states)
}

func TestMiniMaxReleaseVerifiedCheckpointBeforeTextRestore(t *testing.T) {
	for _, damaged := range []bool{false, true} {
		_, v, _, _, runner := newImageTestService(t)
		runner.status = &imagegen.RunnerStatus{Ready: true, MiniMaxVideoWindows: true}
		mock := &videoTestRunner{imageTestRunner: runner, payload: []byte("fixture")}
		v.newEngine = func(imagegen.Config) (imagegen.Runner, error) { return mock, nil }
		p := defaultMiniMaxVideoProfile()
		weights := v.config.Profiles[0].DiffusionModel
		p.Diffusion, p.VAE, p.Encoder, p.AudioVAE = weights, weights, weights, weights
		p.Width, p.Height = 64, 64
		p.Long = &imagegen.LongVideoOptions{Enabled: true, Method: "motion", Seconds: 3, Window: 39, Overlap: 22, Resume: true}
		profile := p.runtimeProfile("t2v")
		seed := int64(0)
		profile.Seed = &seed
		job := &imageJob{ID: "restore", Kind: "video", Status: "running", executing: true,
			Video: &p.VideoOptions, VideoWorkDir: v.root, Config: cloneImageConfig(v.config), Profile: profile,
			Generation: &imageGenerationSummary{Profile: profile}, Request: imageJobRequest{Prompt: "river"},
			ctx: v.ctx, isResume: true, diskStep: 1}
		job.Config.RestoreTextModels = true
		writeQueueHistoryStep(t, job)
		path := job.videoCheckpointPath()
		checkpoint, err := v.prepareVideoCheckpoint(job)
		require.NoError(t, err)
		defer checkpoint.Close()
		if damaged {
			require.NoError(t, os.WriteFile(path, []byte("damaged"), 0600))
		}
		restored := false
		v.text = &checkpointRestoreText{v.text.(*imageTestText), func() {
			restored = true
			require.NotNil(t, job.VideoFile)
			require.FileExists(t, path)
			if damaged {
				require.Equal(t, 1, job.checkpoint.Step())
				require.NotEmpty(t, job.CheckpointError)
			} else {
				require.Nil(t, job.checkpoint)
				require.Zero(t, checkpoint.Step())
			}
		}}
		require.NoError(t, v.generate(job))
		require.True(t, restored)
	}
}
