package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestMiniMaxResumeRestoresVoiceBeforeRequeue(t *testing.T) {
	for _, scenario := range []string{"before-first-window", "saved-window"} {
		t.Run(scenario, func(t *testing.T) {
			_, v, _, _, _ := newImageTestService(t)
			v.workerStarted = true
			job := pausedVideoFixture(v.root, "retry", "")
			job.Video.History = nil
			job.Generation.Profile.Width, job.Generation.Profile.Height = 64, 64
			sample := bytes.Repeat([]byte("voice"), 15000)
			job.voiceReference, job.VoiceDigest = sample, videoVoiceDigest(sample)
			v.jobs = []*imageJob{job}
			path := job.videoCheckpointPath() + ".voice"
			require.NoError(t, job.saveResumeVoice())
			if scenario == "saved-window" {
				writeQueueHistoryStep(t, job)
				job.discoverSavedStep()
				require.Equal(t, 1, job.diskStep)
				changed := bytes.Clone(sample)
				changed[len(changed)-1] ^= 1
				require.NoError(t, os.WriteFile(path, changed, 0600))
			} else {
				require.NoError(t, os.Remove(path))
			}
			require.NoError(t, v.persistJobsLocked())
			// Memory is still usable, but a restart would lose the sample.
			v.config.MinFreeDiskMiB = 1 << 30
			code, _ := v.resumeVideo(job.ID)
			require.Equal(t, 409, code)
			require.Same(t, job, v.jobs[0])
			require.Equal(t, "paused", job.Status)
			require.Empty(t, v.queue)
			require.NoFileExists(t, path+".partial")

			v.config.MinFreeDiskMiB = 0
			code, result := v.resumeVideo(job.ID)
			require.Equal(t, 202, code, result)
			require.Len(t, v.queue, 1)
			data, err := os.ReadFile(filepath.Join(v.root, "jobs.json"))
			require.NoError(t, err)
			var saved []*imageJob
			require.NoError(t, json.Unmarshal(data, &saved))
			require.Len(t, saved, 1)
			require.Equal(t, "queued", saved[0].Status)
			require.Nil(t, saved[0].voiceReference)
			voice, err := saved[0].resumeVoice()
			require.NoError(t, err)
			require.Equal(t, sample, voice)
		})
	}
}

func TestMiniMaxStoredVoiceBoundsAndCheckpointReserve(t *testing.T) {
	job := pausedVideoFixture(t.TempDir(), "voice", "")
	job.voiceReference = bytes.Repeat([]byte{1}, 640044)
	job.VoiceDigest = videoVoiceDigest(job.voiceReference)
	require.NoError(t, job.saveResumeVoice())
	job.Config.MinFreeDiskMiB = 1 << 30
	require.NoError(t, job.saveResumeVoice())
	path := job.videoCheckpointPath()
	require.ErrorIs(t, job.saveVoiceWithCheckpointReserve(path, 32), imagegen.ErrInsufficientDiskSpace)
	job.voiceReference = nil
	sample, err := job.resumeVoice()
	require.NoError(t, err)
	require.Len(t, sample, 640044)
	oversized := append(sample, 0)
	require.NoError(t, os.WriteFile(path+".voice", oversized, 0600))
	job.VoiceDigest = videoVoiceDigest(oversized)
	_, err = job.resumeVoice()
	require.Error(t, err)
}

func TestMiniMaxDeferredSourceCleanupAfterDeletionRecovery(t *testing.T) {
	root := t.TempDir()
	t.Setenv("WILDLLAMA_IMAGES_DIR", root)
	s := &Server{}
	t.Cleanup(s.stopImageJobs)
	removed := pausedVideoFixture(root, "removed", "private")
	removed.HistoryCleared = true
	removed.Generation.Profile.Width, removed.Generation.Profile.Height = 64, 64
	writeQueueHistoryStep(t, removed)
	step := removed.videoCheckpointPath()
	require.NoError(t, os.WriteFile(step+".voice", []byte("fixture"), 0600))
	other := pausedVideoFixture(root, "other", "shared")
	other.HistoryCleared = true
	active := pausedVideoFixture(root, "paused", "shared")
	require.NoError(t, writeImageJSON(filepath.Join(root, "jobs.json"), []*imageJob{removed, other, active}))
	private := preparedVideoFixture(t, root, "private")
	shared := preparedVideoFixture(t, root, "shared")
	for _, path := range []string{private, shared} {
		require.NoError(t, os.WriteFile(path+".detached", nil, 0600))
	}
	journal := filepath.Join(root, "video-delete.json")
	require.NoError(t, os.WriteFile(journal, []byte("{"), 0600))
	v := s.imageService()
	require.Error(t, v.recoverVideoDeletionLocked())
	require.True(t, v.videoDeleteOpen)
	require.FileExists(t, private)
	require.FileExists(t, shared)

	require.NoError(t, writeImageJSON(journal, videoDeletion{Token: "replay", IDs: []string{"former"}}))
	require.NoError(t, v.recoverVideoDeletionLocked())
	require.False(t, v.videoDeleteOpen)
	require.NoFileExists(t, step)
	require.NoFileExists(t, step+".voice")
	require.Nil(t, v.jobs[0].Video)
	require.Nil(t, v.jobs[1].Video)
	require.True(t, v.jobs[2].canResumeVideo())
	for _, suffix := range []string{"", ".json", ".detached"} {
		require.NoFileExists(t, private+suffix)
		require.FileExists(t, shared+suffix)
	}
}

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

type failedMotionRunner struct{ *videoTestRunner }

func (r failedMotionRunner) Run(context.Context, imagegen.Profile, imagegen.Request, func(imagegen.Progress)) (imagegen.Result, error) {
	return imagegen.Result{}, os.ErrInvalid
}

func TestMiniMaxReleaseVerifiedCheckpointBeforeTextRestore(t *testing.T) {
	for _, scenario := range []string{"complete", "damaged", "failed", "waiting", "pending", "pending-damaged"} {
		damaged := strings.HasSuffix(scenario, "damaged")
		pending := strings.HasPrefix(scenario, "pending")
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
		job.Config.RestoreTextModels = !pending
		writeQueueHistoryStep(t, job)
		path := job.videoCheckpointPath()
		if scenario == "waiting" {
			release, err := v.gate.reader(t.Context())
			require.NoError(t, err)
			defer release()
			ctx, cancel := context.WithCancel(v.ctx)
			defer cancel()
			job.ctx = ctx
			done := make(chan error, 1)
			go func() { done <- v.generate(job) }()
			require.Eventually(t, func() bool {
				v.gate.mu.Lock()
				defer v.gate.mu.Unlock()
				return len(v.gate.writers) == 1
			}, 3*time.Second, time.Millisecond)
			v.mu.Lock()
			loaded := job.checkpoint != nil || job.projection != nil
			v.mu.Unlock()
			cancel()
			require.ErrorIs(t, <-done, context.Canceled)
			require.False(t, loaded)
			require.FileExists(t, path)
			continue
		}
		if scenario == "failed" {
			v.newEngine = func(imagegen.Config) (imagegen.Runner, error) { return failedMotionRunner{mock}, nil }
		}
		checkpoint, err := v.prepareVideoCheckpoint(job)
		require.NoError(t, err)
		defer checkpoint.Close()
		if damaged {
			require.NoError(t, os.WriteFile(path, []byte("damaged"), 0600))
		}
		if pending {
			// A blocked gallery can outlive the worker. Without text restore,
			// release the two latent slots only if the saved file is intact.
			require.NoError(t, os.MkdirAll(v.videoRecordPath(job.ID), 0700))
			require.ErrorContains(t, v.generate(job), "galeria")
			require.NotNil(t, job.VideoFile)
			require.True(t, job.VideoRecordPending)
			require.FileExists(t, path)
			if damaged {
				require.Equal(t, 1, job.checkpoint.Step())
				require.NotEmpty(t, job.CheckpointError)
			} else {
				require.Nil(t, job.checkpoint)
				require.Zero(t, checkpoint.Step())
				require.Equal(t, 1, job.diskStep)
			}
			continue
		}
		restored := false
		v.text = &checkpointRestoreText{v.text.(*imageTestText), func() {
			restored = true
			require.Equal(t, scenario != "failed", job.VideoFile != nil)
			require.FileExists(t, path)
			if damaged {
				require.Equal(t, 1, job.checkpoint.Step())
				require.NotEmpty(t, job.CheckpointError)
			} else {
				require.Nil(t, job.checkpoint)
				require.Zero(t, checkpoint.Step())
			}
		}}
		if scenario == "failed" {
			require.ErrorIs(t, v.generate(job), os.ErrInvalid)
		} else {
			require.NoError(t, v.generate(job))
		}
		require.True(t, restored)
	}
}
