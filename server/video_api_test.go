package server

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"hash/crc32"
	"image"
	"image/png"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

type videoTestRunner struct {
	*imageTestRunner
	payload []byte
}

func TestVideoSnapshotViews(t *testing.T) {
	job := &imageJob{
		Kind: "video", ID: "job-1", Status: "running", VideoWorkDir: t.TempDir(),
		Video: &imagegen.VideoOptions{Story: "dawn", WindowPrompts: []string{"a", "b"},
			History: &imagegen.VideoHistory{ID: "source-1"}, Long: &imagegen.LongVideoOptions{Enabled: true, Resume: true}},
		Generation: &imageGenerationSummary{},
	}
	job.Generation.Profile.ModelID = imagegen.WanRapidI2V
	full := cloneImageJobLocked(job)
	require.True(t, full.CanPause)
	for _, view := range []imageJobView{videoHistoryView, videoQueueView} {
		snapshot := cloneImageJobViewLocked(job, view)
		expected := cloneImageJobLocked(job)
		expected.Generation = nil
		if view == videoQueueView {
			expected.Video.Story, expected.Video.WindowPrompts = "", nil
		}
		require.Equal(t, expected, snapshot)
		snapshot.Video.History.ID = "modified"
		require.Equal(t, "source-1", job.Video.History.ID)
	}
	job.VideoFile = &videoRecord{Frames: 24}
	snapshot := cloneImageJobLocked(job)
	snapshot.VideoFile.Frames = 0
	require.Equal(t, 24, job.VideoFile.Frames)
}

func BenchmarkVideoQueueSnapshot(b *testing.B) {
	job := &imageJob{Kind: "video", Video: &imagegen.VideoOptions{WindowPrompts: make([]string, 256)},
		Generation: &imageGenerationSummary{ReferenceAssetIDs: []string{"frame"}}}
	for _, view := range []struct {
		name string
		mode imageJobView
	}{{"cloneThenTrim", jobDetail}, {"queue", videoQueueView}} {
		b.Run(view.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				snapshot := cloneImageJobViewLocked(job, view.mode)
				snapshot.Generation = nil
				snapshot.Video.WindowPrompts = nil
			}
		})
	}
}

func TestVideoMemoryUsesEffectiveMiniMaxHistory(t *testing.T) {
	_, svc, router, _, _ := newImageTestService(t)
	p := defaultMiniMaxVideoProfile()
	p.Long = &imagegen.LongVideoOptions{Enabled: true, Method: "motion", Seconds: 7, Window: 141, Overlap: 22, KeepReference: true}
	p.History = &imagegen.VideoHistory{ID: "clip"}
	path := preparedVideoFixture(t, svc.root, "clip")
	require.NoError(t, writeImageJSON(path+".json", imagegen.VideoSource{ID: "clip", Frames: 48, Width: p.Width, Height: p.Height}))
	url := "/api/videos/memory?mode=i2v&recipe=" + p.Recipe
	get := func() map[string]any {
		data, err := json.Marshal(p)
		require.NoError(t, err)
		res := imageTestHTTP(router, "POST", url, data, "application/json")
		require.Equal(t, 200, res.Code, res.Body.String())
		var result map[string]any
		require.NoError(t, json.Unmarshal(res.Body.Bytes(), &result))
		return result
	}
	saved := p
	saved.Long = &imagegen.LongVideoOptions{Enabled: true, Method: "motion", Seconds: 7, Window: 141, Overlap: 22}
	saved.History = &imagegen.VideoHistory{ID: "other", Frames: 48, Prefix: 22}
	job := &imageJob{Kind: "video", Status: "completed", Video: &saved.VideoOptions, ComputeBackend: "gpu",
		Memory: &imageJobMemory{PeakRSSBytes: 444}, Generation: &imageGenerationSummary{Profile: saved.runtimeProfile("t2v")}}
	picture := &imageJob{Kind: "video", Status: "completed", Video: &imagegen.VideoOptions{Long: p.Long}, ComputeBackend: "gpu",
		Memory: &imageJobMemory{PeakRSSBytes: 999}, Generation: &imageGenerationSummary{Profile: p.runtimeProfile("i2v")}}
	svc.jobs = []*imageJob{job, picture}
	reply := get()
	require.Equal(t, map[string]any{"frames": float64(190), "peak_rss_bytes": float64(444), "backend": "gpu"}, reply["previous_run"])
	saved.History.Prefix = 5
	require.NotContains(t, get(), "previous_run")
	saved.History = nil
	require.NotContains(t, get(), "previous_run")
	p.History = nil
	require.Equal(t, map[string]any{"frames": float64(168), "peak_rss_bytes": float64(999), "backend": "gpu"}, get()["previous_run"])
	picture.VideoFile = &videoRecord{AttentionUsed: imagegen.MiniMaxAttentionCuDNN}
	require.NotContains(t, get(), "previous_run")
	picture.VideoFile.AttentionUsed = "cpu"
	require.NotContains(t, get(), "previous_run")
	picture.VideoFile.AttentionUsed = imagegen.MiniMaxAttentionFlash
	require.Contains(t, get(), "previous_run")
	picture.ComputeBackend = "cpu"
	require.NotContains(t, get(), "previous_run")
}

func TestMiniMaxMemoryUsesInstalledLayout(t *testing.T) {
	_, svc, router, _, _ := newImageTestService(t)
	dir := t.TempDir()
	svc.config.RunnerPath = filepath.Join(dir, "runner")
	p := defaultMiniMaxVideoProfile()
	p.History = &imagegen.VideoHistory{ID: "clip"}
	p.Long = &imagegen.LongVideoOptions{Enabled: true, Method: "motion", Seconds: 3, Window: 141, Overlap: 56, Resume: true}
	p.RAM = 128
	path := preparedVideoFixture(t, svc.root, "clip")
	require.NoError(t, writeImageJSON(path+".json", imagegen.VideoSource{ID: "clip", Frames: 120, Width: p.Width, Height: p.Height}))
	payload, err := json.Marshal(p)
	require.NoError(t, err)
	get := func() map[string]any {
		res := imageTestHTTP(router, "POST", "/api/videos/memory?mode=i2v&recipe="+p.Recipe, payload, "application/json")
		require.Equal(t, 200, res.Code, res.Body.String())
		var result map[string]any
		require.NoError(t, json.Unmarshal(res.Body.Bytes(), &result))
		return result
	}
	legacy := get()
	require.Contains(t, legacy, "frame_memory_error")
	require.Equal(t, float64(p.Width*p.Height*3*128), legacy["frame_buffer_bytes"])
	manifest := filepath.Join(dir, "wildimage-runtime.json")
	require.NoError(t, os.WriteFile(manifest, []byte(`{"features":{"minimax_video_history":true,"minimax_history_trim":true,"minimax_history_cache":true}}`), 0600))
	streamed := get()
	require.NotContains(t, streamed, "frame_memory_error")
	require.Equal(t, float64(p.Width*p.Height*3*77), streamed["frame_buffer_bytes"])
	for _, key := range []string{"window_count", "window_latent_bytes", "recovery_bytes", "rgb_float_bytes"} {
		require.Equal(t, legacy[key], streamed[key], key)
	}
	require.NoError(t, os.WriteFile(manifest, []byte("{"), 0600))
	require.Contains(t, get(), "frame_memory_error")
}

func TestMiniMaxMemoryMatchesSameTemporalGrid(t *testing.T) {
	x := imagegen.VideoOptions{Long: &imagegen.LongVideoOptions{Enabled: true, Method: "motion", Seconds: 3, Window: 39, Overlap: 22}}
	y := imagegen.VideoOptions{Long: &imagegen.LongVideoOptions{Enabled: true, Method: "motion", WindowCount: 3, Window: 39, Overlap: 22}}
	require.True(t, comparableVideoLayout(&x, &y))
	require.Equal(t, 72, x.OutputFrames())
	require.Equal(t, 73, y.OutputFrames())
	y.Long.Resume = true
	require.False(t, comparableVideoLayout(&x, &y))
	y.Long.Resume, y.Long.WindowCount = false, 4
	require.False(t, comparableVideoLayout(&x, &y))
}

func TestWanVideoRepairsMeasuredHistoricalFailure(t *testing.T) {
	const old = "SageAttention FP8 exige uma GPU CUDA compatível. Libere VRAM ou escolha CuTe para permitir a tentativa na CPU."
	const measured = "execution engine cannot make enough memory available on CUDA0: need 25867.16 MB device / 29478.31 MB budget, available 11261.82 MB device / 15027.73 MB budget"
	const stage = " Última etapa observada: Difusão."
	job := imageJob{Status: "failed", Video: &imagegen.VideoOptions{}, Error: old + "\nimage runner failed: exit status 75: " + measured, VideoMemoryIssue: old + stage}
	job.repairWanMemoryDiagnostic()
	want := imagegen.WanVRAMShortfall(measured)
	require.NotEmpty(t, want)
	require.Equal(t, want+stage, job.VideoMemoryIssue)
	require.Equal(t, want+"\nimage runner failed: exit status 75: "+measured, job.Error)
	job.repairWanMemoryDiagnostic()
	require.Equal(t, want+stage, job.VideoMemoryIssue)
	job.Error, job.VideoMemoryIssue = old+"\nimage runner failed: exit status 77: layout", old
	job.repairWanMemoryDiagnostic()
	require.Equal(t, old, job.VideoMemoryIssue)
}

func (r *videoTestRunner) Status() imagegen.RunnerStatus {
	status := r.imageTestRunner.Status()
	status.WanVideoStagingSupported = true
	status.WanSageFP8Supported = true
	return status
}

func (r *videoTestRunner) Run(ctx context.Context, p imagegen.Profile, input imagegen.Request, progress func(imagegen.Progress)) (imagegen.Result, error) {
	r.request = input
	if err := os.MkdirAll(filepath.Dir(input.OutputPath), 0700); err != nil {
		return imagegen.Result{}, err
	}
	err := os.WriteFile(input.OutputPath, r.payload, 0600)
	return imagegen.Result{Path: input.OutputPath, MIMEType: "video/webm", VideoAttentionUsed: imagegen.WanAttentionSageFP8, Seed: input.Seed}, err
}
func TestWanPackageActivatesOnlyAfterSuccessAndPreservesEdits(t *testing.T) {
	_, s, _, _, _ := newImageTestService(t)
	p := defaultVideoProfile()
	job := &imageJob{ctx: context.Background(), Profile: p.runtimeProfile("i2v")}
	p.Steps = 12
	path := filepath.Join(s.root, "video-i2v.json")
	require.NoError(t, writeImageJSON(path, p))
	files := map[string]string{"diffusion": "wan.gguf", "text_encoder": "fp8.safetensors", "vae": "vae.safetensors", "vision_encoder": "clip.safetensors", "wan_vocabulary": "tokens.json"}
	require.NoError(t, s.applyVideoPackage(job, files))
	actual, err := s.loadVideoProfile("i2v")
	require.NoError(t, err)
	require.Equal(t, p.Steps, actual.Steps)
	require.Equal(t, files["wan_vocabulary"], actual.Vocabulary)
	actual.Encoder = "manual.gguf"
	require.NoError(t, writeImageJSON(path, actual))
	require.ErrorContains(t, s.applyVideoPackage(job, files), "editados")
	after, err := s.loadVideoProfile("i2v")
	require.NoError(t, err)
	require.Equal(t, actual, after)
	other, err := s.loadVideoProfile("t2v")
	require.NoError(t, err)
	require.Empty(t, other.Encoder)
}

func TestWanPackageInstallQueueIsSeparateAndIdempotent(t *testing.T) {
	_, s, router, _, _ := newImageTestService(t)
	s.transferStarted = true
	post := func(id string) *httptest.ResponseRecorder {
		return imageTestHTTP(router, "POST", "/api/videos/install", []byte(`{"request_id":"`+id+`"}`), "application/json")
	}
	require.Equal(t, 400, post("!").Code)
	require.Equal(t, 202, post("wan-test").Code)
	require.Equal(t, 202, post("wan-test").Code)
	require.Equal(t, 202, post("wan-another").Code)
	require.Len(t, s.jobs, 1)
	job := s.jobs[0]
	require.True(t, imageTransferJob(job))
	require.Contains(t, imageTestHTTP(router, "GET", "/api/videos/jobs", nil, "").Body.String(), job.ID)
	require.NotContains(t, imageTestHTTP(router, "GET", "/api/images/jobs", nil, "").Body.String(), job.ID)
	response := imageTestHTTP(router, "POST", "/api/videos/jobs/"+job.ID+"/cancel", nil, "")
	require.Equal(t, 200, response.Code, response.Body.String())
	require.Equal(t, "cancelled", job.Status)
	clearURL := "/api/videos/jobs/" + job.ID + "/history"
	require.Equal(t, 200, imageTestHTTP(router, "DELETE", clearURL, nil, "").Code)
	require.Equal(t, 200, imageTestHTTP(router, "DELETE", clearURL, nil, "").Code)
	require.NotContains(t, imageTestHTTP(router, "GET", "/api/videos/jobs", nil, "").Body.String(), job.ID)
	require.Contains(t, imageTestHTTP(router, "POST", "/api/videos/install", []byte(`{"request_id":"wan-test"}`), "application/json").Body.String(), job.ID)
}

func TestWanVideoReferenceToStream(t *testing.T) {
	for _, mode := range []string{"legacy", "on-demand", "immediate", "stop-restore"} {
		t.Run(mode, func(t *testing.T) { testVideoReferenceToStream(t, mode) })
	}
}

func testVideoReferenceToStream(t *testing.T, mode string) {
	_, service, router, events, base := newImageTestService(t)
	data, err := os.ReadFile(filepath.Join("..", "imagegen", "testdata", "wan-five-frames.webm"))
	require.NoError(t, err)
	runner := &videoTestRunner{base, data}
	var blocked *imageBlockedRestore
	if mode == "stop-restore" {
		release := make(chan struct{})
		defer close(release)
		blocked = &imageBlockedRestore{imageTestText: &imageTestText{events: events}, entered: make(chan struct{}), release: release}
		service.text = blocked
	}
	if mode == "immediate" {
		service.config.RestoreTextModels = false
	}
	service.newEngine = func(imagegen.Config) (imagegen.Runner, error) { return runner, nil }
	profile := defaultVideoProfile()
	profile.Diffusion = service.config.Profiles[0].DiffusionModel
	profile.Encoder, profile.VAE = profile.Diffusion, profile.Diffusion
	profile.Vision = filepath.Join(service.root, "vision.gguf")
	weights, err := os.ReadFile(profile.Encoder)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(profile.Vision, weights, 0600))
	profile.Width, profile.Height, profile.Frames = 64, 64, 5
	profile.AttentionBackend = imagegen.WanAttentionSageFP8
	hd := profile
	hd.Width, hd.Height = 1280, 720
	require.NoError(t, hd.validate("i2v"))
	hd.Height = 721
	require.Error(t, hd.validate("i2v"))
	call := func(method, path string, body any) *httptest.ResponseRecorder {
		encoded, err := json.Marshal(body)
		require.NoError(t, err)
		return imageTestHTTP(router, method, path, encoded, "application/json")
	}
	saved := call("PUT", "/api/videos/config?mode=i2v", profile)
	require.Equal(t, 200, saved.Code, saved.Body.String())
	var wan struct{ Limits imagegen.VideoLimits }
	require.NoError(t, json.Unmarshal(saved.Body.Bytes(), &wan))
	require.Equal(t, profile.runtimeProfile("i2v").VideoLimits(), wan.Limits)
	invalid := profile
	invalid.AttentionBackend = "unknown"
	require.Equal(t, 400, call("PUT", "/api/videos/config?mode=i2v", invalid).Code)
	require.Contains(t, call("GET", "/api/videos/config?mode=t2v", nil).Body.String(), `"attention_backend":"cute"`)
	estimate := profile
	estimate.Width, estimate.Height, estimate.Frames, estimate.FPS = 480, 832, 221, 22
	memory := call("POST", "/api/videos/memory?mode=i2v", estimate)
	require.Equal(t, 200, memory.Code, memory.Body.String())
	require.Contains(t, memory.Body.String(), `"rgb_float_bytes":1059102720`)
	require.Contains(t, memory.Body.String(), `"latent_frames":56`)
	require.NotContains(t, memory.Body.String(), "previous_run")
	estimate.FPS = 30
	second := call("POST", "/api/videos/memory?mode=i2v", estimate)
	require.Equal(t, 200, second.Code)
	for _, response := range []string{memory.Body.String(), second.Body.String()} {
		require.Contains(t, response, `"rgb_float_bytes":1059102720`)
		require.Contains(t, response, `"wan14b_qkv_bytes":5367398400`)
	}
	stored, err := service.loadVideoProfile("i2v")
	require.NoError(t, err)
	require.Equal(t, profile, stored)
	require.NotContains(t, call("GET", "/api/videos/config?mode=t2v", nil).Body.String(), "vision.gguf")
	input := map[string]any{"request_id": "test-wan", "prompt": "tilt up", "seed": int64(5232021495785965240)}
	if mode != "legacy" {
		input["restore_text_models"] = mode != "on-demand"
	}
	require.Equal(t, 400, call("POST", "/api/videos/jobs", input).Code)
	upload := imageTestHTTP(router, "POST", imageUploadURI("first-frame", ""), imageUploadFixture(t, 150), "image/png")
	require.Equal(t, 201, upload.Code, upload.Body.String())
	reference, _ := imageUploadedResponse(t, upload)
	input["input_asset_id"] = reference.AssetID
	input["prepared_frame"] = true
	require.Equal(t, 409, call("POST", "/api/videos/jobs", input).Code)
	var fitted bytes.Buffer
	require.NoError(t, png.Encode(&fitted, image.NewRGBA(image.Rect(0, 0, 64, 64))))
	upload = imageTestHTTP(router, "POST", imageUploadURI("fitted-frame", ""), fitted.Bytes(), "image/png")
	require.Equal(t, 201, upload.Code)
	reference, _ = imageUploadedResponse(t, upload)
	input["input_asset_id"] = reference.AssetID
	response := call("POST", "/api/videos/jobs", input)
	require.Equal(t, 202, response.Code, response.Body.String())
	var result struct{ Job imageJob }
	require.NoError(t, json.Unmarshal(response.Body.Bytes(), &result))
	id := result.Job.ID
	if blocked != nil {
		select {
		case <-blocked.entered:
		case <-time.After(3 * time.Second):
			t.Fatal("restore did not start")
		}
		require.Equal(t, 200, call("POST", "/api/videos/jobs/"+id+"/cancel", nil).Code)
	}
	require.Eventually(t, func() bool {
		var value struct{ Jobs []imageJob }
		resp := call("GET", "/api/videos/jobs", nil)
		require.NoError(t, json.Unmarshal(resp.Body.Bytes(), &value))
		return len(value.Jobs) == 1 && value.Jobs[0].Status == "completed"
	}, 3*time.Second, 10*time.Millisecond)
	require.NotNil(t, runner.request.Video)
	require.Equal(t, imagegen.WanAttentionSageFP8, runner.request.Video.AttentionPreference())
	require.Contains(t, call("GET", "/api/videos/records/"+id, nil).Body.String(), `"attention_preference":"sage_fp8"`)
	require.Contains(t, call("GET", "/api/videos/records/"+id, nil).Body.String(), `"attention_used":"sage_fp8"`)
	require.Len(t, runner.request.ReferenceImages, 1)
	if mode == "on-demand" {
		require.NotContains(t, events.snapshot(), "restore_text")
	} else if blocked == nil {
		require.Contains(t, events.snapshot(), "restore_text")
	}
	require.Contains(t, call("GET", "/api/videos/jobs", nil).Body.String(), `"seed":"5232021495785965240"`)
	require.NotContains(t, call("GET", "/api/images/jobs", nil).Body.String(), id)
	idem := call("POST", "/api/videos/jobs", input)
	require.Equal(t, 202, idem.Code)
	require.Contains(t, idem.Body.String(), id)
	input["prompt"] = "other"
	require.Equal(t, 409, call("POST", "/api/videos/jobs", input).Code)
	require.Equal(t, 200, call("HEAD", "/api/videos/files/"+id, nil).Code)
	req := httptest.NewRequest("GET", "/api/videos/files/"+id, nil)
	req.Header.Set("Range", "bytes=0-15")
	res := httptest.NewRecorder()
	router.ServeHTTP(res, req)
	require.Equal(t, 206, res.Code)
	require.True(t, bytes.Equal(data[:16], res.Body.Bytes()))
	require.Equal(t, "video/webm", res.Header().Get("Content-Type"))
}

func TestWanVideoConfigReportsAvailableAttention(t *testing.T) {
	_, _, router, _, runner := newImageTestService(t)
	for _, fp8 := range []bool{true, false} {
		runner.status = &imagegen.RunnerStatus{Ready: true, WanVideoStagingSupported: true, WanSageFP8Supported: fp8, WanGGMLOnly: !fp8}
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, httptest.NewRequest("GET", "/api/videos/config?mode=i2v", nil))
		require.Equal(t, http.StatusOK, rec.Code)
		var out struct {
			Backends []string `json:"attention_backends"`
			GGMLOnly bool     `json:"ggml_attention_only"`
		}
		require.NoError(t, json.Unmarshal(rec.Body.Bytes(), &out))
		require.Equal(t, !fp8, out.GGMLOnly)
		require.Contains(t, out.Backends, imagegen.WanAttentionCuTe)
		if fp8 {
			require.Contains(t, out.Backends, imagegen.WanAttentionSageFP8)
		} else {
			require.NotContains(t, out.Backends, imagegen.WanAttentionSageFP8)
		}
	}
}

func TestVideoHistoryUnsupportedPreservesTextAndSource(t *testing.T) {
	_, svc, _, events, runner := newImageTestService(t)
	runner.status = &imagegen.RunnerStatus{Ready: true, MiniMaxVideoWindows: true}
	job := pausedVideoFixture(svc.root, "attempt", "clip")
	profile := job.Generation.Profile
	weights := svc.config.Profiles[0].DiffusionModel
	profile.DiffusionModel, profile.TextEncoder, profile.VAE, profile.AudioVAE = weights, weights, weights, weights
	path := preparedVideoFixture(t, svc.root, job.Video.History.ID)
	require.NoError(t, writeImageJSON(path+".json", imagegen.VideoSource{
		ID: job.Video.History.ID, Width: profile.Width, Height: profile.Height, Frames: job.Video.History.Frames,
	}))
	job.Profile, job.Config, job.ctx = profile, cloneImageConfig(svc.config), svc.ctx
	job.Status, job.Request.Prompt = "running", "a forest"
	require.ErrorContains(t, svc.generate(job), "continuar um vídeo")
	require.Equal(t, []string{"close_image"}, events.snapshot())
	require.Nil(t, job.checkpoint)
	require.FileExists(t, path)
}

func TestWanVideoUnavailableSagePreservesText(t *testing.T) {
	_, service, _, events, runner := newImageTestService(t)
	runner.status = &imagegen.RunnerStatus{Ready: true, WanVideoStagingSupported: true}
	profile := defaultVideoProfile()
	profile.Diffusion = service.config.Profiles[0].DiffusionModel
	profile.Encoder, profile.VAE = profile.Diffusion, profile.Diffusion
	profile.Width, profile.Height, profile.Frames = 64, 64, 5
	profile.AttentionBackend = imagegen.WanAttentionSageFP8
	job := &imageJob{
		ID: "missing-sage", Config: cloneImageConfig(service.config), Profile: profile.runtimeProfile("t2v"),
		Request: imageJobRequest{Prompt: "a forest"}, Video: &profile.VideoOptions, ctx: service.ctx,
	}
	require.ErrorContains(t, service.generate(job), "SageAttention FP8")
	require.Equal(t, []string{"close_image"}, events.snapshot())
}

func TestVideoShutdownRetainsOnlyCheckpointUntilDiskWriteSucceeds(t *testing.T) {
	server, svc, _, _, _ := newImageTestService(t)
	job := pausedVideoFixture(svc.root, "preserved", "unused")
	job.Video.History = nil
	job.Generation.Profile.Width, job.Generation.Profile.Height = 64, 64
	writeQueueHistoryStep(t, job)
	job.discoverSavedStep()
	require.Equal(t, 1, job.diskStep)
	path := job.videoCheckpointPath()
	cp, err := imagegen.LoadVideoCheckpoint(path, job.latentSize(), job.Video.Windows())
	require.NoError(t, err)
	defer cp.Close()
	job.checkpoint = cp
	svc.jobs = []*imageJob{job}
	svc.persistImageJobStateLocked(job)
	// A matching step and length do not guarantee the data survived.
	saved, err := os.ReadFile(path)
	require.NoError(t, err)
	saved[len(saved)-1] ^= 1
	require.NoError(t, os.WriteFile(path, saved, 0600))
	require.ErrorContains(t, server.shutdownMedia(), "corrompido")
	require.False(t, svc.closed)
	require.Equal(t, 1, job.checkpoint.Step())
	require.Equal(t, 1, job.diskStep)
	require.NoError(t, os.Remove(path))

	// A previous disk acknowledgement cannot authorize discarding RAM, and
	// the shutdown retry must honor the same free-space reserve as generation.
	job.Config.MinFreeDiskMiB = 1 << 30
	require.ErrorIs(t, server.shutdownMedia(), imagegen.ErrInsufficientDiskSpace)
	require.False(t, svc.closed)
	require.Equal(t, 1, job.resumableStep())
	require.Zero(t, job.diskStep)
	require.NoFileExists(t, path)
	job.Config.MinFreeDiskMiB = 0
	require.NoError(t, server.shutdownMedia())
	require.Nil(t, job.checkpoint)
	require.Equal(t, 1, job.diskStep)
	reloaded, err := imagegen.LoadVideoCheckpoint(path, job.latentSize(), job.Video.Windows())
	require.NoError(t, err)
	defer reloaded.Close()
	require.Equal(t, 1, reloaded.Step())
}

func TestVideoPauseVoiceHonorsDiskReserve(t *testing.T) {
	job := pausedVideoFixture(t.TempDir(), "voice", "unused")
	job.voiceReference = []byte("synthetic voice")
	job.VoiceDigest = videoVoiceDigest(job.voiceReference)
	job.Config.MinFreeDiskMiB = 1 << 30
	require.ErrorIs(t, job.saveResumeVoice(), imagegen.ErrInsufficientDiskSpace)
	require.NoFileExists(t, job.videoCheckpointPath()+".voice")
	job.Config.MinFreeDiskMiB = 0
	require.NoError(t, job.saveResumeVoice())
	job.Config.MinFreeDiskMiB = 1 << 30
	require.NoError(t, job.saveResumeVoice(), "an existing verified sample needs no new disk allocation")
}

func TestVideoResumeRejectsDifferentValidCheckpoint(t *testing.T) {
	_, service, _, _, _ := newImageTestService(t)
	p := defaultVideoProfile()
	p.Width, p.Height, p.Frames = 64, 64, 5
	profile := p.runtimeProfile("i2v")
	seed := int64(42)
	profile.Seed = &seed
	job := &imageJob{ID: "resume", Kind: "video", Video: &p.VideoOptions,
		VideoWorkDir: service.root, Generation: &imageGenerationSummary{Profile: profile},
		ctx: t.Context(), isResume: true, diskStep: 2}
	path := job.videoCheckpointPath()
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
	save := func(seed uint64, step uint32) {
		size := job.latentSize()
		buf := make([]byte, 32+size)
		copy(buf, "WANSTEP1")
		binary.LittleEndian.PutUint64(buf[8:], seed)
		binary.LittleEndian.PutUint32(buf[16:], step)
		binary.LittleEndian.PutUint32(buf[24:], uint32(size))
		binary.LittleEndian.PutUint32(buf[28:], crc32.ChecksumIEEE(buf))
		require.NoError(t, os.WriteFile(path, buf, 0600))
	}
	for _, wrong := range []struct {
		seed uint64
		step uint32
	}{{42, 1}, {43, 2}} {
		save(wrong.seed, wrong.step)
		_, err := service.prepareVideoCheckpoint(job)
		require.ErrorContains(t, err, "geração original")
		require.Nil(t, job.checkpoint)
		require.Equal(t, 2, job.diskStep)
	}
	save(42, 2)
	cp, err := service.prepareVideoCheckpoint(job)
	require.NoError(t, err)
	defer cp.Close()
	require.Equal(t, seed, cp.Seed())
}

func TestWanVideoQueuedResumeDoesNotLoadSavedStep(t *testing.T) {
	_, service, router, _, _ := newImageTestService(t)
	profile := defaultVideoProfile()
	profile.Width, profile.Height, profile.Frames = 64, 64, 5
	job := &imageJob{
		ID: "resume-from-disk", RequestID: "resume-from-disk", Kind: "video", Status: "failed",
		ComputeBackend: "cpu", RAMOffload: true, EffectiveMode: "exclusive", Memory: &imageJobMemory{PeakRSSBytes: 8192},
		Video: &profile.VideoOptions, VideoWorkDir: service.root, ParentAssetID: "fixture/image.png",
		Generation: &imageGenerationSummary{Profile: profile.runtimeProfile("i2v")},
	}
	service.jobs = []*imageJob{job}
	frame := deletionFixture(t, service, "fixture", "image.png", false)
	frame.MIMEType = "image/png"
	service.assets[frame.AssetID] = frame
	service.workerStarted = true // Leave the job queued without loading the latent payload.
	base := "/api/videos/jobs/" + job.ID
	resume := func() *httptest.ResponseRecorder {
		return imageTestHTTP(router, "POST", base+"/resume", nil, "")
	}
	require.Equal(t, 409, resume().Code)
	writeQueueHistoryStep(t, job)
	job.discoverSavedStep()
	require.Equal(t, 1, job.diskStep)
	service.assetDeletions = map[string]imageAssetRecord{frame.AssetID: frame}
	require.Equal(t, 409, resume().Code)
	require.Empty(t, service.queue)
	delete(service.assetDeletions, frame.AssetID)
	require.NoError(t, os.Remove(frame.Path))
	require.Equal(t, 409, resume().Code)
	require.Empty(t, service.queue)
	require.NoError(t, os.WriteFile(frame.Path, imageUploadFixture(t, 22), 0600))
	finished := time.Now().UTC()
	job.FinishedAt = &finished
	recovery := filepath.Join(service.root, "job-state", job.ID+".json")
	require.NoError(t, writeImageJSON(recovery, job))
	// A removed or replaced checkpoint must not start a new attempt, lose
	// the previous receipt or reserve a worker before the file is repaired.
	path := job.videoCheckpointPath()
	require.NoError(t, os.Remove(path))
	require.Equal(t, 409, resume().Code)
	require.FileExists(t, recovery)
	require.Empty(t, service.queue)
	require.Same(t, job, service.jobs[0])
	writeQueueHistoryStep(t, job)
	data, err := os.ReadFile(path)
	require.NoError(t, err)
	binary.LittleEndian.PutUint32(data[16:], 2)
	binary.LittleEndian.PutUint32(data[28:], 0)
	binary.LittleEndian.PutUint32(data[28:], crc32.ChecksumIEEE(data))
	require.NoError(t, os.WriteFile(path, data, 0600))
	require.Equal(t, 409, resume().Code)
	require.FileExists(t, recovery)
	require.Empty(t, service.queue)
	require.Same(t, job, service.jobs[0])
	writeQueueHistoryStep(t, job)
	response := resume()
	require.Equal(t, 202, response.Code, response.Body.String())
	require.NoFileExists(t, recovery)
	require.Equal(t, 202, resume().Code)
	require.Len(t, service.queue, 1)
	queued := service.jobs[0]
	require.Nil(t, queued.checkpoint)
	require.Empty(t, queued.ComputeBackend)
	require.False(t, queued.RAMOffload)
	require.Empty(t, queued.EffectiveMode)
	require.Nil(t, queued.Memory)
	require.Equal(t, job.Generation.Profile, queued.Profile)

	// Simulate a crash after jobs.json was committed but before the old
	// recovery file could be unlinked. Recovery must match the same attempt.
	raw, err := json.Marshal(queued)
	require.NoError(t, err)
	var afterRestart imageJob
	require.NoError(t, json.Unmarshal(raw, &afterRestart))
	afterRestart.Status = "interrupted"
	restarted := &imageService{root: service.root, jobs: []*imageJob{&afterRestart}}
	require.NoError(t, writeImageJSON(recovery, job))
	restarted.recoverImageJobStates()
	require.Equal(t, "interrupted", afterRestart.Status)
	current := *queued
	current.Status, current.FinishedAt = "cancelled", &finished
	require.NoError(t, writeImageJSON(recovery, &current))
	restarted.recoverImageJobStates()
	require.Equal(t, "cancelled", afterRestart.Status)
	cancelled := imageTestHTTP(router, "POST", base+"/cancel", nil, "")
	require.Equal(t, 200, cancelled.Code)
	require.Equal(t, "cancelled", queued.Status)
	require.Empty(t, service.queue)
	require.Nil(t, queued.checkpoint)
}

func TestVideoProfileCannotOverwriteUnreadableConfig(t *testing.T) {
	_, svc, router, _, _ := newImageTestService(t)
	const endpoint = "/api/videos/config?mode=i2v"
	path := svc.videoProfilePath("i2v", "")
	update, err := json.Marshal(defaultVideoProfile())
	require.NoError(t, err)
	for _, saved := range []string{"null", `{"diffusion_model":`, `{"history":{"id":"previous"}}`, `{"window_prompts":["old"]}`} {
		require.NoError(t, os.WriteFile(path, []byte(saved), 0600))
		require.Equal(t, 500, imageTestHTTP(router, "GET", endpoint, nil, "").Code, saved)
		require.Equal(t, 500, imageTestHTTP(router, "PUT", endpoint, update, "application/json").Code, saved)
		after, err := os.ReadFile(path)
		require.NoError(t, err)
		require.Equal(t, saved, string(after))
	}
}

func TestVideoProfileRevisionProtectsWritesAndStartsButAllowsReplay(t *testing.T) {
	_, svc, router, _, _ := newImageTestService(t)
	svc.workerStarted = true // Keep the accepted request queued, without inference.
	const config = "/api/videos/config?mode=t2v"
	const start = "/api/videos/jobs?mode=t2v"
	do := func(method, path string, body []byte, revisions ...string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(method, path, bytes.NewReader(body))
		req.Header.Set("Content-Type", "application/json")
		for _, revision := range revisions {
			req.Header.Add("X-Wildgoose-Video-Revision", revision)
		}
		res := httptest.NewRecorder()
		router.ServeHTTP(res, req)
		return res
	}
	revision := func(res *httptest.ResponseRecorder) string {
		t.Helper()
		require.Equal(t, 200, res.Code, res.Body.String())
		var result struct {
			Profile  videoProfile
			Revision string `json:"profile_revision"`
		}
		require.NoError(t, json.Unmarshal(res.Body.Bytes(), &result))
		require.Equal(t, imageFingerprint(result.Profile), result.Revision)
		return result.Revision
	}
	conflict := func(res *httptest.ResponseRecorder) {
		t.Helper()
		require.Equal(t, 409, res.Code, res.Body.String())
		require.Contains(t, res.Body.String(), `"code":"video_profile_changed"`)
		require.Contains(t, res.Body.String(), "O perfil de vídeo mudou")
	}
	initial := revision(do("GET", config, nil))
	p := defaultVideoProfile()
	p.Diffusion = svc.config.Profiles[0].DiffusionModel
	p.Encoder, p.VAE = p.Diffusion, p.Diffusion
	p.Width, p.Height, p.Frames = 64, 64, 5
	body, err := json.Marshal(p)
	require.NoError(t, err)
	current := revision(do("PUT", config, body, initial))
	require.NotEqual(t, initial, current)
	require.Equal(t, current, revision(do("GET", config, nil)))
	conflict(do("PUT", config, body, ""))
	conflict(do("PUT", config, body, current, current))
	request := []byte(`{"request_id":"checked-video","prompt":"a forest","seed":123}`)
	conflict(do("POST", start, request, initial))
	require.Empty(t, svc.jobs)
	accepted := do("POST", start, request, current)
	require.Equal(t, 202, accepted.Code, accepted.Body.String())
	require.Len(t, svc.jobs, 1)
	id := svc.jobs[0].ID

	// Two independent windows save different edits based on the same revision.
	begin := make(chan struct{})
	responses := make(chan *httptest.ResponseRecorder, 2)
	for _, steps := range []int{6, 8} {
		edited := p
		edited.Steps = steps
		payload, err := json.Marshal(edited)
		require.NoError(t, err)
		go func() {
			<-begin
			responses <- do("PUT", config, payload, current)
		}()
	}
	close(begin)
	winner, loser := <-responses, <-responses
	if winner.Code == 409 {
		winner, loser = loser, winner
	}
	updated := revision(winner)
	conflict(loser)
	conflict(do("PUT", config, body, current))
	require.Equal(t, updated, revision(do("GET", config, nil)))
	require.NotEqual(t, current, updated)
	conflict(do("POST", start, []byte(`{"request_id":"new-video","prompt":"a forest"}`), current))
	replay := do("POST", start, request, current)
	require.Equal(t, 202, replay.Code, replay.Body.String())
	require.Contains(t, replay.Body.String(), id)
	require.Len(t, svc.jobs, 1)
	require.Equal(t, p.Steps, svc.jobs[0].Profile.Steps)
	require.Equal(t, p.Frames, svc.jobs[0].Video.Frames)
}

func TestMiniMaxVideoNormalProjectionAndPromptEdits(t *testing.T) {
	for _, normal := range []bool{false, true} {
		name := "windows-only"
		if normal {
			name = "normal-and-windows"
		}
		t.Run(name, func(t *testing.T) {
			_, svc, router, _, runner := newImageTestService(t)
			runner.wait = true
			runner.status = &imagegen.RunnerStatus{Ready: true, MiniMaxLiveProjection: true, MiniMaxNormalProjection: normal}
			p := defaultMiniMaxVideoProfile()
			weights := svc.config.Profiles[0].DiffusionModel
			p.Diffusion, p.VAE, p.Encoder, p.AudioVAE = weights, weights, weights, weights
			path := "?mode=t2v&recipe=" + p.Recipe
			body, err := json.Marshal(p)
			require.NoError(t, err)
			saved := imageTestHTTP(router, "PUT", "/api/videos/config"+path, body, "application/json")
			require.Equal(t, 200, saved.Code, saved.Body.String())
			for _, id := range []string{"left", "right"} {
				runner.entered = make(chan struct{})
				prompt := "Pássaro no céu\nFly " + id
				body, err := json.Marshal(map[string]string{"request_id": id, "prompt": prompt})
				require.NoError(t, err)
				res := imageTestHTTP(router, "POST", "/api/videos/jobs"+path, body, "application/json")
				require.Equal(t, 202, res.Code, res.Body.String())
				select {
				case <-runner.entered:
				case <-time.After(3 * time.Second):
					t.Fatal(imageTestHTTP(router, "GET", "/api/videos/jobs", nil, "").Body.String())
				}
				job := svc.jobs[len(svc.jobs)-1]
				require.Equal(t, prompt, runner.request.Prompt)
				require.False(t, runner.request.Video.LongEnabled())
				require.Nil(t, runner.request.SaveVideoCheckpoint)
				require.Equal(t, normal, runner.request.VideoProjection != nil)
				q := imageTestHTTP(router, "GET", "/api/videos/jobs?queue=true&projection="+job.ID, nil, "")
				require.Equal(t, normal, bytes.Contains(q.Body.Bytes(), []byte(`"can_project":true`)))
				require.NotContains(t, q.Body.String(), "Pássaro")
				imageTestHTTP(router, "POST", "/api/videos/jobs/"+job.ID+"/cancel", nil, "")
				require.Eventually(t, func() bool {
					svc.mu.Lock()
					defer svc.mu.Unlock()
					return imageTerminal(job.Status) && job.projection == nil
				}, 3*time.Second, 10*time.Millisecond)
			}
		})
	}
}

func TestMiniMaxVideoPauseAndCloseWithVoice(t *testing.T) {
	for _, name := range []string{"pause-then-close", "pause-after-save", "pause-corrupt-save", "close-running", "before-first-window", "power-loss"} {
		t.Run(name, func(t *testing.T) {
			saved := name == "pause-after-save" || name == "pause-corrupt-save"
			pause, committed := name == "pause-then-close" || saved, name != "before-first-window"
			server, svc, router, _, runner := newImageTestService(t)
			t.Setenv("WILDLLAMA_IMAGES_DIR", svc.root)
			runner.wait, runner.entered = true, make(chan struct{})
			runner.status = &imagegen.RunnerStatus{Ready: true, MiniMaxVideoWindows: true, MiniMaxLiveProjection: true}
			p := defaultMiniMaxVideoProfile()
			weights := svc.config.Profiles[0].DiffusionModel
			p.Diffusion, p.VAE, p.Encoder, p.AudioVAE = weights, weights, weights, weights
			p.Long = &imagegen.LongVideoOptions{Enabled: true, Method: "motion", Seconds: 3, Window: 39, Overlap: 22, Resume: true}
			path := "?mode=t2v&recipe=" + p.Recipe
			body, err := json.Marshal(p)
			require.NoError(t, err)
			res := imageTestHTTP(router, "PUT", "/api/videos/config"+path, body, "application/json")
			require.Equal(t, 200, res.Code, res.Body.String())
			wav := make([]byte, 44+64000)
			copy(wav, "RIFF....WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x00\x7d\x00\x00\x00\xfa\x00\x00\x02\x00\x10\x00data")
			binary.LittleEndian.PutUint32(wav[4:], uint32(len(wav)-8))
			binary.LittleEndian.PutUint32(wav[40:], uint32(len(wav)-44))
			body, err = json.Marshal(map[string]any{"request_id": "voice-pause", "prompt": "sunrise", "voice_reference_wav": wav})
			require.NoError(t, err)
			res = imageTestHTTP(router, "POST", "/api/videos/jobs"+path, body, "application/json")
			require.Equal(t, 202, res.Code, res.Body.String())
			select {
			case <-runner.entered:
			case <-time.After(3 * time.Second):
				t.Fatal(imageTestHTTP(router, "GET", "/api/videos/jobs", nil, "").Body.String())
			}
			job := svc.jobs[0]
			require.True(t, bytes.Equal(wav, runner.request.VoiceReference))
			seed := runner.request.Seed
			require.NotNil(t, runner.request.VideoCheckpoint)
			require.NotNil(t, runner.request.SaveVideoCheckpoint)
			target := job.videoCheckpointPath()
			require.NotEmpty(t, target)
			base := "/api/videos/jobs/" + job.ID
			queue := imageTestHTTP(router, "GET", "/api/videos/jobs?queue=true", nil, "")
			require.Contains(t, queue.Body.String(), `"can_pause":true`)
			require.NotContains(t, queue.Body.String(), "voice_digest")
			require.Contains(t, queue.Body.String(), `"can_project":true`)
			require.NotNil(t, runner.request.VideoProjection)
			watch := imageTestHTTP(router, "GET", "/api/videos/jobs?queue=true&projection="+job.ID+"&projection_start=1", nil, "")
			require.Equal(t, 200, watch.Code)
			require.Equal(t, "no-store", watch.Header().Get("Cache-Control"))
			require.NotContains(t, watch.Body.String(), `"projection":`)
			if committed {
				// Simulate a complete first window published by the native worker.
				size := job.latentSize()
				buf := make([]byte, 32+size)
				copy(buf, "WANSTEP1")
				binary.LittleEndian.PutUint64(buf[8:], uint64(seed))
				binary.LittleEndian.PutUint32(buf[16:], 1)
				binary.LittleEndian.PutUint32(buf[24:], uint32(size))
				binary.LittleEndian.PutUint32(buf[28:], crc32.ChecksumIEEE(buf))
				fixture := filepath.Join(svc.root, "fixture.step")
				require.NoError(t, os.WriteFile(fixture, buf, 0600))
				cp, err := imagegen.LoadVideoCheckpoint(fixture, size, job.Video.Windows())
				require.NoError(t, err)
				*runner.request.VideoCheckpoint = *cp
			}
			var restarted *imageService
			if saved {
				runner.request.SaveVideoCheckpoint(runner.request.VideoCheckpoint)
				require.FileExists(t, target)
				require.FileExists(t, target+".voice")
				if name == "pause-corrupt-save" {
					bytes, err := os.ReadFile(target)
					require.NoError(t, err)
					bytes[len(bytes)-1] ^= 1
					require.NoError(t, os.WriteFile(target, bytes, 0600))
				}
			}
			if name == "power-loss" {
				// Load only what was durable while the first server was still
				// running. No pause, graceful shutdown or access to its RAM.
				runner.request.SaveVideoCheckpoint(runner.request.VideoCheckpoint)
				require.FileExists(t, target)
				require.FileExists(t, target+".voice")
				watch := imageTestHTTP(router, "GET", "/api/videos/jobs?queue=true", nil, "")
				require.Contains(t, watch.Body.String(), `"checkpoint_step":1`)
				require.NotContains(t, watch.Body.String(), `"resume_step"`)
				// The machine stopped mid-replacement. Ignore an incomplete
				// file and restore the previous confirmed checkpoint.
				require.NoError(t, os.WriteFile(target+".partial", []byte("incomplete"), 0600))
				restarted = (&Server{}).imageService()
				require.NoFileExists(t, target+".partial")
				require.Len(t, restarted.jobs, 1)
				require.Equal(t, 1, restarted.jobs[0].resumableStep())
				require.Empty(t, restarted.jobs[0].Error)
				require.Empty(t, restarted.queue)
			}
			if pause {
				for range 2 {
					res = imageTestHTTP(router, "POST", base+"/pause", nil, "")
					require.Equal(t, 202, res.Code, res.Body.String())
				}
				require.Eventually(t, func() bool {
					svc.mu.Lock()
					defer svc.mu.Unlock()
					return job.Status == "paused" && job.resumableStep() == 1
				}, 3*time.Second, 10*time.Millisecond)
				if name == "pause-after-save" {
					require.Nil(t, job.checkpoint, "paused jobs must not accumulate duplicate RAM mappings")
					require.Equal(t, 1, job.diskStep)
				} else if name == "pause-corrupt-save" {
					require.Equal(t, 1, job.checkpoint.Step())
					require.NotEmpty(t, job.CheckpointError)
					// Repair the damaged copy from RAM during shutdown.
					require.NoError(t, os.Remove(target))
				} else {
					require.NoFileExists(t, target)
					require.NoFileExists(t, target+".voice")
				}
			}
			require.NoError(t, server.shutdownMedia())
			require.Equal(t, "paused", job.Status)
			require.Empty(t, job.Error)
			require.FileExists(t, target+".voice")
			history, err := os.ReadFile(filepath.Join(svc.root, "jobs.json"))
			require.NoError(t, err)
			require.NotContains(t, string(history), "UklGR")
			if restarted == nil {
				restarted = (&Server{}).imageService()
			}
			defer restarted.shutdownCancel()
			restarted.workerStarted = true
			require.Len(t, restarted.jobs, 1)
			loaded := restarted.jobs[0]
			require.Equal(t, "paused", loaded.Status)
			require.Equal(t, committed, job.diskStep == 1)
			require.Equal(t, job.diskStep, loaded.resumableStep())
			require.Nil(t, loaded.voiceReference)
			require.NoError(t, os.WriteFile(target+".voice", []byte("wrong"), 0600))
			status, _ := restarted.resumeVideo(job.ID)
			require.Equal(t, 409, status)
			require.NoError(t, os.WriteFile(target+".voice", wav, 0600))
			status, data := restarted.resumeVideo(job.ID)
			require.Equal(t, 202, status, data)
			current := <-restarted.queue
			require.True(t, bytes.Equal(wav, current.voiceReference))
			require.NotNil(t, current.Profile.Seed)
			require.Equal(t, seed, *current.Profile.Seed)
			checkpoint, err := restarted.prepareVideoCheckpoint(current)
			require.NoError(t, err)
			require.Equal(t, loaded.diskStep, checkpoint.Step())
			current.cancel()
			current.finishVideoInterruption(true)
			status, _ = restarted.clearVideoHistory(current.ID)
			require.Equal(t, 200, status)
			require.NoFileExists(t, target)
			require.NoFileExists(t, target+".voice")
		})
	}
}

func TestVideoRecoveryRejectsMismatchedSeedBeforeQueueing(t *testing.T) {
	_, service, _, _, _ := newImageTestService(t)
	job := pausedVideoFixture(service.root, "seed-check", "unused")
	job.Video.History = nil
	profile := &job.Generation.Profile
	profile.Width, profile.Height = 64, 64
	seed := int64(23)
	profile.Seed = &seed
	service.workerStarted = true
	service.jobs = []*imageJob{job}
	writeQueueHistoryStep(t, job) // valid checkpoint for seed zero
	job.discoverSavedStep()
	require.Zero(t, job.diskStep)
	require.True(t, job.unreadableStep)
	require.NotEmpty(t, job.PersistenceError)
	require.True(t, job.canResumeVideo(), "keep original inputs for repair")
	status, _ := service.resumeVideo(job.ID)
	require.Equal(t, 409, status)
	require.Empty(t, service.queue)
	require.Same(t, job, service.jobs[0])

	data, err := os.ReadFile(job.videoCheckpointPath())
	require.NoError(t, err)
	binary.LittleEndian.PutUint64(data[8:], uint64(seed))
	binary.LittleEndian.PutUint32(data[28:], 0)
	binary.LittleEndian.PutUint32(data[28:], crc32.ChecksumIEEE(data))
	require.NoError(t, os.WriteFile(job.videoCheckpointPath(), data, 0600))
	status, _ = service.resumeVideo(job.ID)
	require.Equal(t, 202, status)
	current := <-service.queue
	require.Equal(t, 1, current.diskStep)
	require.Nil(t, current.checkpoint, "no mapping until the worker is ready")
	current.cancel()
}

func TestMiniMaxVideoVoicePrivateAndIdempotent(t *testing.T) {
	_, svc, router, _, _ := newImageTestService(t)
	svc.workerStarted = true // Hold in the real queue until cancellation.
	profile := defaultMiniMaxVideoProfile()
	weights := svc.config.Profiles[0].DiffusionModel
	profile.Diffusion, profile.VAE, profile.Encoder, profile.AudioVAE = weights, weights, weights, weights
	path := "?mode=t2v&recipe=" + profile.Recipe
	body, err := json.Marshal(profile)
	require.NoError(t, err)
	saved := imageTestHTTP(router, "PUT", "/api/videos/config"+path, body, "application/json")
	require.Equal(t, 200, saved.Code, saved.Body.String())
	require.Contains(t, saved.Body.String(), `"voice_reference_supported":true`)
	start := func(sample []byte) *httptest.ResponseRecorder {
		data, err := json.Marshal(map[string]any{"request_id": "h3-voice", "prompt": "Olá", "voice_reference_wav": sample})
		require.NoError(t, err)
		return imageTestHTTP(router, "POST", "/api/videos/jobs"+path, data, "application/json")
	}
	require.Equal(t, 400, start([]byte("not audio")).Code)
	wav := make([]byte, 44+640000)
	copy(wav, "RIFF....WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x00\x7d\x00\x00\x00\xfa\x00\x00\x02\x00\x10\x00data")
	binary.LittleEndian.PutUint32(wav[4:], uint32(len(wav)-8))
	binary.LittleEndian.PutUint32(wav[40:], uint32(len(wav)-44))
	out := start(wav)
	require.Equal(t, 202, out.Code, out.Body.String())
	require.NotContains(t, out.Body.String(), "UklGR")
	require.NotContains(t, out.Body.String(), "voice_reference_wav")
	require.Equal(t, 202, start(wav).Code)
	require.Len(t, svc.jobs, 1)
	job := svc.jobs[0]
	require.True(t, bytes.Equal(wav, job.voiceReference))
	require.Nil(t, cloneImageJobLocked(job).voiceReference)
	wav[64]++
	require.Equal(t, 409, start(wav).Code)
	cancelled := imageTestHTTP(router, "POST", "/api/videos/jobs/"+job.ID+"/cancel", nil, "")
	require.Equal(t, 200, cancelled.Code, cancelled.Body.String())
	require.Nil(t, job.voiceReference)
}

func TestMiniMaxTinyIndependentInstall(t *testing.T) {
	_, svc, router, _, _ := newImageTestService(t)
	svc.transferStarted = true
	base := defaultMiniMaxVideoProfile()
	base.Diffusion = filepath.Join(svc.root, "original.safetensors")
	base.Width, base.Height, base.Frames, base.Reserve = 768, 1024, 141, 64
	base.AttentionBackend = imagegen.MiniMaxAttentionFlash4
	require.NoError(t, writeImageJSON(svc.videoProfilePath("i2v", base.Recipe), base))
	tiny := imagegen.MiniMaxTinyPackageID
	url := "/api/videos/config?mode=i2v&recipe=" + tiny
	get := imageTestHTTP(router, "GET", url, nil, "")
	require.Equal(t, 200, get.Code)
	var info struct {
		Profile    videoProfile
		Components []imagegen.Component
	}
	require.NoError(t, json.Unmarshal(get.Body.Bytes(), &info))
	require.Equal(t, imagegen.MiniMaxVideoComponentsFor(tiny), info.Components)
	require.Equal(t, tiny, info.Profile.Recipe)
	require.Empty(t, info.Profile.Diffusion)
	require.Equal(t, base.Width, info.Profile.Width)
	require.Equal(t, base.Reserve, info.Profile.Reserve)
	require.Equal(t, base.AttentionBackend, info.Profile.AttentionBackend)
	require.Equal(t, imagegen.MiniMaxTinyI2V, info.Profile.runtimeProfile("i2v").ModelID)
	require.True(t, info.Profile.runtimeProfile("t2v").IsMiniMaxVideoT2V())
	for _, recipe := range []string{base.Recipe, tiny} {
		body, err := json.Marshal(map[string]string{"request_id": recipe})
		require.NoError(t, err)
		res := imageTestHTTP(router, "POST", "/api/videos/install?mode=t2v&recipe="+recipe, body, "application/json")
		require.Equal(t, 202, res.Code, res.Body.String())
	}
	require.Len(t, svc.jobs, 2)
	job := svc.jobs[1]
	require.Equal(t, tiny, job.ModelID)
	files := map[string]string{"diffusion": filepath.Join(svc.root, "tiny.safetensors"), "text_encoder": "shared.gguf", "vae": "video.safetensors", "audio_vae": "audio.safetensors"}
	require.NoError(t, svc.applyVideoPackage(job, files))
	for _, mode := range []string{"t2v", "i2v"} {
		got, err := svc.loadVideoRecipe(mode, tiny)
		require.NoError(t, err)
		require.Equal(t, files["diffusion"], got.Diffusion)
		original, err := svc.loadVideoRecipe(mode, base.Recipe)
		require.NoError(t, err)
		require.Equal(t, base, original)
	}
	require.ErrorContains(t, svc.applyVideoPackage(job, files), "editados")
}

func TestMiniMaxVideoSelectionInstallAndSharedSettings(t *testing.T) {
	_, svc, router, _, _ := newImageTestService(t)
	svc.transferStarted = true // inspect real enqueue without initiating downloads
	recipe := imagegen.MiniMaxVideoPackageID
	url := "/api/videos/config?mode=t2v&recipe=" + recipe
	get := imageTestHTTP(router, "GET", url, nil, "")
	require.Equal(t, 200, get.Code)
	var result struct {
		Profile    videoProfile
		Components []imagegen.Component
		Limits     imagegen.VideoLimits
	}
	require.NoError(t, json.Unmarshal(get.Body.Bytes(), &result))
	require.Len(t, result.Components, 4)
	p := result.Profile
	require.Equal(t, recipe, p.Recipe)
	require.Equal(t, imagegen.MiniMaxAttentionFlash, p.AttentionBackend)
	require.Contains(t, get.Body.String(), `"attention_backends":["flash","sage"]`)
	require.Equal(t, 8, p.Steps)
	require.Equal(t, 24, p.FPS)
	require.Equal(t, imagegen.VideoLimits{MinFrames: 5, MaxFrames: 362, FrameStep: 17, MinFPS: 24, MaxFPS: 24}, result.Limits)
	p.Frames = result.Limits.MaxFrames
	p.AttentionBackend = imagegen.MiniMaxAttentionSage
	body, err := json.Marshal(p)
	require.NoError(t, err)
	estimate := imageTestHTTP(router, "POST", "/api/videos/memory?mode=t2v&recipe="+recipe, body, "application/json")
	require.Equal(t, 200, estimate.Code, estimate.Body.String())
	require.Contains(t, estimate.Body.String(), `"latent_frames":107`)
	require.Equal(t, 200, imageTestHTTP(router, "PUT", url, body, "application/json").Code)
	require.Equal(t, 400, imageTestHTTP(router, "PUT", "/api/videos/config", body, "application/json").Code)
	other, err := svc.loadVideoRecipe("i2v", recipe)
	require.NoError(t, err)
	require.Equal(t, p, other)
	require.True(t, other.runtimeProfile("i2v").SageAttention)
	require.Equal(t, 202, imageTestHTTP(router, "POST", "/api/videos/install", []byte(`{"request_id":"wan-one"}`), "application/json").Code)
	for _, mode := range []string{"t2v", "i2v"} {
		res := imageTestHTTP(router, "POST", "/api/videos/install?mode="+mode+"&recipe="+recipe, []byte(`{"request_id":"h3-`+mode+`"}`), "application/json")
		require.Equal(t, 202, res.Code, res.Body.String())
	}
	require.Len(t, svc.jobs, 2)
	job := svc.jobs[1]
	require.Equal(t, recipe, job.ModelID)
	files := map[string]string{"diffusion": "h3.safetensors", "text_encoder": "shared.gguf", "vae": "video.safetensors", "audio_vae": "audio.safetensors"}
	require.NoError(t, svc.applyVideoPackage(job, files))
	installed, err := svc.loadVideoRecipe("i2v", recipe)
	require.NoError(t, err)
	// Installation updates the shared profile, invalidating open T2V drafts.
	check := imageTestHTTP(router, "GET", url, nil, "")
	require.Contains(t, check.Body.String(), `"profile_revision":"`+imageFingerprint(installed)+`"`)
	req := httptest.NewRequest("PUT", url, bytes.NewReader(body))
	req.Header.Set(videoRevisionHeader, imageFingerprint(p))
	stale := httptest.NewRecorder()
	router.ServeHTTP(stale, req)
	require.Equal(t, 409, stale.Code, stale.Body.String())
	require.Contains(t, stale.Body.String(), "video_profile_changed")
	require.Equal(t, files["audio_vae"], installed.AudioVAE)
	require.Equal(t, p.Frames, installed.Frames)
	require.Equal(t, imagegen.MiniMaxAttentionSage, installed.AttentionBackend)
	wan, err := svc.loadVideoProfile("i2v")
	require.NoError(t, err)
	require.Empty(t, wan.Diffusion)
	require.Equal(t, imagegen.WanAttentionCuTe, wan.AttentionBackend)
	require.ErrorContains(t, svc.applyVideoPackage(job, files), "editados")
	require.NoError(t, os.WriteFile(svc.videoProfilePath("i2v", recipe), []byte(`{"attention_backend":"auto"}`), 0600))
	legacy, err := svc.loadVideoRecipe("t2v", recipe)
	require.NoError(t, err)
	require.Equal(t, imagegen.MiniMaxAttentionFlash, legacy.AttentionBackend)
}

func TestMiniMaxWindowPromptRequest(t *testing.T) {
	_, svc, router, _, runner := newImageTestService(t)
	svc.workerStarted = true
	runner.status = &imagegen.RunnerStatus{Ready: true, MiniMaxVideoWindows: true, MiniMaxWindowPrompts: true}
	p := defaultMiniMaxVideoProfile()
	weights := svc.config.Profiles[0].DiffusionModel
	p.Diffusion, p.VAE, p.Encoder, p.AudioVAE = weights, weights, weights, weights
	p.Long = &imagegen.LongVideoOptions{Enabled: true, Method: "motion", Seconds: 3, Window: 39, Overlap: 22}
	path := "?mode=t2v&recipe=" + p.Recipe
	body, err := json.Marshal(p)
	require.NoError(t, err)
	saved := imageTestHTTP(router, "PUT", "/api/videos/config"+path, body, "application/json")
	require.Equal(t, 200, saved.Code, saved.Body.String())
	require.Contains(t, saved.Body.String(), "\"window_prompts_supported\":true")
	start := func(id string, prompts []string) *httptest.ResponseRecorder {
		req := map[string]any{"request_id": id, "prompt": "river"}
		if prompts != nil {
			req["window_prompts"] = prompts
		}
		data, e := json.Marshal(req)
		require.NoError(t, e)
		return imageTestHTTP(router, "POST", "/api/videos/jobs"+path, data, "application/json")
	}
	require.Equal(t, 400, start("by-window", []string{"a", "b"}).Code)
	require.Equal(t, 400, start("by-window", []string{"a", " ", "c"}).Code)
	prompts := []string{"first\nscene", "middle", "end"}
	accepted := start("by-window", prompts)
	require.Equal(t, 202, accepted.Code, accepted.Body.String())
	require.Equal(t, 202, start("by-window", prompts).Code)
	require.Equal(t, 409, start("by-window", nil).Code)
	require.Len(t, svc.jobs, 1)
	j := svc.jobs[0]
	require.Equal(t, prompts, j.Video.WindowPrompts)
	var record storedVideo
	record.fromJob(j)
	require.Equal(t, prompts, record.Details.WindowPrompts)
	cloneImageJobLocked(j).Video.WindowPrompts[1] = "change"
	record.Details.WindowPrompts[2] = "change"
	require.Equal(t, prompts, j.Video.WindowPrompts)
	queue := imageTestHTTP(router, "GET", "/api/videos/jobs?queue=true", nil, "")
	require.Equal(t, 200, queue.Code)
	require.NotContains(t, queue.Body.String(), "window_prompts")
	require.Equal(t, prompts, j.Video.WindowPrompts)
	p.WindowPrompts = prompts
	body, err = json.Marshal(p)
	require.NoError(t, err)
	require.Equal(t, 400, imageTestHTTP(router, "PUT", "/api/videos/config"+path, body, "application/json").Code)
	require.Equal(t, 202, start("without-steps", nil).Code)
	for _, job := range svc.jobs {
		if job.RequestID == "without-steps" {
			require.Nil(t, job.Video.WindowPrompts)
			require.Empty(t, job.Video.Story)
			require.Equal(t, "river", job.Request.Prompt)
		}
	}
}

func TestMiniMaxLongVideoRequestAndProfile(t *testing.T) {
	_, svc, router, _, runner := newImageTestService(t)
	svc.workerStarted = true
	runner.status = &imagegen.RunnerStatus{Ready: true, MiniMaxVideoWindows: true}
	p := defaultMiniMaxVideoProfile()
	weights := svc.config.Profiles[0].DiffusionModel
	p.Diffusion, p.VAE, p.Encoder, p.AudioVAE = weights, weights, weights, weights
	p.Long = &imagegen.LongVideoOptions{Enabled: true, Method: "context", Seconds: 60, Window: 141, Overlap: 22, Resume: true}
	path := "?mode=t2v&recipe=" + p.Recipe
	body, err := json.Marshal(p)
	require.NoError(t, err)
	saved := imageTestHTTP(router, "PUT", "/api/videos/config"+path, body, "application/json")
	require.Equal(t, 200, saved.Code, saved.Body.String())
	require.Contains(t, saved.Body.String(), "\x22long_video_supported\x22:true")
	require.Contains(t, saved.Body.String(), `"long_video_autosave":true`)
	require.Contains(t, saved.Body.String(), `"window_count_supported":true`)
	start := func(story string) *httptest.ResponseRecorder {
		data, err := json.Marshal(map[string]any{"request_id": "h3-timeline", "story": story, "prompt": "sunrise"})
		require.NoError(t, err)
		return imageTestHTTP(router, "POST", "/api/videos/jobs"+path, data, "application/json")
	}
	require.Equal(t, 400, start("day\n\nnight").Code)
	result := start("day\nnight")
	require.Equal(t, 202, result.Code, result.Body.String())
	require.Equal(t, 409, start("other").Code)
	require.Equal(t, 202, start("day\nnight").Code)
	require.Len(t, svc.jobs, 1)
	job := svc.jobs[0]
	require.Equal(t, 1440, job.Video.OutputFrames())
	require.Equal(t, "day\nnight", job.Video.Story)
	queue := imageTestHTTP(router, "GET", "/api/videos/jobs?queue=true", nil, "")
	require.Equal(t, 200, queue.Code)
	require.NotContains(t, queue.Body.String(), "\"story\"")
	var record storedVideo
	record.fromJob(job)
	require.Equal(t, 12, record.Details.Windows)
	require.Equal(t, "day\nnight", record.Details.Story)
	require.True(t, record.Details.Timeline.Resume)
	record.Details.Timeline.Seconds = 7
	require.Equal(t, 60, job.Video.Long.Seconds)
	copy := cloneImageJobLocked(job)
	copy.Video.Long.Seconds = 12
	require.Equal(t, 60, job.Video.Long.Seconds)
	stored, err := svc.loadVideoRecipe("t2v", p.Recipe)
	require.NoError(t, err)
	require.Empty(t, stored.Story)
	require.Equal(t, 56, stored.Frames)
	require.NotEmpty(t, job.videoCheckpointPath())
	require.Equal(t, 200, imageTestHTTP(router, "POST", "/api/videos/jobs/"+job.ID+"/cancel", nil, "").Code)
	p.Long.Seconds, p.Long.WindowCount, p.Long.Window = 0, 3, 158
	body, err = json.Marshal(p)
	require.NoError(t, err)
	saved = imageTestHTTP(router, "PUT", "/api/videos/config"+path, body, "application/json")
	require.Equal(t, 200, saved.Code, saved.Body.String())
	stored, err = svc.loadVideoRecipe("t2v", p.Recipe)
	require.NoError(t, err)
	require.Equal(t, 430, stored.OutputFrames())
	require.Equal(t, 3, stored.Windows())
}

func TestMiniMaxDenseAttentionConfig(t *testing.T) {
	_, _, router, _, runner := newImageTestService(t)
	const recipe = imagegen.MiniMaxVideoPackageID
	url := "/api/videos/config?mode=t2v&recipe=" + recipe
	var response struct {
		Profile videoProfile
		Options []string `json:"attention_backends"`
	}
	get := func(mode string) {
		t.Helper()
		r := imageTestHTTP(router, "GET", "/api/videos/config?mode="+mode+"&recipe="+recipe, nil, "")
		require.Equal(t, 200, r.Code)
		require.NoError(t, json.Unmarshal(r.Body.Bytes(), &response))
	}
	get("t2v")
	save := func(choice string, want int) {
		t.Helper()
		p := response.Profile
		p.AttentionBackend = choice
		b, err := json.Marshal(p)
		require.NoError(t, err)
		r := imageTestHTTP(router, "PUT", url, b, "application/json")
		require.Equal(t, want, r.Code, r.Body.String())
	}
	require.Equal(t, []string{"flash", "sage"}, response.Options)
	save("cudnn", 400)
	get("i2v")
	require.Equal(t, "flash", response.Profile.AttentionBackend)
	runner.status = &imagegen.RunnerStatus{Ready: true, MiniMaxVideoFlash4: true, MiniMaxVideoCuDNN: true}
	for _, choice := range []string{"flash4", "cudnn", "flash", "sage"} {
		save(choice, 200)
		get("i2v")
		require.Contains(t, response.Options, choice)
		require.Equal(t, choice, response.Profile.AttentionBackend)
	}
}
