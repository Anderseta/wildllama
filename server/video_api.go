package server

import (
	"bufio"
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/imagegen"
)

// Video settings are independent of the active image and chat profiles.
type videoProfile struct {
	Recipe     string  `json:"recipe,omitempty"`
	AudioVAE   string  `json:"audio_vae,omitempty"`
	Diffusion  string  `json:"diffusion_model"`
	Encoder    string  `json:"text_encoder"`
	VAE        string  `json:"vae"`
	Vision     string  `json:"vision_encoder"`
	Vocabulary string  `json:"tokenizer,omitempty"`
	Width      int     `json:"width"`
	Height     int     `json:"height"`
	Steps      int     `json:"steps"`
	CFG        float64 `json:"cfg_scale"`
	imagegen.VideoOptions
	Reserve int `json:"vram_reserve_mib"`
	RAM     int `json:"max_ram_mib"`
}

func defaultVideoProfile() videoProfile {
	return videoProfile{Width: 832, Height: 480, Steps: 4, CFG: 1, VideoOptions: imagegen.VideoOptions{Frames: 33, FPS: 16, AttentionBackend: imagegen.WanAttentionCuTe}, Reserve: imagegen.DefaultVRAMReserveMiB}
}

func defaultMiniMaxVideoProfile() videoProfile {
	return videoProfile{Recipe: imagegen.MiniMaxVideoPackageID, Width: 832, Height: 480, Steps: 8, CFG: 1, VideoOptions: imagegen.VideoOptions{Frames: 56, FPS: 24, AttentionBackend: imagegen.MiniMaxAttentionFlash}, Reserve: imagegen.DefaultVRAMReserveMiB}
}

func (p videoProfile) runtimeProfile(mode string) imageProfile {
	if imagegen.IsMiniMaxVideoRecipe(p.Recipe) {
		name := "MiniMax H3 · TriPRISM TurboFusion W4A8"
		if p.Recipe == imagegen.MiniMaxTinyPackageID {
			name = "MiniMax H3-Tiny 17B · Sulphur3 W4A8"
		}
		model := p.Recipe + "-i2v"
		if mode == "t2v" {
			model = p.Recipe + "-t2v"
		}
		return imageProfile{Name: name, ExecutionMode: "exclusive", Profile: imagegen.Profile{ID: model, ModelID: model,
			DiffusionModel: p.Diffusion, TextEncoder: p.Encoder, VisionEncoder: p.Encoder, VAE: p.VAE, AudioVAE: p.AudioVAE,
			Width: p.Width, Height: p.Height, Steps: p.Steps, CFGScale: p.CFG, Sampler: "euler", Scheduler: "discrete",
			OffloadToCPU: true, StageComponents: true, FlashAttention: true, SageAttention: p.MiniMaxAttentionPreference() == imagegen.MiniMaxAttentionSage, VAETiling: true, MaxRAMMiB: p.RAM, VRAMReserveMiB: p.Reserve}}
	}
	model := imagegen.WanRapidI2V
	if mode == "t2v" {
		model = imagegen.WanRapidT2V
	}
	return imageProfile{Name: "Wan Rapid v10", ExecutionMode: "exclusive", Profile: imagegen.Profile{ID: model, ModelID: model,
		DiffusionModel: p.Diffusion, TextEncoder: p.Encoder, VAE: p.VAE, VisionEncoder: p.Vision, Tokenizer: p.Vocabulary,
		Width: p.Width, Height: p.Height, Steps: p.Steps, CFGScale: p.CFG, Sampler: "euler_a", Scheduler: "beta",
		OffloadToCPU: true, StageComponents: true, FlashAttention: true, VAETiling: true, MaxRAMMiB: p.RAM, VRAMReserveMiB: p.Reserve}}
}

// Imported video provides history latents instead of a separate first-frame
// picture. Measurements and job admission must describe the same pipeline.
func (p *videoProfile) resolveInput(mode string, voice bool) string {
	if p.History != nil {
		mode = "t2v"
	}
	if p.LongEnabled() {
		// Ref2VA is always used for a picture with a private voice sample.
		effective := *p.Long
		effective.KeepReference = mode == "i2v" && (effective.KeepReference || voice)
		p.Long = &effective
	}
	return mode
}

func (p videoProfile) validate(mode string) error {
	profile := p.runtimeProfile(mode).Profile
	if err := p.VideoOptions.ValidateFor(profile); err != nil {
		return err
	}
	if err := imagegen.ValidateProfile(profile); err != nil {
		return err
	}
	for _, path := range []string{p.Diffusion, p.Encoder, p.VAE, p.Vision, p.AudioVAE} {
		if path == "" {
			continue
		}
		ext := strings.ToLower(filepath.Ext(path))
		if !filepath.IsAbs(path) || (ext != ".gguf" && ext != ".safetensors") || strings.ContainsAny(path, "\x00\r\n") {
			return errors.New("select an absolute GGUF or safetensors component path")
		}
	}
	return nil
}

type videoRecord struct {
	Bytes             int64     `json:"bytes,omitempty"`
	ModifiedNS        int64     `json:"modified_ns,omitempty"`
	FrameAssetID      string    `json:"frame_asset_id,omitempty"`
	AttentionUsed     string    `json:"attention_used,omitempty"`
	GenerationSeconds float64   `json:"generation_seconds,omitempty"`
	ID                string    `json:"id"`
	Path              string    `json:"path"`
	Seed              int64     `json:"seed,string"`
	Created           time.Time `json:"created_at"`
	Frames            int       `json:"frames"`
	FPS               int       `json:"fps"`
}

// Repair the old Sage fallback label only when the original failure contains
// the native planner's measurements. Preserve the stage and native diagnostic.
func (j *imageJob) repairWanMemoryDiagnostic() {
	const old = "SageAttention FP8 exige uma GPU CUDA compatível. Libere VRAM ou escolha CuTe para permitir a tentativa na CPU."
	if j.Video == nil || j.Status != "failed" || j.HistoryCleared || !strings.HasPrefix(j.Error, old+"\nimage runner failed: exit status 75:") {
		return
	}
	if reason := imagegen.WanVRAMShortfall(j.Error); reason != "" {
		j.Error = reason + strings.TrimPrefix(j.Error, old)
		if strings.HasPrefix(j.VideoMemoryIssue, old) {
			j.VideoMemoryIssue = reason + strings.TrimPrefix(j.VideoMemoryIssue, old)
		}
	}
}

func (v *imageService) registerVideoResult(job *imageJob, result imagegen.Result) error {
	r := videoRecord{AttentionUsed: result.VideoAttentionUsed, GenerationSeconds: job.PriorVideoSeconds + result.DurationSeconds, ID: job.ID, Path: result.Path, Seed: result.Seed, Created: time.Now().UTC(), Frames: job.Video.PublishedFrames(), FPS: job.Video.FPS}
	if dir := job.Config.OutputDir; dir != "" && filepath.Clean(result.Path) != filepath.Join(dir, job.ID, "video.webm") {
		return errors.New("video runner returned an unexpected output path")
	}
	info, err := videoOutputInfo(job.ID, r)
	if err != nil {
		return err
	}
	r.Bytes, r.ModifiedNS = info.Size(), info.ModTime().UnixNano()
	v.mu.Lock()
	defer v.mu.Unlock()
	stored := storedVideo{videoRecord: r}
	if v.assets[job.ParentAssetID].VideoFrame {
		r.FrameAssetID = job.ParentAssetID
		stored.FrameAssetID = r.FrameAssetID
	}
	stored.fromJob(job)
	// The runner has committed a validated file. A locked gallery record
	// must not turn that file into an orphan, even during text restoration.
	r = stored.videoRecord
	job.VideoFile = &r
	if err := v.writeVideoRecordLocked(stored); err != nil {
		job.VideoRecordPending = true
		v.persistImageJobStateLocked(job)
		return fmt.Errorf("vídeo salvo, mas não foi possível registrar na galeria: %w", err)
	}
	return nil
}

func (v *imageService) writeVideoRecordLocked(stored storedVideo) error {
	path := v.videoRecordPath(stored.ID)
	if err := imageWriteAllowed(path); err != nil {
		return err
	}
	// Both publication and the final timing update run under the queue
	// lock. Avoid copying and indenting the entire escaped storyboard.
	if err := writeMediaTemp(path, func(f *os.File) error {
		return json.NewEncoder(videoJSONWriter{f}).Encode(stored)
	}); err != nil {
		return err
	}
	if v.videoArchive != nil {
		v.videoArchive[stored.ID] = stored.videoRecord
	}
	v.videoRevision++
	return nil
}

func (v *imageService) loadVideoProfile(mode string) (videoProfile, error) {
	return v.loadVideoRecipe(mode, "")
}

func (v *imageService) videoProfilePath(mode, recipe string) string {
	if imagegen.IsMiniMaxVideoRecipe(recipe) {
		return filepath.Join(v.root, "video-"+recipe+".json")
	}
	return filepath.Join(v.root, "video-"+mode+".json")
}

func (v *imageService) loadVideoRecipe(mode, recipe string) (videoProfile, error) {
	p := defaultVideoProfile()
	if imagegen.IsMiniMaxVideoRecipe(recipe) {
		p = defaultMiniMaxVideoProfile()
		p.Recipe = recipe
	}
	data, err := os.ReadFile(v.videoProfilePath(mode, recipe))
	if errors.Is(err, os.ErrNotExist) {
		// Start Tiny with the user's H3 settings. Never import the original
		// diffusion path. Saving or installing creates an independent profile.
		if recipe == imagegen.MiniMaxTinyPackageID {
			if base, e := v.loadVideoRecipe(mode, imagegen.MiniMaxVideoPackageID); e == nil {
				p.Width, p.Height, p.Frames = base.Width, base.Height, base.Frames
				p.AttentionBackend, p.Reserve, p.RAM = base.AttentionBackend, base.Reserve, base.RAM
			}
		}
		return p, nil
	}
	if err == nil {
		err = decodeMediaConfig(data, &p)
		if err == nil && p.Recipe != recipe {
			return videoProfile{}, errors.New("video profile selection mismatch")
		}
		if err == nil && (p.History != nil || p.Story != "" || p.WindowPrompts != nil) {
			return videoProfile{}, errors.New("saved video profile contains job-specific history or prompts")
		}
		if imagegen.IsMiniMaxVideoRecipe(recipe) {
			p.AttentionBackend = p.MiniMaxAttentionPreference()
		}
	}
	return p, err
}
func videoSelection(c *gin.Context) (string, string, bool) {
	mode := c.DefaultQuery("mode", "i2v")
	if mode != "i2v" && mode != "t2v" {
		c.JSON(400, gin.H{"error": "unknown video mode"})
		return "", "", false
	}
	recipe := c.Query("recipe")
	if recipe != "" && !imagegen.IsMiniMaxVideoRecipe(recipe) {
		c.JSON(400, gin.H{"error": "unknown video profile"})
		return "", "", false
	}
	return mode, recipe, true
}

func (s *Server) registerVideoRoutes(r *gin.Engine) {
	r.POST("/api/videos/sources", s.videoPrepareHandler)
	r.GET("/api/videos/sources/:id", s.videoSourceHandler)
	r.HEAD("/api/videos/sources/:id", s.videoSourceHandler)
	r.DELETE("/api/videos/sources/:id", s.requireMediaJobHistory, s.videoSourceHandler)
	r.GET("/api/videos/config", s.videoConfigHandler)
	r.PUT("/api/videos/config", s.videoConfigHandler)
	r.POST("/api/videos/memory", s.videoMemoryHandler)
	r.POST("/api/videos/install", s.requireMediaJobHistory, s.videoInstallHandler)
	jobs := r.Group("/api/videos/jobs", s.requireMediaJobHistory)
	jobs.GET("", s.videoJobsHandler)
	r.GET("/api/videos/gallery", s.videoGalleryHandler)
	r.DELETE("/api/videos/gallery", s.videoGalleryHandler)
	r.GET("/api/videos/records/:id", s.videoDetailHandler)
	r.DELETE("/api/videos/records/:id", s.videoDetailHandler)
	r.GET("/api/videos/posters/:id", s.videoPosterHandler)
	r.HEAD("/api/videos/posters/:id", s.videoPosterHandler)
	jobs.POST("", s.videoStartHandler)
	jobs.POST("/:id/cancel", s.videoCancelHandler)
	jobs.POST("/:id/pause", s.videoPauseHandler)
	jobs.POST("/:id/resume", s.videoResumeHandler)
	r.POST("/api/videos/prepare-shutdown", s.videoShutdownHandler)
	r.POST("/api/videos/abort-shutdown", s.videoShutdownHandler)
	jobs.DELETE("/:id/history", s.videoClearHandler)
	r.GET("/api/videos/files/:id", s.videoFileHandler)
	r.HEAD("/api/videos/files/:id", s.videoFileHandler)
}

// Seconds and an explicit window count can describe the same H3 latent
// grid. Keep the decode, overlap, reference and recovery settings identical.
func comparableVideoLayout(a, b *imagegen.VideoOptions) bool {
	if a.LongEnabled() != b.LongEnabled() {
		return false
	}
	if !a.LongEnabled() {
		return true
	}
	x, y := *a.Long, *b.Long
	x.Seconds, x.WindowCount, y.Seconds, y.WindowCount = 0, 0, 0, 0
	return x == y && a.NativeFrames() == b.NativeFrames()
}

// Inspect the unsaved profile without reading model weights or acquiring the generation gate.
func (s *Server) videoMemoryHandler(c *gin.Context) {
	mode, recipe, ok := videoSelection(c)
	if !ok {
		return
	}
	var p videoProfile
	if !imageBind(c, &p) {
		return
	}
	if p.Story != "" || p.WindowPrompts != nil {
		c.JSON(400, gin.H{"error": "envie o roteiro com o pedido de vídeo"})
		return
	}
	if p.Recipe != recipe {
		c.JSON(400, gin.H{"error": "video profile selection mismatch"})
		return
	}
	if h := p.History; h != nil {
		if err := s.imageService().applyVideoSource(&p, mode, h.ID, h.Include); err != nil {
			c.JSON(400, gin.H{"error": err.Error()})
			return
		}
	}
	mode = p.resolveInput(mode, false)
	if err := p.validate(mode); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	v := s.imageService()
	profile := p.runtimeProfile(mode)
	miniMax := profile.IsMiniMaxVideo()
	var layout imagegen.RunnerStatus
	if p.History != nil {
		v.mu.Lock()
		cfg := v.config.Config
		v.mu.Unlock()
		layout = cfg.VideoMemoryCapabilities(&p.VideoOptions)
	}
	result := gin.H{"rgb_float_bytes": p.RGBFloatBytes(p.Width, p.Height), "frame_buffer_bytes": layout.FrameBufferBytes(p.VideoOptions, profile.Profile)}
	if miniMax {
		result["latent_frames"] = 2 + 5*((p.NativeFrames()-5)/17)
		if p.LongEnabled() {
			result["window_count"] = p.Windows()
			result["window_latent_bytes"] = p.LongLatentBytes(p.Width, p.Height)
			result["recovery_bytes"] = p.RecoveryBytes(p.Width, p.Height)
		}
	} else {
		// Wan Rapid 14B has width 5120 and three F32 Q/K/V projections. Its
		// spatial VAE stride is 8 and its transformer uses 2x2 latent patches.
		latentFrames := 1 + (p.Frames-1)/4
		tokens := int64(p.Width/16) * int64(p.Height/16) * int64(latentFrames)
		result["latent_frames"] = latentFrames
		result["wan14b_qkv_bytes"] = tokens * 5120 * 3 * 4
	}
	var totalPhysical uint64
	if mem, err := discover.GetCPUMem(); err == nil {
		totalPhysical = mem.TotalMemory
		result["free_ram_bytes"] = mem.FreeMemory
		if mem.CommitLimit > 0 {
			result["available_commit_bytes"] = mem.CommitAvailable
		}
	}
	if err := layout.CheckFrameMemory(p.VideoOptions, profile.Profile, totalPhysical); err != nil {
		result["frame_memory_error"] = err.Error()
	}
	frames := p.OutputFrames()
	attention := p.AttentionPreferenceFor(profile.Profile)
	allowCPU := p.AllowCPUFallback && p.CPUFallbackError() == nil
	var previousFrames int
	var peakRSS uint64
	var previousBackend string
	nearest := math.MaxInt
	v.mu.Lock()
	for i := len(v.jobs) - 1; i >= 0; i-- {
		job := v.jobs[i]
		if job.Status != "completed" || job.Video == nil || job.Generation == nil || job.Memory == nil || job.Memory.PeakRSSBytes == 0 {
			continue
		}
		previous := &job.Generation.Profile
		if previous.ModelID != profile.ModelID || previous.Width != p.Width || previous.Height != p.Height ||
			!comparableVideoLayout(job.Video, &p.VideoOptions) {
			continue
		}
		// Imported history allocates a separate RGB prefix and changes
		// decode work. An unrelated source of the same shape can still match.
		if a, b := job.Video.History, p.History; (a == nil) != (b == nil) ||
			a != nil && (a.Prefix != b.Prefix || a.Include != b.Include) {
			continue
		}
		backend := job.ComputeBackend
		if miniMax && job.VideoFile != nil {
			// A fallback to a different attention implementation must not
			// become the memory measurement of the requested GPU kernel.
			switch used := job.VideoFile.AttentionUsed; used {
			case "cpu":
				backend = "cpu"
			case "", attention:
			default:
				continue
			}
		}
		if backend == "cpu" && !allowCPU {
			continue
		}
		if previous.DiffusionModel != p.Diffusion || previous.TextEncoder != p.Encoder || previous.VAE != p.VAE ||
			previous.AudioVAE != p.AudioVAE || previous.VisionEncoder != profile.VisionEncoder || previous.Tokenizer != profile.Tokenizer || previous.MaxRAMMiB != p.RAM ||
			previous.VRAMReserveMiB != p.Reserve || previous.CFGScale != p.CFG || job.Video.AttentionPreferenceFor(profile.Profile) != attention {
			continue
		}
		n := job.Video.OutputFrames()
		distance := max(n-frames, frames-n)
		if distance < nearest {
			nearest = distance
			previousFrames, peakRSS, previousBackend = n, job.Memory.PeakRSSBytes, backend
			if distance == 0 {
				break
			}
		}
	}
	v.mu.Unlock()
	if peakRSS != 0 {
		result["previous_run"] = gin.H{"frames": previousFrames, "peak_rss_bytes": peakRSS, "backend": previousBackend}
	}
	ctx, cancel := context.WithTimeout(c.Request.Context(), 2*time.Second)
	defer cancel()
	if free, err := v.text.FreeVRAM(ctx); err == nil {
		result["free_vram_bytes"] = free
		result["usable_vram_bytes"] = free - min(free, uint64(p.Reserve)<<20)
	}
	c.JSON(http.StatusOK, result)
}

const videoRevisionHeader = "X-Wildgoose-Video-Revision"

var errVideoProfileChanged = errors.New("O perfil de vídeo mudou no Wildllama. Recarregue e confira as configurações antes de continuar.")

// Serialize the comparison and optional write with applyVideoPackage. Start
// takes the same checked snapshot by value, never reloading after admission.
// Don't hold videoProfileMu during request parsing, network I/O or queue work.
func (v *imageService) videoProfileSnapshot(mode, recipe string, expected []string, update *videoProfile) (videoProfile, error) {
	v.videoProfileMu.Lock()
	defer v.videoProfileMu.Unlock()
	// Legacy clients can omit the revision, but must not overwrite a profile
	// whose saved component references could not be read.
	current, err := v.loadVideoRecipe(mode, recipe)
	if err != nil {
		return videoProfile{}, err
	}
	if len(expected) != 0 && (len(expected) != 1 || expected[0] != imageFingerprint(current)) {
		return videoProfile{}, errVideoProfileChanged
	}
	if update == nil {
		return current, nil
	}
	if err := writeImageJSON(v.videoProfilePath(mode, recipe), *update); err != nil {
		return videoProfile{}, err
	}
	// PUT already normalized the attention preference. The committed profile
	// is complete, including Tiny's initial settings inherited from H3.
	return *update, nil
}

func videoProfileError(err error) (int, gin.H) {
	if errors.Is(err, errVideoProfileChanged) {
		return http.StatusConflict, gin.H{"code": "video_profile_changed", "error": err.Error()}
	}
	return http.StatusInternalServerError, gin.H{"error": err.Error()}
}

func (s *Server) videoConfigHandler(c *gin.Context) {
	mode, recipe, ok := videoSelection(c)
	if !ok {
		return
	}
	v := s.imageService()
	var update *videoProfile
	var expected []string
	status := sync.OnceValue(func() imagegen.RunnerStatus { return v.runtime(c.Request.Context()) })
	if c.Request.Method == http.MethodPut {
		var p videoProfile
		if !imageBind(c, &p) {
			return
		}
		if p.History != nil {
			c.JSON(400, gin.H{"error": "envie o vídeo com o pedido de geração"})
			return
		}
		if p.Story != "" || p.WindowPrompts != nil {
			c.JSON(400, gin.H{"error": "envie o roteiro com o pedido de vídeo"})
			return
		}
		if p.Recipe != recipe {
			c.JSON(400, gin.H{"error": "video profile selection mismatch"})
			return
		}
		if err := p.validate(mode); err != nil {
			c.JSON(400, gin.H{"error": err.Error()})
			return
		}
		if recipe == "" {
			p.AttentionBackend = p.AttentionPreference()
		} else {
			if err := p.ValidateMiniMaxAttention(status()); err != nil {
				c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
				return
			}
			p.AttentionBackend = p.MiniMaxAttentionPreference()
		}
		update = &p
		expected = c.Request.Header.Values(videoRevisionHeader)
	}
	profile, err := v.videoProfileSnapshot(mode, recipe, expected, update)
	if err != nil {
		code, response := videoProfileError(err)
		c.JSON(code, response)
		return
	}
	v.mu.Lock()
	out, modelsDir := v.config.OutputDir, v.config.ModelsDir
	v.mu.Unlock()
	response := gin.H{"profile": profile, "profile_revision": imageFingerprint(profile), "output_dir": filepath.Join(out, "videos"), "limits": profile.runtimeProfile(mode).VideoLimits()}
	if imagegen.IsMiniMaxVideoRecipe(recipe) {
		files := imagegen.MiniMaxVideoComponentsFor(recipe)
		response["voice_reference_supported"] = true
		runtime := status()
		response["video_history_supported"] = runtime.MiniMaxVideoHistory && runtime.MiniMaxVideoWindows
		response["long_video_supported"] = runtime.MiniMaxVideoWindows
		response["window_count_supported"] = runtime.MiniMaxVideoWindows
		response["long_video_autosave"] = runtime.MiniMaxVideoWindows
		response["window_prompts_supported"] = runtime.MiniMaxVideoWindows && runtime.MiniMaxWindowPrompts
		response["attention_backends"] = runtime.MiniMaxAttentionBackends()
		response["components"] = files
		configured := map[string]string{"diffusion": profile.Diffusion, "text_encoder": profile.Encoder, "vae": profile.VAE, "audio_vae": profile.AudioVAE}
		var remaining int64
		for _, file := range files {
			needed, local := imagegen.VideoComponentRemaining(modelsDir, recipe, file, configured[file.Role])
			remaining += needed
			if file.Role == "text_encoder" {
				response["local_encoder"] = local
			}
		}
		response["estimated_download_bytes"] = remaining
	} else {
		backend := status()
		// The legacy "cute" preference uses GGML when CUTLASS is unavailable.
		response["ggml_attention_only"] = backend.WanGGMLOnly
		choices := []string{imagegen.WanAttentionCuTe}
		if backend.WanSageFP8Supported {
			choices = append(choices, imagegen.WanAttentionSageFP8)
		}
		response["attention_backends"] = choices
	}
	c.JSON(200, response)
}

// Encode straight to the hash or HTTP writer without Marshal's second copy
// of a voice sample, preview or full script history. Compact JSON escapes all
// embedded newlines. Drop only the encoder's delimiter so the bytes still
// match existing request fingerprints and responses.
type videoJSONWriter struct{ io.Writer }

func (w videoJSONWriter) Write(p []byte) (int, error) {
	data := bytes.TrimSuffix(p, []byte{'\n'})
	n, err := w.Writer.Write(data)
	if err != nil {
		return n, err
	}
	if n != len(data) {
		return n, io.ErrShortWrite
	}
	return len(p), nil
}

type videoJobsResponse struct {
	GalleryRevision uint64      `json:"gallery_revision"`
	Jobs            []*imageJob `json:"jobs"`
}

type videoQueueResponse struct {
	videoJobsResponse
	MediaBusy     bool                      `json:"media_busy"`
	Projection    *imagegen.ProjectionStrip `json:"projection,omitempty"`
	ProjectionID  string                    `json:"projection_id,omitempty"`
	QueueComplete bool                      `json:"queue_complete"`
}

// An Encoder buffers its entire argument. Paused H3 jobs can each retain a
// 256 KiB storyboard, so encode the history one detached job at a time.
func (r videoJobsResponse) writeHistory(ctx context.Context, w io.Writer) error {
	if len(r.Jobs) < 2 {
		return json.NewEncoder(videoJSONWriter{w}).Encode(r)
	}
	out := bufio.NewWriter(w)
	if _, err := fmt.Fprintf(out, `{"gallery_revision":%d,"jobs":[`, r.GalleryRevision); err != nil {
		return err
	}
	enc := json.NewEncoder(videoJSONWriter{out})
	for i, job := range r.Jobs {
		if err := ctx.Err(); err != nil {
			return err
		}
		if i > 0 {
			if err := out.WriteByte(','); err != nil {
				return err
			}
		}
		if err := enc.Encode(job); err != nil {
			return err
		}
	}
	if _, err := out.WriteString("]}"); err != nil {
		return err
	}
	return out.Flush()
}

func (s *Server) videoJobsHandler(c *gin.Context) {
	v := s.imageService()
	ctx := c.Request.Context()
	jobs := make([]*imageJob, 0)
	queueOnly := c.Query("queue") == "true"
	requestID := c.Query("request_id")
	requested := c.Query("projection")
	var preview *imagegen.VideoProjection
	view := videoHistoryView
	if queueOnly {
		view = videoQueueView
	} else if requestID != "" {
		view = jobDetail
	}
	v.mu.Lock()
	if ctx.Err() != nil {
		v.mu.Unlock()
		return
	}
	for i := len(v.jobs) - 1; i >= 0; i-- {
		if job := v.jobs[i]; isVideoJob(job) && (!job.HistoryCleared || job.VideoFile != nil) {
			if requestID != "" && job.RequestID != requestID {
				continue
			}
			if queueOnly && job.VideoFile != nil && !job.VideoRecordPending && (job.Status == "completed" || job.HistoryCleared) {
				continue
			}
			snapshot := cloneImageJobViewLocked(job, view)
			if queueOnly && snapshot.CanProject && job.ID == requested {
				preview = job.projection
			}
			jobs = append(jobs, snapshot)
		}
	}
	revision := v.videoRevision
	busy := queueOnly && v.mediaBusyLocked()
	v.mu.Unlock()
	// A disconnected viewer must not consume the latest projection.
	if ctx.Err() != nil {
		return
	}
	c.Header("Content-Type", "application/json; charset=utf-8")
	response := videoJobsResponse{GalleryRevision: revision, Jobs: jobs}
	var err error
	if queueOnly {
		queue := videoQueueResponse{videoJobsResponse: response, QueueComplete: requestID == "", MediaBusy: busy}
		if preview != nil {
			c.Header("Cache-Control", "no-store")
			if strip := preview.Next(c.Query("projection_start") == "1"); strip != nil {
				queue.Projection, queue.ProjectionID = strip, requested
			}
		}
		err = json.NewEncoder(videoJSONWriter{c.Writer}).Encode(queue)
	} else {
		err = response.writeHistory(ctx, c.Writer)
	}
	if err != nil {
		_ = c.Error(err)
		c.Abort()
	}
}

// Retain the request identity for retries and any already published video.
func (s *Server) videoClearHandler(c *gin.Context) {
	status, result := s.imageService().clearVideoHistory(c.Param("id"))
	c.JSON(status, result)
}

func (v *imageService) clearVideoHistory(id string) (int, gin.H) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.jobHistoryError != nil {
		return 500, gin.H{"error": v.jobHistoryError.Error()}
	}
	for i, job := range v.jobs {
		if !isVideoJob(job) || job.ID != id {
			continue
		}
		if job.recoveryReadError != nil {
			return 409, gin.H{"error": job.recoveryReadError.Error()}
		}
		if job.VideoRecordPending {
			return 409, gin.H{"error": "Aguarde a recuperação do registro do vídeo antes de limpar esta tentativa."}
		}
		if job.executing || !imageTerminal(job.Status) || job.Status == "completed" {
			return 409, gin.H{"error": "Somente tentativas encerradas com erro ou canceladas podem ser limpas."}
		}
		if !job.HistoryCleared {
			previous := v.jobs
			jobs := append([]*imageJob(nil), previous...)
			copy := *job
			copy.HistoryCleared = true
			copy.Error, copy.PersistenceError, copy.RestoreErrors = "", "", nil
			jobs[i] = &copy
			v.jobs = jobs
			if err := v.persistJobsLocked(); err != nil {
				v.jobs = previous
				return 500, gin.H{"error": err.Error()}
			}
			job = &copy
		}
		// The durable clear must succeed before discarding the only live step.
		if err := job.dropVideoCheckpoint(); err != nil {
			return 500, gin.H{"error": err.Error()}
		}
		if job.pendingVideoCleanup() {
			if err := removeVideoState(v.root, job.ID); err != nil {
				return 500, gin.H{"error": err.Error()}
			}
			// A history write may prune older terminal jobs, shifting the index.
			for k, candidate := range v.jobs {
				if candidate == job {
					v.jobs[k] = videoTombstone(job)
					if err := v.persistJobsLocked(); err != nil {
						v.jobs[k] = job
						return 500, gin.H{"error": err.Error()}
					}
					break
				}
			}
		}
		if job.Kind == "video" && job.VideoFile == nil {
			if job.Video != nil && job.Video.History != nil {
				v.releaseVideoSourceLocked(job.Video.History.ID)
			}
			v.releaseVideoFramesLocked(job.ParentAssetID)
		}
		return 200, gin.H{"cleared": true}
	}
	return 404, gin.H{"error": "Tentativa de vídeo não encontrada."}
}

type videoJobRequest struct {
	RequestID      string                     `json:"request_id"`
	Prompt         string                     `json:"prompt"`
	Negative       string                     `json:"negative_prompt"`
	Asset          string                     `json:"input_asset_id"`
	Story          string                     `json:"story,omitempty"`
	WindowPrompts  []string                   `json:"window_prompts,omitempty"`
	SourceID       string                     `json:"source_id,omitempty"`
	IncludeSource  bool                       `json:"include_source,omitempty"`
	Extension      *imagegen.LongVideoOptions `json:"extension,omitempty"`
	PreparedFrame  bool                       `json:"prepared_frame,omitempty"`
	VoiceReference []byte                     `json:"voice_reference_wav,omitempty"`
	RestoreText    *bool                      `json:"restore_text_models,omitempty"`
	Seed           *int64                     `json:"seed"`
}

func (s *Server) videoStartHandler(c *gin.Context) {
	mode, recipe, ok := videoSelection(c)
	if !ok {
		return
	}
	var req videoJobRequest
	// A 10s voice sample plus a 256 KiB window script exceeds 1 MiB in JSON.
	if !imageBindLimit(c, &req, 2<<20) {
		return
	}
	if !imageSafeID(req.RequestID) {
		c.JSON(400, gin.H{"error": "missing or invalid request_id"})
		return
	}
	status, response := s.imageService().submitVideoJob(mode, recipe, c.Request.Header.Values(videoRevisionHeader), req)
	c.JSON(status, response)
}

// Preserve both request formats. A full voice sample and storyboard can
// exceed 1 MiB, so serialize only the format we need.
func (req videoJobRequest) fingerprint(mode, recipe string) string {
	h := sha256.New()
	enc := json.NewEncoder(videoJSONWriter{h})
	if recipe == "" {
		_ = enc.Encode([]any{"video", mode, req})
	} else {
		_ = enc.Encode([]any{"video", mode, recipe, req})
	}
	return hex.EncodeToString(h.Sum(nil))
}

// The video profile is captured separately. Keep the runner settings,
// revision and budgets by value without cloning or retaining image LoRAs.
func videoJobConfig(config imageConfig) imageConfig {
	config.Profiles = nil
	return config
}

// Keep a prepared source attached through enqueue. A slow client reading the
// acknowledgement must not block detaching or submitting other videos.
func (v *imageService) submitVideoJob(mode, recipe string, revision []string, req videoJobRequest) (int, gin.H) {
	// omitempty fingerprints an explicit empty sample exactly like a request
	// without a voice. Reject impossible sizes before replay lookup or another
	// base64 encoding. ValidateRequest still checks the complete WAV header.
	if req.VoiceReference != nil {
		if err := imagegen.CheckVideoVoiceSize(len(req.VoiceReference)); err != nil {
			return http.StatusBadRequest, gin.H{"error": err.Error()}
		}
	}
	fingerprint := req.fingerprint(mode, recipe)
	v.mu.Lock()
	for _, job := range v.jobs {
		if job.RequestID == req.RequestID {
			if job.Fingerprint != fingerprint {
				v.mu.Unlock()
				return 409, gin.H{"error": "request_id already used"}
			}
			snapshot := cloneImageJobLocked(job)
			v.mu.Unlock()
			return 202, gin.H{"job": snapshot}
		}
	}
	config := videoJobConfig(v.config)
	asset, exists := v.liveImageAssetLocked(req.Asset)
	v.mu.Unlock()
	// Replaying an accepted request above is independent of subsequent profile edits.
	if req.PreparedFrame && req.Asset != "" && !exists {
		return http.StatusGone, gin.H{"error": "video_frame_missing", "message": "Envie novamente o primeiro quadro."}
	}
	p, err := v.videoProfileSnapshot(mode, recipe, revision, nil)
	if err != nil {
		return videoProfileError(err)
	}
	if req.SourceID != "" {
		if req.Asset != "" || req.PreparedFrame || req.Extension == nil {
			return 400, gin.H{"error": "use apenas uma referência de imagem ou vídeo"}
		}
		v.videoSourceMu.Lock()
		defer v.videoSourceMu.Unlock()
		p.Long = req.Extension
		if err = v.applyVideoSource(&p, mode, req.SourceID, req.IncludeSource); err != nil {
			return 400, gin.H{"error": err.Error()}
		}
	} else if req.Extension != nil || req.IncludeSource {
		return 400, gin.H{"error": "faltou o vídeo de referência"}
	}
	mode = p.resolveInput(mode, req.VoiceReference != nil)
	if err = p.validate(mode); err != nil {
		return 400, gin.H{"error": err.Error()}
	}
	profile := p.runtimeProfile(mode)
	layout := config.VideoMemoryCapabilities(&p.VideoOptions)
	mem, _ := discover.GetCPUMem()
	if err := layout.CheckFrameMemory(p.VideoOptions, profile.Profile, mem.TotalMemory); err != nil {
		return http.StatusBadRequest, gin.H{"error": err.Error()}
	}
	if req.PreparedFrame && (mode != "i2v" || !exists || asset.Width != p.Width || asset.Height != p.Height) {
		return 409, gin.H{"error": "O primeiro quadro diverge da resolução do perfil atual. Recarregue o perfil e confira o recorte."}
	}
	request := imageJobRequest{RequestID: req.RequestID, Prompt: req.Prompt, NegativePrompt: req.Negative, Seed: req.Seed, InputAssetID: req.Asset}
	p.Story = req.Story
	p.WindowPrompts = req.WindowPrompts
	probe := imagegen.Request{Video: &p.VideoOptions, Prompt: req.Prompt, NegativePrompt: req.Negative, VoiceReference: req.VoiceReference}
	if req.Asset != "" {
		if !exists {
			return 400, gin.H{"error": "reference image not found"}
		}
		handle, err := openImageAsset(asset)
		if err != nil {
			return 400, gin.H{"error": err.Error()}
		}
		handle.Close()
		probe.ReferenceImages = []string{filepath.Join(asset.OutputRoot, asset.relativePath())}
	}
	if err = layout.ValidateRequest(profile.Profile, probe); err != nil {
		return 400, gin.H{"error": err.Error()}
	}
	generation, err := imageGenerationFor(request, profile)
	if err != nil {
		return 400, gin.H{"error": err.Error()}
	}
	var digest string
	if profile.ModelID == imagegen.WanRapidI2V || p.LongResume() {
		seed, seedErr := imageBatchSeed(request, profile, 1)
		if seedErr != nil {
			return 400, gin.H{"error": seedErr.Error()}
		}
		seed = imagegen.ResolveSeed(seed)
		request.Seed, profile.Seed, generation.Profile.Seed = &seed, &seed, &seed
		if req.VoiceReference != nil {
			digest = videoVoiceDigest(req.VoiceReference)
		}
	}
	config.OutputDir = filepath.Join(config.OutputDir, "videos")
	job, err := v.enqueue(&imageJob{Kind: "video", VideoWorkDir: config.WorkDir, VideoRestoreText: req.RestoreText, RequestID: req.RequestID, ProfileID: profile.ID, ModelID: profile.ModelID,
		Request: request, Config: config, Profile: profile, Fingerprint: fingerprint, Generation: generation, Video: &p.VideoOptions, ParentAssetID: req.Asset, VoiceDigest: digest, voiceReference: req.VoiceReference})
	if err != nil {
		return 409, gin.H{"error": err.Error()}
	}
	v.mu.Lock()
	snapshot := cloneImageJobLocked(job)
	v.mu.Unlock()
	return 202, gin.H{"job": snapshot}
}

func (s *Server) videoCancelHandler(c *gin.Context) {
	s.cancelMediaJob(c, true)
}

func (s *Server) videoFileHandler(c *gin.Context) {
	record, file, info := s.openVideoPlayback(c)
	if file == nil {
		return
	}
	defer file.Close()
	c.Header("Content-Type", "video/webm")
	c.Header("X-Content-Type-Options", "nosniff")
	http.ServeContent(c.Writer, c.Request, fmt.Sprintf("%s_%d.webm", record.ID, record.Seed), info.ModTime(), file)
}
