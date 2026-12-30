package server

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/imagegen"
	"github.com/ollama/ollama/middleware"
	"github.com/ollama/ollama/ml"
)

type imageProfile struct {
	imagegen.Profile
	Name           string `json:"name"`
	NegativePrompt string `json:"negative_prompt,omitempty"`
	ExecutionMode  string `json:"execution_mode,omitempty"`
	Seed           *int64 `json:"seed,omitempty"`
}

// Profile has its own missing-field defaults. Decode the outer fields
// explicitly so the embedded decoder cannot swallow names, prompts or seeds.
func (p *imageProfile) UnmarshalJSON(data []byte) error {
	var base imagegen.Profile
	if err := json.Unmarshal(data, &base); err != nil {
		return err
	}
	var extra struct {
		Name           string `json:"name"`
		NegativePrompt string `json:"negative_prompt"`
		ExecutionMode  string `json:"execution_mode"`
		Seed           *int64 `json:"seed"`
	}
	if err := json.Unmarshal(data, &extra); err != nil {
		return err
	}
	*p = imageProfile{Profile: base, Name: extra.Name,
		NegativePrompt: extra.NegativePrompt, ExecutionMode: extra.ExecutionMode, Seed: extra.Seed}
	return nil
}

type imageConfig struct {
	Version           int    `json:"version"`
	Revision          uint64 `json:"revision"`
	DefaultProfileID  string `json:"default_profile_id"`
	ExecutionMode     string `json:"execution_mode"`
	RestoreTextModels bool   `json:"restore_text_models"`
	ReserveVRAMMiB    int    `json:"reserve_vram_mib"`
	imagegen.Config
	Profiles []imageProfile `json:"profiles"`
}

type imagePromptItem struct {
	Prompt         string   `json:"prompt"`
	NegativePrompt string   `json:"negative_prompt,omitempty"`
	Seed           *int64   `json:"seed,omitempty"`
	Steps          *int     `json:"steps,omitempty"`
	CFGScale       *float64 `json:"cfg_scale,omitempty"`
}

type imageJobRequest struct {
	DesktopLaunchMS  int64                     `json:"wildgoose_launch_ms,omitempty"`
	Items            []imagePromptItem         `json:"items,omitempty"`
	RequestID        string                    `json:"request_id,omitempty"`
	SessionID        string                    `json:"session_id,omitempty"`
	ProfileID        string                    `json:"profile_id,omitempty"`
	Prompt           string                    `json:"prompt"`
	NegativePrompt   string                    `json:"negative_prompt,omitempty"`
	Width            int                       `json:"width,omitempty"`
	Height           int                       `json:"height,omitempty"`
	Seed             *int64                    `json:"seed"`
	Steps            int                       `json:"steps,omitempty"`
	CFGScale         *float64                  `json:"cfg_scale,omitempty"`
	Sampler          string                    `json:"sampler,omitempty"`
	ExecutionMode    string                    `json:"execution_mode,omitempty"`
	Inpaint          *imagegen.InpaintMask     `json:"inpaint,omitempty"`
	ReferenceImages  []string                  `json:"reference_images,omitempty"`
	ReferenceFocus   []imagegen.ReferenceFocus `json:"reference_focus,omitempty"`
	InputAssetID     string                    `json:"input_asset_id,omitempty"`
	Count            int                       `json:"count,omitempty"`
	DeferTextRestore bool                      `json:"defer_text_restore,omitempty"`
	ParentAssetID    string                    `json:"parent_asset_id,omitempty"`
}

type imageProgress struct {
	VideoPercent    int    `json:"video_percent,omitempty"`
	VideoETASeconds int    `json:"video_eta_seconds,omitempty"`
	VideoAttempt    int    `json:"video_attempt,omitempty"`
	Current         int64  `json:"current"`
	Total           int64  `json:"total"`
	Message         string `json:"message"`
	Role            string `json:"role,omitempty"`
	Filename        string `json:"filename,omitempty"`
	FileIndex       int    `json:"file_index,omitempty"`
	FileCount       int    `json:"file_count,omitempty"`
	BatchIndex      int    `json:"batch_index,omitempty"`
	BatchCount      int    `json:"batch_count,omitempty"`
	SamplingCurrent int64  `json:"sampling_current,omitempty"`
	SamplingTotal   int64  `json:"sampling_total,omitempty"`
}

type imageOutputSampling struct {
	Steps    int     `json:"steps"`
	CFGScale float64 `json:"cfg_scale"`
}

type imageAsset struct {
	DesktopLaunchMS int64                `json:"wildgoose_launch_ms,omitempty"`
	Sampling        *imageOutputSampling `json:"sampling,omitempty"`
	AssetID         string               `json:"asset_id"`
	RequestID       string               `json:"request_id,omitempty"`
	SessionID       string               `json:"session_id,omitempty"`
	JobID           string               `json:"job_id"`
	Filename        string               `json:"filename"`
	ReferenceName   string               `json:"reference_name,omitempty"`
	MIMEType        string               `json:"mime_type"`
	Path            string               `json:"path"`
	Width           int                  `json:"width"`
	Height          int                  `json:"height"`
	Seed            int64                `json:"seed"`
	DurationSeconds float64              `json:"duration_seconds"`
	GeneratedAtMS   int64                `json:"generated_at_ms,omitempty"`
	BatchIndex      int                  `json:"batch_index,omitempty"`
	BatchCount      int                  `json:"batch_count,omitempty"`
	ParentAssetID   string               `json:"parent_asset_id,omitempty"`
}

type imageJob struct {
	CanPause            bool   `json:"can_pause,omitempty"`
	VoiceDigest         string `json:"voice_digest,omitempty"`
	projection          *imagegen.VideoProjection
	CanProject          bool `json:"can_project,omitempty"`
	pauseRequested      bool
	ResumeStep          int     `json:"resume_step,omitempty"`
	CheckpointStep      int     `json:"checkpoint_step,omitempty"`
	CheckpointError     string  `json:"checkpoint_error,omitempty"`
	VideoWorkDir        string  `json:"video_work_dir,omitempty"`
	PriorVideoSeconds   float64 `json:"prior_video_seconds,omitempty"`
	checkpoint          *imagegen.VideoCheckpoint
	voiceReference      []byte // Never part of job snapshots or JSON history.
	diskStep            int
	unreadableStep      bool
	isResume            bool
	ResumeFromStart     bool                    `json:"resume_from_start,omitempty"`
	RequeuedAt          *time.Time              `json:"requeued_at,omitempty"`
	Video               *imagegen.VideoOptions  `json:"video,omitempty"`
	VideoFile           *videoRecord            `json:"video_file,omitempty"`
	VideoRecordPending  bool                    `json:"video_record_pending,omitempty"`
	ID                  string                  `json:"id"`
	Kind                string                  `json:"kind"`
	RequestID           string                  `json:"request_id,omitempty"`
	SessionID           string                  `json:"session_id,omitempty"`
	ProfileID           string                  `json:"profile_id,omitempty"`
	ModelID             string                  `json:"model_id,omitempty"`
	Status              string                  `json:"status"`
	Phase               string                  `json:"phase"`
	EffectiveMode       string                  `json:"effective_mode,omitempty"`
	ComputeBackend      string                  `json:"compute_backend,omitempty"`
	RAMOffload          bool                    `json:"ram_offload,omitempty"`
	Timings             *imageJobTimings        `json:"timings,omitempty"`
	Memory              *imageJobMemory         `json:"memory,omitempty"`
	Progress            imageProgress           `json:"progress"`
	CreatedAt           time.Time               `json:"created_at"`
	StartedAt           *time.Time              `json:"started_at,omitempty"`
	FinishedAt          *time.Time              `json:"finished_at,omitempty"`
	Error               string                  `json:"error,omitempty"`
	HistoryCleared      bool                    `json:"history_cleared,omitempty"`
	VideoMemoryIssue    string                  `json:"video_memory_issue,omitempty"`
	PersistenceError    string                  `json:"persistence_error,omitempty"`
	historyPending      bool                    // Neither the main history nor the independent recovery record was saved.
	historyWriteError   string                  // Exact transient error, so another snapshot can repair it without masking other failures.
	recoveryReadError   error                   // An interrupted job's independent record could not be checked at startup.
	Result              *imageAsset             `json:"result,omitempty"`
	Results             []imageAsset            `json:"results,omitempty"`
	ResultCount         int                     `json:"result_count,omitempty"`
	PublishedCount      int                     `json:"published_count,omitempty"`
	BatchCount          int                     `json:"count,omitempty"`
	DeletedAssetIDs     []string                `json:"deleted_asset_ids,omitempty"`
	Generation          *imageGenerationSummary `json:"generation,omitempty"`
	ParentAssetID       string                  `json:"parent_asset_id,omitempty"`
	VideoRestoreText    *bool                   `json:"video_restore_text,omitempty"`
	TextRestoreDeferred bool                    `json:"text_restore_deferred,omitempty"`
	RestoreErrors       []string                `json:"restore_errors,omitempty"`
	Fingerprint         string                  `json:"fingerprint,omitempty"`
	Request             imageJobRequest         `json:"-"`
	Config              imageConfig             `json:"-"`
	Profile             imageProfile            `json:"-"`
	RecipeID            string                  `json:"-"`
	IncludeVision       bool                    `json:"-"`
	Copy                *imageCopyRequest       `json:"-"`
	LoRA                *imagegen.Component     `json:"-"`
	cancel              context.CancelFunc
	ctx                 context.Context
	executing           bool
	timingPhase         string
	timingPhaseStarted  time.Time
}

type imageService struct {
	videoArchive      map[string]videoRecord
	videoPlayback     videoPlaybackCache
	badVideoRecords   bool
	videoRevision     uint64
	videoDeleteOpen   bool
	shutdownMu        sync.Mutex
	shutdownTimer     *time.Timer
	shutdownTicket    string
	videoProfileMu    sync.Mutex
	videoSourceMu     sync.Mutex
	videoPreparing    bool // protected by mu, counted in workers during upload and transcode
	videoHistoryCache imagegen.VideoHistoryCache
	mu                sync.Mutex
	libraryMu         sync.Mutex
	server            *Server
	root              string
	config            imageConfig
	configError       string
	libraryError      error // Cleared once a pending library operation can finish.
	configLoadFailed  bool  // Defaults are not a trustworthy snapshot of saved model references.
	jobHistoryError   error // Set at startup if the shared image/video history could not be loaded.
	recoveringJobs    bool  // Journal writes must not prune jobs before checkpoint discovery and metadata migration.
	jobs              []*imageJob
	assets            map[string]imageAssetRecord
	gate              *imageGPUGate
	meshRunning       bool
	queue             chan *imageJob
	queueChanged      chan struct{}
	transferQueue     chan *imageJob
	transferChanged   chan struct{}
	transferStarted   bool
	workers           sync.WaitGroup
	active            imagegen.Runner
	closed            bool
	workerStarted     bool
	ctx               context.Context
	shutdownCancel    context.CancelFunc
	cancelledRequests map[string]time.Time
	uploadSlot        chan struct{}
	imageUploads      int // admitted uploads, including readers waiting on uploadSlot
	deletedSessions   map[string]bool
	deletedRequests   map[string]bool
	sessionDeleteErr  error
	assetOwnersDirty  bool
	assetCatalogError error
	referencesIndexed bool
	galleryIndexed    bool
	galleryRevision   uint64
	assetDeletions    map[string]imageAssetRecord
	assetDeleteErr    error
	ownedDirectories  map[string]imageOwnedDirectory
	newEngine         func(imagegen.Config) (imagegen.Runner, error)
	gpuInventory      func(context.Context) []ml.DeviceInfo
	text              imageTextBackend
}

func imageRoot() string {
	if path := strings.TrimSpace(os.Getenv("WILDLLAMA_IMAGES_DIR")); path != "" {
		return filepath.Clean(path)
	}
	return filepath.Join(filepath.Dir(envconfig.Models()), "images")
}

func defaultImageConfig(root string) imageConfig {
	executable := "sd-cli"
	if runtime.GOOS == "windows" {
		executable += ".exe"
	}
	profile := imagegen.DefaultProfile(imagegen.DefaultRecipeID)
	return imageConfig{Version: 1, Revision: 1, DefaultProfileID: profile.ID, ExecutionMode: "exclusive", RestoreTextModels: true,
		ReserveVRAMMiB: imagegen.DefaultVRAMReserveMiB, Config: imagegen.Config{ConditioningCacheMiB: 256, MinFreeDiskMiB: 1024, RunnerPath: filepath.Join(filepath.Dir(root), "lib", "wildimage", executable),
			WorkDir: filepath.Join(root, "work"), ModelsDir: filepath.Join(root, "models"), OutputDir: filepath.Join(root, "outputs")},
		Profiles: []imageProfile{{Profile: profile, Name: "Qwen Image 2.1 Turbo"}}}
}

func (s *Server) imageService() *imageService {
	s.imagesOnce.Do(func() {
		service := &imageService{server: s, root: imageRoot(), gate: newImageGPUGate(), queue: make(chan *imageJob, 16), assets: map[string]imageAssetRecord{}, cancelledRequests: map[string]time.Time{}, uploadSlot: make(chan struct{}, 1)}
		service.galleryRevision = uint64(time.Now().UnixMilli())
		service.ctx, service.shutdownCancel = context.WithCancel(context.Background())
		service.config = defaultImageConfig(service.root)
		service.newEngine = func(config imagegen.Config) (imagegen.Runner, error) { return imagegen.NewEngine(config) }
		service.text = &schedulerImageText{server: s}
		service.gpuInventory = discover.GPUInventory
		if s.sched != nil {
			s.sched.imageGate.Store(service.gate)
		}
		if data, err := os.ReadFile(filepath.Join(service.root, "config.json")); err == nil {
			if err = decodeMediaConfig(data, &service.config); err == nil {
				err = validateImageConfig(service.config)
			}
			if err != nil {
				service.configError = "Invalid saved image configuration: " + err.Error()
				service.config = defaultImageConfig(service.root)
			}
		} else if !errors.Is(err, os.ErrNotExist) {
			service.configError = err.Error()
		}
		service.configLoadFailed = service.configError != ""
		if !service.configLoadFailed {
			_ = service.recoverImageLibraryDeletionLocked() // runtime reports a pending error until recovery succeeds
		}
		if history, err := os.Open(filepath.Join(service.root, "jobs.json")); err == nil {
			service.jobs, err = decodeMediaJobs(history)
			_ = history.Close()
			if err != nil {
				service.jobHistoryError = fmt.Errorf("cannot decode image and video job history; restore jobs.json and restart WildLlama: %w", err)
				service.jobs = nil
			}
			valid := service.jobs[:0]
			seen := make(map[string]bool, len(service.jobs))
			for _, job := range service.jobs {
				if job == nil {
					continue
				}
				// Recovery files, checkpoints and source ownership are keyed by
				// job ID. Never replay a receipt into two jobs or drop its owner.
				if !imageSafeID(job.ID) || seen[job.ID] {
					service.jobHistoryError = errors.New("invalid or duplicate ID in image and video job history; restore jobs.json and restart WildLlama")
					valid = nil
					break
				}
				seen[job.ID] = true
				valid = append(valid, job)
				job.repairWanMemoryDiagnostic()
				if len(job.Results) == 0 && job.Result != nil {
					job.Results = []imageAsset{*job.Result}
				}
				if job.Result == nil && len(job.Results) > 0 {
					first := job.Results[0]
					job.Result = &first
				}
				if !imageTerminal(job.Status) {
					now := time.Now().UTC()
					job.Status = "interrupted"
					job.Phase = "interrupted"
					job.Error = "WildLlama restarted before this job completed; it was not restarted automatically."
					job.FinishedAt = &now
				}
			}
			service.jobs = valid
		} else if !errors.Is(err, os.ErrNotExist) {
			service.jobHistoryError = fmt.Errorf("cannot read image and video job history; restore access and restart WildLlama: %w", err)
		}
		if err := service.loadImageCatalog(); err != nil {
			service.assetCatalogError = err
			service.configError = "Cannot load image asset catalog: " + err.Error()
		}
		service.recoverImageJobStates()
		service.recoveringJobs = true
		service.videoDeleteOpen = true
		releasedFrames, err := service.recoverVideoDeletionJournalLocked()
		if err != nil {
			slog.Warn("pending video deletion", "error", err)
		}
		service.preserveVideoDetails()
		for _, job := range service.jobs {
			job.discoverSavedStep()
		}
		service.scrubDeletedVideoHistory()
		service.recoverDetachedVideoSources()
		service.loadDeletedImageSessions()
		service.loadImageAssetDeletions()
		if len(releasedFrames) != 0 {
			service.releaseVideoFramesLocked(releasedFrames...)
		}
		service.releaseVideoFramesLocked()
		if err := service.backfillImageMetadata(); err != nil {
			service.configError = "Cannot preserve image generation metadata: " + err.Error()
		}
		service.recoveringJobs = false
		s.images = service
	})
	return s.images
}

func imageTerminal(status string) bool {
	return status == "completed" || status == "failed" || status == "cancelled" || status == "interrupted" || status == "paused"
}

// Unmarshaling null onto a prefilled struct silently keeps every default. For
// saved profiles that would make the library think no files are referenced.
func decodeMediaConfig(data []byte, target any) error {
	if bytes.Equal(bytes.TrimSpace(data), []byte("null")) {
		return errors.New("expected a saved media configuration object")
	}
	return json.Unmarshal(data, target)
}

func cloneImageConfig(config imageConfig) imageConfig {
	config.Profiles = append([]imageProfile{}, config.Profiles...)
	for i := range config.Profiles {
		config.Profiles[i] = cloneImageProfile(config.Profiles[i])
	}
	return config
}

func cloneImageProfile(profile imageProfile) imageProfile {
	if profile.Seed != nil {
		value := *profile.Seed
		profile.Seed = &value
	}
	if profile.MOSSEditLoRA != nil {
		value := *profile.MOSSEditLoRA
		profile.MOSSEditLoRA = &value
	}
	profile.LoRAs = append([]imagegen.LoRA(nil), profile.LoRAs...)
	return profile
}

func imageSafeID(id string) bool {
	if len(id) == 0 || len(id) > 128 {
		return false
	}
	for _, char := range id {
		if !(char >= 'a' && char <= 'z' || char >= 'A' && char <= 'Z' || char >= '0' && char <= '9' || char == '-' || char == '_') {
			return false
		}
	}
	return true
}

// Profile identifiers are metadata, never filesystem paths. Preserve decimal
// version names such as the engine's qwen-image-2.1-turbo default.
func imageSafeProfileID(id string) bool {
	return id != "." && id != ".." && imageSafeID(strings.ReplaceAll(id, ".", "-"))
}

func newImageID() string {
	var id [16]byte
	if _, err := rand.Read(id[:]); err != nil {
		return fmt.Sprintf("image-%d", time.Now().UnixNano())
	}
	return hex.EncodeToString(id[:])
}

func validateImageConfig(config imageConfig) error {
	if config.Version != 1 || len(config.Profiles) > 128 || config.ReserveVRAMMiB < 0 || config.ReserveVRAMMiB > 1024*1024 || config.ConditioningCacheMiB < 0 || config.ConditioningCacheMiB > 8192 || config.MinFreeDiskMiB < 0 || config.MinFreeDiskMiB > 1024*1024 {
		return errors.New("invalid image configuration bounds")
	}
	if !validImageMode(config.ExecutionMode, false) {
		return errors.New("invalid image execution mode")
	}
	for _, path := range []string{config.RunnerPath, config.WorkDir, config.ModelsDir, config.OutputDir} {
		if !filepath.IsAbs(path) {
			return errors.New("image paths must be absolute")
		}
	}
	seen := map[string]bool{}
	for _, profile := range config.Profiles {
		if !imageSafeProfileID(profile.ID) || seen[profile.ID] || len(profile.Name) > 256 || len(profile.PromptPrefix) > 32768 || len(profile.NegativePrompt) > 32768 || !validImageMode(profile.ExecutionMode, true) {
			return errors.New("invalid or duplicate image profile")
		}
		if profile.Seed != nil && *profile.Seed < -1 {
			return errors.New("image profile seed must be -1, null or nonnegative")
		}
		if err := imagegen.ValidateProfile(profile.Profile); err != nil {
			return fmt.Errorf("profile %s: %w", profile.ID, err)
		}
		seen[profile.ID] = true
	}
	if config.DefaultProfileID != "" && !seen[config.DefaultProfileID] {
		return errors.New("default image profile does not exist")
	}
	return nil
}

func validImageMode(mode string, empty bool) bool {
	return empty && mode == "" || mode == "exclusive" || mode == "simultaneous" || mode == "auto"
}

func imageWriteAllowed(path string) error {
	if runtime.GOOS == "windows" {
		resolved := filepath.Clean(path)
		for ancestor := resolved; ; ancestor = filepath.Dir(ancestor) {
			if target, err := imagegen.ResolveMediaPath(ancestor); err == nil {
				resolved = target
				break
			}
			if filepath.Dir(ancestor) == ancestor {
				break
			}
		}
		if strings.EqualFold(filepath.VolumeName(resolved), "C:") {
			return errors.New("image configuration, assets and caches must be stored outside C:")
		}
	}
	return nil
}

func writeImageJSON(path string, value any) error {
	return writeImageJSONBounded(path, value, 0)
}

func writeImageJSONBounded(path string, value any, maxBytes int) error {
	if err := imageWriteAllowed(path); err != nil {
		return err
	}
	data, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return err
	}
	if maxBytes > 0 && len(data) > maxBytes {
		return errors.New("image metadata exceeds the recovery size limit")
	}
	return writeMediaTemp(path, func(f *os.File) error {
		_, err := f.Write(data)
		return err
	})
}

// Call only after imageWriteAllowed. Keep a previously committed file
// intact on any encoding, flush, sync or close error.
func writeMediaTemp(path string, write func(*os.File) error) error {
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return err
	}
	tmp, err := os.CreateTemp(filepath.Dir(path), ".image-*.tmp")
	if err != nil {
		return err
	}
	name := tmp.Name()
	defer func() {
		if tmp != nil {
			_ = tmp.Close()
		}
		_ = os.Remove(name)
	}()
	if err = tmp.Chmod(0600); err == nil {
		err = write(tmp)
	}
	if err == nil {
		err = tmp.Sync()
	}
	closeErr := tmp.Close()
	tmp = nil
	if err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	return os.Rename(name, path)
}

func imageBind[T any](c *gin.Context, value *T) bool {
	return imageBindLimit(c, value, 1<<20)
}

func imageBindLimit[T any](c *gin.Context, value *T, limit int64) bool {
	defer limitRequestUpload(c, limit)()
	if err := middleware.BindStrictJSONObject(c, value); err != nil {
		status := http.StatusBadRequest
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			status = http.StatusRequestEntityTooLarge
		} else if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			status = 499
		}
		c.AbortWithStatusJSON(status, gin.H{"error": err.Error()})
		return false
	}
	return true
}

// Runtime selection and compatibility must use the same adapter for one
// admission. Always sample free memory separately, after suspending text.
type imageDeviceProbe func() (ml.DeviceInfo, bool)

func (v *imageService) deviceProbe(ctx context.Context) imageDeviceProbe {
	if v.gpuInventory == nil {
		return nil
	}
	return sync.OnceValues(func() (ml.DeviceInfo, bool) {
		if ctx.Err() != nil {
			return ml.DeviceInfo{}, false
		}
		return imageCUDADevice(v.gpuInventory(ctx))
	})
}

func mediaStatus(ctx context.Context, runner imagegen.Runner) imagegen.RunnerStatus {
	if err := ctx.Err(); err != nil {
		return imagegen.RunnerStatus{Error: err.Error()}
	}
	if current, ok := runner.(interface {
		StatusContext(context.Context) imagegen.RunnerStatus
	}); ok {
		return current.StatusContext(ctx)
	}
	return runner.Status()
}

func (v *imageService) openEngine(ctx context.Context, config imagegen.Config, probe imageDeviceProbe) (imagegen.Runner, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Automatic selection is only for the bundled engine. Never replace
	// a user-provided executable or store a device-specific path on disk.
	if probe != nil && runtime.GOOS == "windows" &&
		strings.EqualFold(filepath.Clean(config.RunnerPath), defaultImageConfig(v.root).RunnerPath) {
		if _, err := os.Stat(config.RunnerPath); err == nil {
			gpu, found := probe()
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if found {
				config, err = config.WithCUDADevice(ctx, gpu.ComputeMajor, gpu.ComputeMinor)
				if err != nil {
					return nil, err
				}
			} else {
				config = config.WithoutCUDADevice()
			}
		}
	}
	return v.newEngine(config)
}

func (v *imageService) runtime(ctx context.Context) imagegen.RunnerStatus {
	v.mu.Lock()
	engine := v.active
	config := v.config.Config
	savedError := v.configError
	if savedError == "" && v.libraryError != nil {
		savedError = "Image library cleanup requires attention: " + v.libraryError.Error()
	}
	if v.jobHistoryError != nil {
		savedError = v.jobHistoryError.Error()
	}
	v.mu.Unlock()
	if engine != nil {
		return mediaStatus(ctx, engine)
	}
	if savedError != "" {
		return imagegen.RunnerStatus{RunnerPath: config.RunnerPath, Error: savedError}
	}
	engine, err := v.openEngine(ctx, config, v.deviceProbe(ctx))
	if err != nil {
		return imagegen.RunnerStatus{RunnerPath: config.RunnerPath, Error: err.Error()}
	}
	defer engine.Close()
	return mediaStatus(ctx, engine)
}

func (s *Server) requireMediaJobHistory(c *gin.Context) {
	if err := s.imageService().jobHistoryError; err != nil {
		c.AbortWithStatusJSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
	}
}

func (s *Server) registerImageRoutes(r *gin.Engine) {
	s.registerVideoRoutes(r)
	r.POST("/api/meshes/generate", s.meshGenerateHandler)
	r.GET("/api/images/config", s.imageConfigHandler)
	r.PATCH("/api/images/config", s.imageConfigHandler)
	r.GET("/api/images/models", s.imageModelsHandler)
	r.POST("/api/images/models/import", s.imageImportHandler)
	r.POST("/api/images/models/inventory", s.imageInventoryHandler)
	r.POST("/api/images/models/copy", s.imageCopyHandler)
	r.GET("/api/images/library", s.imageLibraryHandler)
	r.POST("/api/images/library/delete", s.imageLibraryDeleteHandler)
	r.GET("/api/images/loras", s.imageLoRAsHandler)
	r.GET("/api/images/loras/files", s.imageLoRAFilesHandler)
	r.POST("/api/images/loras/install", s.requireMediaJobHistory, s.imageLoRAInstallHandler)
	r.POST("/api/images/models/install", s.requireMediaJobHistory, s.imageInstallHandler)
	jobs := r.Group("/api/images/jobs", s.requireMediaJobHistory)
	jobs.GET("", s.imageJobsHandler)
	jobs.POST("", s.imageJobsHandler)
	jobs.DELETE("/history", s.imageJobHistoryClearHandler)
	jobs.GET("/:id", s.imageJobHandler)
	jobs.GET("/:id/outputs", s.imageBatchOutputsHandler)
	jobs.POST("/:id/cancel", s.imageCancelHandler)
	jobs.POST("/by-request/:request_id/cancel", s.imageCancelHandler)
	r.GET("/api/images/assets/:id/:filename", s.imageAssetHandler)
	r.GET("/api/images/assets/:id/:filename/metadata", s.imageAssetMetadataHandler)
	r.GET("/api/images/references", s.imageReferencesHandler)
	r.POST("/api/images/references", s.imageReferencesHandler)
	r.GET("/api/images/gallery", s.imageGalleryHandler)
	r.DELETE("/api/images/gallery/day", s.imageGalleryDayDeleteHandler)
	r.DELETE("/api/images/assets/:id/:filename", s.imageAssetDeleteHandler)
	r.POST("/api/images/assets", s.imageUploadHandler)
	r.DELETE("/api/images/sessions/:session_id", s.imageSessionDeleteHandler)
	r.GET("/api/images/capabilities", func(c *gin.Context) {
		c.JSON(200, gin.H{"session_deletion": true, "asset_deletion": true, "model_library": true})
	})
}

const imageRevisionHeader = "X-Wildgoose-Image-Revision"

var errImageConfigChanged = errors.New("image configuration changed while preparing the request; refresh and retry")

func imageProfileConflict(c *gin.Context) {
	c.JSON(http.StatusConflict, gin.H{"code": "image_profile_changed", "error": "O perfil de imagem mudou no Wildllama. Recarregue e confira as configurações antes de continuar."})
}

func (s *Server) imageConfigHandler(c *gin.Context) {
	v := s.imageService()
	var config imageConfig
	if c.Request.Method == http.MethodPatch {
		var patch map[string]json.RawMessage
		if !imageBind(c, &patch) {
			return
		}
		next, status, err := v.patchImageConfig(patch)
		if err != nil {
			c.JSON(status, gin.H{"error": err.Error()})
			return
		}
		config = next
	} else {
		v.mu.Lock()
		config = cloneImageConfig(v.config)
		v.mu.Unlock()
	}
	c.JSON(200, gin.H{"config": config, "profile_revision": imageFingerprint(config), "config_path": filepath.Join(v.root, "config.json"), "runtime": v.runtime(c.Request.Context())})
}

// Hold the library and configuration locks only during the read-modify-write.
// Neither reading a slow request body nor writing a response should stall jobs.
func (v *imageService) patchImageConfig(patch map[string]json.RawMessage) (imageConfig, int, error) {
	if patch == nil {
		return imageConfig{}, 400, errors.New("expected an image configuration object")
	}
	v.libraryMu.Lock()
	defer v.libraryMu.Unlock()
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.configLoadFailed {
		return imageConfig{}, 409, fmt.Errorf("restore the saved image configuration and restart before saving: %s", v.configError)
	}
	for _, job := range v.jobs {
		if !imageTerminal(job.Status) {
			return imageConfig{}, 409, errors.New("image jobs must finish or be cancelled before changing configuration")
		}
	}
	if revision, ok := patch["revision"]; ok {
		var expected uint64
		if json.Unmarshal(revision, &expected) != nil || expected != v.config.Revision {
			return imageConfig{}, 409, errors.New("image configuration changed; refresh before saving")
		}
	}
	data, err := json.Marshal(v.config)
	if err != nil {
		return imageConfig{}, 500, err
	}
	var values map[string]json.RawMessage
	if err := json.Unmarshal(data, &values); err != nil {
		return imageConfig{}, 500, err
	}
	for key, value := range patch {
		if _, ok := values[key]; !ok {
			return imageConfig{}, 400, errors.New("unknown image configuration field: " + key)
		}
		if bytes.Equal(bytes.TrimSpace(value), []byte("null")) {
			return imageConfig{}, 400, fmt.Errorf("image configuration field %s cannot be null", key)
		}
		values[key] = value
	}
	data, err = json.Marshal(values)
	if err != nil {
		return imageConfig{}, 400, err
	}
	var next imageConfig
	if err := json.Unmarshal(data, &next); err != nil {
		return imageConfig{}, 400, err
	}
	next.Version = 1
	next.Revision = v.config.Revision + 1
	if err := validateImageConfig(next); err != nil {
		return imageConfig{}, 400, err
	}
	if err := v.recoverImageLibraryDeletionLocked(); err != nil {
		return imageConfig{}, 409, fmt.Errorf("resolve the pending image library change before saving: %w", err)
	}
	if err := writeImageJSON(filepath.Join(v.root, "config.json"), next); err != nil {
		return imageConfig{}, 400, err
	}
	if next.ConditioningCacheMiB != v.config.ConditioningCacheMiB || next.ModelsDir != v.config.ModelsDir || next.RunnerPath != v.config.RunnerPath {
		v.videoHistoryCache.Forget("")
	}
	v.config = next
	return cloneImageConfig(next), 200, nil
}

func (s *Server) imageModelsHandler(c *gin.Context) {
	v := s.imageService()
	v.mu.Lock()
	root := v.config.ModelsDir
	v.mu.Unlock()
	models, recipes, err := imagegen.Catalog(root)
	if err != nil {
		c.JSON(500, gin.H{"error": err.Error()})
		return
	}
	if models == nil {
		models = []imagegen.Bundle{}
	}
	c.JSON(200, gin.H{"models": models, "recipes": recipes, "runtime": v.runtime(c.Request.Context())})
}

func (s *Server) imageImportHandler(c *gin.Context) {
	var request struct {
		ManifestPath string `json:"manifest_path"`
	}
	if !imageBind(c, &request) {
		return
	}
	v := s.imageService()
	v.libraryMu.Lock()
	defer v.libraryMu.Unlock()
	v.mu.Lock()
	config := cloneImageConfig(v.config)
	v.mu.Unlock()
	bundle, err := imagegen.ImportLocal(c.Request.Context(), config.ModelsDir, request.ManifestPath)
	if err == nil {
		err = v.recordBundle(bundle)
	}
	if err != nil {
		c.JSON(400, gin.H{"error": err.Error()})
		return
	}
	c.JSON(200, gin.H{"model": bundle})
}

func imageFingerprint(value any) string {
	data, _ := json.Marshal(value)
	hash := sha256.Sum256(data)
	return hex.EncodeToString(hash[:])
}
