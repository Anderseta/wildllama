package imagegen

import (
	"bufio"
	"bytes"
	"context"
	"crypto/rand"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
	"unicode/utf8"

	"github.com/ollama/ollama/internal/cudaload"
	_ "golang.org/x/image/webp"
)

type Engine struct {
	config Config
	mu     sync.Mutex
	closed bool
	pid    int
	cancel context.CancelFunc
	done   chan struct{}
}

type imageMemoryMode int

const (
	imageGPUResident imageMemoryMode = iota
	imageRAMGPU
	imageRAMCPU
)

// NewEngine is read-only: status/configuration requests never create a cache,
// start a process, or download weights. Write directories are created by Run.
func NewEngine(config Config) (*Engine, error) {
	if config.MinFreeDiskMiB < 0 || config.MinFreeDiskMiB > 1024*1024 {
		return nil, errors.New("invalid minimum free disk space")
	}
	for name, path := range map[string]string{"runner_path": config.RunnerPath, "work_dir": config.WorkDir, "models_dir": config.ModelsDir, "output_dir": config.OutputDir} {
		if path == "" || !filepath.IsAbs(path) {
			return nil, fmt.Errorf("image %s must be an absolute path", name)
		}
		if name != "runner_path" {
			if err := validateWritePath(path); err != nil {
				return nil, err
			}
		}
	}
	return &Engine{config: config}, nil
}

func (e *Engine) Status() RunnerStatus {
	return e.StatusContext(context.Background())
}

// StatusContext stops checking files and hashing the runner when the caller leaves.
func (e *Engine) StatusContext(ctx context.Context) RunnerStatus {
	e.mu.Lock()
	status := RunnerStatus{RunnerPath: e.config.RunnerPath, Revision: "unknown", Running: e.done != nil, PID: e.pid, LoRASamplingPresets: true}
	status.ReferenceFocusSupported = true
	closed := e.closed
	e.mu.Unlock()
	if closed {
		status.Error = "image engine is closed"
		return status
	}
	if err := ctx.Err(); err != nil {
		status.Error = err.Error()
		return status
	}
	info, err := os.Stat(e.config.RunnerPath)
	if err != nil {
		status.Error = "image runner is not installed: " + err.Error()
		return status
	}
	if !info.Mode().IsRegular() {
		status.Error = "image runner must be a regular executable"
		return status
	}
	manifestPath := filepath.Join(filepath.Dir(e.config.RunnerPath), "wildimage-runtime.json")
	manifest, err := readRuntimeManifest(manifestPath)
	if err != nil && !os.IsNotExist(err) {
		status.Error = err.Error()
		return status
	}
	if err == nil {
		var executableHash string
		hasCuDNNGraph, incompleteCuDNN := false, false
		for _, file := range manifest.Files {
			if err := ctx.Err(); err != nil {
				status.Error = err.Error()
				return status
			}
			if filepath.Base(file.Name) != file.Name {
				status.Error = "invalid runtime library path"
				return status
			}
			fileInfo, err := os.Stat(filepath.Join(filepath.Dir(e.config.RunnerPath), file.Name))
			if manifest.Features.MiniMaxVideoCuDNN && strings.HasPrefix(file.Name, "cudnn") && strings.HasSuffix(file.Name, "64_9.dll") {
				// Only the optional SDPA backend loads these libraries. A
				// partial installation must not disable unrelated models.
				if err != nil || !fileInfo.Mode().IsRegular() || fileInfo.Size() != file.Size {
					incompleteCuDNN = true
				} else if file.Name == "cudnn_graph64_9.dll" {
					hasCuDNNGraph = true
				}
				continue
			}
			if err != nil || !fileInfo.Mode().IsRegular() || fileInfo.Size() != file.Size {
				status.Error = "missing or changed isolated runtime file: " + file.Name
				return status
			}
			if strings.EqualFold(file.Name, filepath.Base(e.config.RunnerPath)) {
				executableHash = file.SHA256
			}
		}
		if executableHash == "" {
			status.Error = "runtime manifest does not include this executable"
			return status
		}
		digest, err := conditioningFileIdentity(ctx, e.config.RunnerPath, true)
		if err != nil {
			status.Error = err.Error()
			return status
		}
		if !strings.EqualFold(digest, executableHash) {
			status.Error = "image runner SHA256 differs from its pinned manifest"
			return status
		}
		status.Revision = manifest.Revision
		status.CUDAArchitectures = manifest.Build.CUDAArchitectures
		status.ImageSeriesSupported = manifest.Features.ImageSeries
		status.ImagePromptSeriesSupported = manifest.Features.ImagePromptSeries
		status.QwenStreamSeriesSupported = manifest.Features.QwenStreamSeries
		status.QwenReferenceGroupsSupported = manifest.Features.QwenReferenceGroups && status.QwenStreamSeriesSupported
		status.ConditioningCacheSupported = manifest.Features.ConditioningCache
		status.MiniMaxVideoHistory = manifest.Features.MiniMaxVideoHistory
		status.MiniMaxWindowCache = manifest.Features.MiniMaxWindowCache
		status.MiniMaxHistoryTrim = manifest.Features.MiniMaxHistoryTrim
		status.MiniMaxHistoryCache = manifest.Features.MiniMaxHistoryCache
		status.MiniMaxHistoryResume = manifest.Features.MiniMaxHistoryResume
		status.MiniMaxVideoWindows = manifest.Features.MiniMaxVideoWindows
		status.MiniMaxLiveProjection = manifest.Features.MiniMaxLiveProjection
		status.MiniMaxNormalProjection = manifest.Features.MiniMaxNormalProjection
		status.MiniMaxWindowPrompts = manifest.Features.MiniMaxWindowPrompts
		status.MiniMaxVideoStaging = manifest.Features.MiniMaxVideoStaging
		cc := e.config.cudaCC
		compatible, known := cudaload.ArchitectureCompatible(status.CUDAArchitectures, cc/10, cc%10)
		missingGPU := cc < 0 || (known && !compatible)
		// Both packaged MiniMax SDPA kernels are built for SM 12.0.
		sdpa := !missingGPU && (cc == 0 || cc == 120)
		status.MiniMaxVideoFlash4 = manifest.Features.MiniMaxVideoFlash4 && sdpa
		status.MiniMaxVideoCuDNN = manifest.Features.MiniMaxVideoCuDNN && sdpa && hasCuDNNGraph && !incompleteCuDNN
		status.RAMBudgetSupported = manifest.Features.RAMBudget
		status.MOSSEditSupported = manifest.Features.MOSSEdit
		status.WanExtendedUMT5Supported = manifest.Features.WanExtendedUMT5
		status.WanVideoStagingSupported = manifest.Features.WanVideoStaging
		status.WanGGMLOnly = missingGPU || cc > 0 && cc < 80
		status.SageAttentionUnavailable = manifest.Features.SageUnavailable || status.WanGGMLOnly
		status.WanSageFP8Supported = !status.SageAttentionUnavailable && manifest.Features.WanSageFP8 && (cc == 0 || cc >= 89)
		status.InpaintCropSupported = manifest.Features.InpaintCrop
	}
	if !status.RAMBudgetSupported {
		status.Error = "image runtime does not support bounded RAM offload; update the isolated image runtime"
		return status
	}
	status.Ready = true
	return status
}

func (e *Engine) Close() error {
	e.mu.Lock()
	e.closed = true
	cancel, done := e.cancel, e.done
	e.mu.Unlock()
	if cancel != nil {
		cancel()
	}
	if done != nil {
		<-done
	}
	return nil
}

func validateImageSampling(steps int, cfg float64) error {
	if steps < 1 || steps > 100 {
		return errors.New("image steps must be between 1 and 100")
	}
	if math.IsNaN(cfg) || math.IsInf(cfg, 0) || cfg < 0 || cfg > 30 {
		return errors.New("image CFG must be finite and between 0 and 30")
	}
	return nil
}

func ValidateProfile(p Profile) error {
	alignment := 32
	if p.IsWanRapid() {
		alignment = 16 // Wan 14B uses an 8x spatial VAE and 2x2 diffusion patches.
	}
	if p.Width < 64 || p.Width > 4096 || p.Width%alignment != 0 || p.Height < 64 || p.Height > 4096 || p.Height%alignment != 0 {
		return fmt.Errorf("dimensions must be multiples of %d between 64 and 4096", alignment)
	}
	if err := validateImageSampling(p.Steps, p.CFGScale); err != nil {
		return err
	}
	if p.Sampler != "euler" && !(p.ModelID == OmniFP8RecipeID && p.Sampler == "er_sde") &&
		!(p.IsWanRapid() && p.Sampler == "euler_a") {
		return errors.New("unsupported sampler for this image pipeline")
	}
	if p.Scheduler != "" && p.Scheduler != "simple" && p.Scheduler != "discrete" && p.Scheduler != "karras" && !(p.IsWanRapid() && p.Scheduler == "beta") {
		return errors.New("unsupported image scheduler")
	}
	if p.Tokenizer != "" && !isTokenizerPath(p.Tokenizer) {
		return errors.New("image tokenizer must be an absolute JSON path")
	}
	if len(p.LoRAs) > 8 {
		return errors.New("at most eight image LoRAs are supported")
	}
	if p.MOSSEditLoRA != nil {
		edit := *p.MOSSEditLoRA
		if utf8.RuneCountInString(edit.Description) > 500 {
			return errors.New("LoRA descriptions must be at most 500 characters")
		}
		if p.ModelID != MOSSRecipeID || !filepath.IsAbs(edit.Path) ||
			strings.ContainsAny(edit.Path, "\x00\r\n") || !strings.EqualFold(filepath.Ext(edit.Path), ".safetensors") ||
			math.IsNaN(edit.Scale) || math.IsInf(edit.Scale, 0) || edit.Scale < 0 || edit.Scale > 4 {
			return errors.New("MOSS edit requires an absolute safetensors adapter path and a strength between 0 and 4")
		}
		if len(p.LoRAs) >= 8 && p.UsesMOSSEdit() {
			return errors.New("the MOSS edit adapter uses one of the eight available LoRA slots")
		}
		for _, lora := range p.LoRAs {
			if sameComponentPath(edit.Path, lora.Path) {
				return errors.New("select the MOSS edit adapter only in its dedicated slot")
			}
		}
	}
	samplingPreset := false
	for _, lora := range p.LoRAs {
		if lora.Preset != "" {
			if samplingPreset || lora.Preset != omniTurboPreset || p.ModelID != OmniFP8RecipeID || lora.Scale != 1 {
				return errors.New("the Omni Turbo sampling preset requires one LoRA at strength 1 on the Omni FP8 model")
			}
			samplingPreset = true
		}
		if utf8.RuneCountInString(lora.Description) > 500 {
			return errors.New("LoRA descriptions must be at most 500 characters")
		}
		if math.IsNaN(lora.Scale) || math.IsInf(lora.Scale, 0) || lora.Scale < -4 || lora.Scale > 4 {
			return errors.New("LoRA scale must be finite and between -4 and 4")
		}
		if lora.Scale != 0 && (!filepath.IsAbs(lora.Path) || strings.ContainsAny(lora.Path, "\x00\r\n")) {
			return errors.New("active LoRA paths must be absolute")
		}
	}
	if p.MaxVRAMMiB < 0 || p.MaxVRAMMiB > 1048576 {
		return errors.New("image VRAM fitting target must be between 0 and 1048576 MiB")
	}
	if p.MaxRAMMiB < 0 || p.MaxRAMMiB > 1048576 {
		return errors.New("image RAM budget must be between 0 (bounded Auto) and 1048576 MiB")
	}
	if p.VRAMReserveMiB < 0 || p.VRAMReserveMiB > 1048576 {
		return errors.New("image free VRAM margin must be between 0 and 1048576 MiB")
	}
	if p.CPUThreads < 0 || p.CPUThreads > 1024 {
		return errors.New("image CPU threads must be between 0 and 1024")
	}
	if p.Sigmas != "" {
		values := strings.Split(p.Sigmas, ",")
		if len(values) != p.Steps+1 {
			return errors.New("sigma count must equal steps + 1, including final zero")
		}
		previous := math.Inf(1)
		for i, value := range values {
			n, err := strconv.ParseFloat(strings.TrimSpace(value), 64)
			if err != nil || math.IsNaN(n) || math.IsInf(n, 0) || n < 0 || n > previous {
				return errors.New("sigmas must be finite, nonnegative and descending")
			}
			if i == len(values)-1 && n != 0 {
				return errors.New("the sigma schedule must end in zero")
			}
			previous = n
		}
	}
	return nil
}

// ResolveSeed selects a random nonnegative seed when the request uses a sentinel.
func ResolveSeed(seed int64) int64 {
	if seed >= 0 {
		return seed
	}
	var data [8]byte
	rand.Read(data[:])
	return int64(binary.LittleEndian.Uint64(data[:]) & math.MaxInt64)
}

func ValidateRequest(p Profile, r Request) error {
	return (RunnerStatus{}).ValidateRequest(p, r)
}

func (s RunnerStatus) ValidateRequest(p Profile, r Request) error {
	_, _, err := s.prepareImageRequest(p, r)
	return err
}

// ValidateCapabilities checks the selected runtime without opening inputs or
// allocating a runner. The queue can repeat this check before suspending text
// if the installed runtime changed while the request was waiting.
func (status RunnerStatus) ValidateCapabilities(p Profile, r Request) error {
	if r.Video != nil {
		if p.Tokenizer != "" && !status.WanExtendedUMT5Supported {
			return errors.New("atualize o motor de mídia do Wildllama para usar o vocabulário estendido do UMT5")
		}
		if p.IsMiniMaxVideo() {
			if err := r.Video.ValidateMiniMaxAttention(status); err != nil {
				return err
			}
		} else if err := r.Video.ValidateWanAttention(status); err != nil {
			return err
		}
		if r.Video.History != nil && !status.MiniMaxVideoHistory {
			return errors.New("atualize o motor MiniMax para continuar um vídeo")
		}
		if r.Video.LongEnabled() && r.Video.WindowPrompts != nil && !status.MiniMaxWindowPrompts {
			return errors.New("atualize o motor de mídia para usar o roteiro por janela")
		}
		if r.Video.LongEnabled() && !status.MiniMaxVideoWindows {
			return errors.New("atualize o motor de mídia para habilitar vídeo longo no MiniMax")
		}
	}
	if p.IsWanRapid() && !status.WanVideoStagingSupported {
		return errors.New("atualize o motor de mídia do Wildllama para habilitar a geração Wan por etapas")
	}
	if p.UsesMOSSEdit() && len(r.ReferenceImages) > 0 && !status.MOSSEditSupported {
		return errors.New("the image runner does not support MOSS edits")
	}
	if r.Inpaint != nil && r.Inpaint.Crop && !status.InpaintCropSupported {
		return errors.New("the installed image runner does not support cropped inpainting")
	}
	return nil
}

func (s RunnerStatus) prepareImageRequest(p Profile, r Request) (Profile, *image.Gray, error) {
	if r.Series != nil {
		if err := r.Series.validateCounts(); err != nil {
			return p, nil, err
		}
	}
	// Wan's native noise tensor limit depends on the final canvas, including
	// request overrides and reference-size selection.
	p, err := ResolveProfileDimensions(p, r)
	if err != nil {
		return p, nil, err
	}
	if err := validateVideoMode(p, r); err != nil {
		return p, nil, err
	}
	var mask *image.Gray
	if r.Inpaint != nil {
		if len(r.ReferenceImages) == 0 {
			return p, nil, errors.New("inpaint requires a reference")
		}
		mask, err = r.Inpaint.bitmap()
		if err != nil {
			return p, nil, err
		}
	}
	if r.CPUOnly && !p.OffloadToCPU {
		return p, nil, errors.New("CPU image admission requires enabled RAM offload")
	}
	p = p.WithLoRASampling()
	return p, mask, s.validateImageInputs(p, r)
}

func ValidateImagePrompts(prompt, negative string) error {
	if strings.TrimSpace(prompt) == "" || len(prompt) > 32768 || len(negative) > 32768 {
		return errors.New("image prompt must contain 1–32768 bytes; negative prompt is limited to 32768 bytes")
	}
	if strings.IndexByte(prompt, 0) >= 0 || strings.IndexByte(negative, 0) >= 0 {
		return errors.New("image prompts cannot contain NUL")
	}
	// Most prompts have no markup. Don't lowercase the whole text of
	// every positive and negative prompt in a series just to reject tags.
	hasLoRA := func(s string) bool {
		return strings.IndexByte(s, '<') >= 0 && strings.Contains(strings.ToLower(s), "<lora:")
	}
	if hasLoRA(prompt) || hasLoRA(negative) {
		return errors.New("select LoRAs explicitly in the image profile instead of embedding loader tags in the prompt")
	}
	return nil
}

func (s RunnerStatus) validateImageInputs(p Profile, r Request) error {
	if err := ValidateProfile(p); err != nil {
		return err
	}
	if r.Video != nil {
		if err := s.CheckFrameMemory(*r.Video, p, 0); err != nil {
			return err
		}
	}
	if err := ValidateImagePrompts(r.Prompt, r.NegativePrompt); err != nil {
		return err
	}
	// A varied series replaces both prompt files and the sampling settings
	// in the child. Check the entire plan before publishing its first PNG.
	if r.Series != nil {
		for i, item := range r.Series.Prompts {
			if err := ValidateImagePrompts(item.Prompt, item.NegativePrompt); err != nil {
				return fmt.Errorf("image %d: %w", i+1, err)
			}
			// All items share the already validated adapters and schedule.
			// Only step count and guidance can differ in a SeriesPrompt.
			if err := validateImageSampling(item.Steps, item.CFGScale); err != nil {
				return fmt.Errorf("image %d: %w", i+1, err)
			}
			if p.Sigmas != "" && item.Steps != p.Steps {
				return fmt.Errorf("image %d: sigma count must equal steps + 1, including final zero", i+1)
			}
		}
	}
	for role, path := range map[string]string{"diffusion model": p.DiffusionModel, "text encoder": p.TextEncoder, "VAE": p.VAE} {
		if err := validateModelFile(path); err != nil {
			return fmt.Errorf("%s: %w", role, err)
		}
	}
	if p.IsMiniMaxVideo() {
		if err := validateModelFile(p.AudioVAE); err != nil {
			return fmt.Errorf("audio VAE: %w", err)
		}
	}
	if p.Tokenizer != "" || p.ModelID == MOSSRecipeID {
		validate := validateTokenizerFile
		if p.IsWanRapid() {
			validate = validateWanVocabulary
		}
		if err := validate(p.Tokenizer); err != nil {
			return fmt.Errorf("tokenizer: %w", err)
		}
	}
	if len(r.ReferenceImages) > 4 {
		return errors.New("at most four reference images are supported per job")
	}
	if len(r.ReferenceImages) > 0 && !p.UsesMOSSEdit() {
		if p.ModelID == MOSSRecipeID {
			return errors.New("MOSS reference editing requires an active MOSS edit LoRA")
		}
		if err := validateModelFile(p.VisionEncoder); err != nil {
			return fmt.Errorf("reference edits require a valid vision projector: %w", err)
		}
		if sameComponentPath(p.VisionEncoder, p.TextEncoder) {
			inspection, err := InspectLocalComponent(p.TextEncoder, "text_encoder")
			if err != nil {
				return err
			}
			if inspection.Compatibility != "supported" {
				return errors.New("shared encoder: " + inspection.Hint)
			}
			if !inspection.SupportsEditing {
				return errors.New("the shared encoder file has no recognized embedded vision tower")
			}
		}
	}
	if err := p.validateLoRAs(len(r.ReferenceImages) > 0, nil); err != nil {
		return err
	}
	if err := ValidateReferenceFocus(p.ModelID, len(r.ReferenceImages), r.ReferenceFocus, r.Inpaint != nil); err != nil {
		return err
	}
	for i, path := range r.ReferenceImages {
		cfg, err := referenceImageConfig(path)
		if err != nil {
			return err
		}
		if len(r.ReferenceFocus) > 0 && !r.ReferenceFocus[i].valid(cfg.Width, cfg.Height) {
			return fmt.Errorf("Área de foco fora dos limites da imagem %d.", i+1)
		}
	}
	return nil
}

func (p Profile) validateLoRAs(includeEdit bool, sidecars importSidecars) error {
	check := func(lora LoRA, edit bool) error {
		if lora.Scale == 0 {
			return nil
		}
		if sidecars != nil {
			if err := sidecars.capture("LoRA", lora.Path); err != nil {
				return err
			}
		}
		inspection, err := InspectLocalComponent(lora.Path, "lora")
		if err != nil {
			return fmt.Errorf("LoRA: %w", err)
		}
		if inspection.Compatibility != "supported" {
			return errors.New("LoRA: " + inspection.Hint)
		}
		if edit && !inspection.MOSSEdit {
			return errors.New("the MOSS edit adapter must carry moss-edit-lora metadata")
		}
		if !edit && inspection.MOSSEdit {
			return errors.New("select the MOSS edit adapter only in its dedicated slot")
		}
		return nil
	}
	for _, lora := range p.LoRAs {
		if err := check(lora, false); err != nil {
			return err
		}
	}
	if includeEdit && p.UsesMOSSEdit() {
		return check(*p.MOSSEditLoRA, true)
	}
	return nil
}

func validateModelFile(path string) error {
	return validateModelFileAt(path, path)
}

func validateModelFileAt(path, target string) error {
	f, info, err := openModelFileAt(path, target)
	if err != nil {
		return err
	}
	defer f.Close()
	return validateModelHeaderAs(f, info, target)
}

func openModelFile(path string) (*os.File, os.FileInfo, error) {
	return openModelFileAt(path, path)
}

func openModelFileAt(path, target string) (*os.File, os.FileInfo, error) {
	if !filepath.IsAbs(path) || !filepath.IsAbs(target) {
		return nil, nil, errors.New("model component path must be absolute")
	}
	ext := strings.ToLower(filepath.Ext(target))
	if ext != ".gguf" && ext != ".safetensors" {
		return nil, nil, errors.New("expected a GGUF or safetensors component")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Size() < 16 {
		f.Close()
		return nil, nil, errors.New("model component is missing or truncated")
	}
	return f, info, nil
}

func validateModelHeader(f *os.File, info os.FileInfo) error {
	return validateModelHeaderAs(f, info, f.Name())
}

func validateModelHeaderAs(f *os.File, info os.FileInfo, target string) error {
	var header [8]byte
	if _, err := f.ReadAt(header[:], 0); err != nil {
		return err
	}
	ext := strings.ToLower(filepath.Ext(target))
	if ext == ".gguf" && string(header[:4]) != "GGUF" {
		return errors.New("invalid GGUF header")
	}
	if ext == ".safetensors" {
		n := binary.LittleEndian.Uint64(header[:])
		if n < 2 || n > 256<<20 || n > uint64(info.Size()-8) {
			return errors.New("invalid safetensors header length")
		}
	}
	return nil
}

func isTokenizerPath(path string) bool {
	return filepath.IsAbs(path) && strings.EqualFold(filepath.Ext(path), ".json") &&
		!strings.ContainsAny(path, "\x00\r\n,=")
}

func validateTokenizerFile(path string) error {
	return validateTokenizerFileAt(path, path)
}

func validateTokenizerFileAt(path, target string) error {
	if !isTokenizerPath(target) || !filepath.IsAbs(path) {
		return errors.New("expected an absolute tokenizer JSON path without comma or equals sign")
	}
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || info.Size() < 2 || info.Size() > 64<<20 {
		return errors.New("tokenizer JSON is missing or outside the 64 MiB limit")
	}
	// The runner parses and checks the full vocabulary when loading it.
	for reader := bufio.NewReader(file); ; {
		value, err := reader.ReadByte()
		if err != nil {
			return errors.New("tokenizer JSON is empty")
		}
		switch value {
		case ' ', '\r', '\n', '\t':
			continue
		case '{':
			return nil
		default:
			return errors.New("tokenizer JSON must contain an object")
		}
	}
}

func validateWritePath(path string) error {
	if !filepath.IsAbs(path) {
		return errors.New("image write paths must be absolute")
	}
	resolved, err := resolvedWritePath(path)
	if err != nil {
		return err
	}
	// Resolve the nearest existing ancestor before creating anything. This also
	// rejects a G: junction leading to the system disk.
	if runtime.GOOS == "windows" && strings.EqualFold(filepath.VolumeName(resolved), "C:") {
		return errors.New("image files and caches must be stored outside C:")
	}
	return nil
}

func resolvedWritePath(path string) (string, error) {
	path = filepath.Clean(path)
	for ancestor := path; ; ancestor = filepath.Dir(ancestor) {
		if resolved, err := ResolveMediaPath(ancestor); err == nil {
			suffix, err := filepath.Rel(ancestor, path)
			if err != nil {
				return "", err
			}
			return filepath.Join(resolved, suffix), nil
		} else if !errors.Is(err, os.ErrNotExist) {
			return "", err
		}
		if filepath.Dir(ancestor) == ancestor {
			return path, nil
		}
	}
}

func within(root, path string) bool {
	rel, err := filepath.Rel(root, path)
	return err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) && !filepath.IsAbs(rel)
}

// Progress and checkpoint callbacks run on separate goroutines. Each is
// serial, and runChild joins both before retry or return. Stop the child on
// panic and let Run report the failure alongside any completed output.
func guardImageCallback[T any](callback func(T), name string, cancel context.CancelFunc, failure *error) func(T) {
	if callback == nil {
		return nil
	}
	return func(value T) {
		if *failure != nil {
			return
		}
		defer func() {
			if cause := recover(); cause != nil {
				*failure = fmt.Errorf("%s callback failed: %v", name, cause)
				cancel()
			}
		}()
		callback(value)
	}
}

func (e *Engine) Run(ctx context.Context, p Profile, r Request, progress func(Progress)) (result Result, runErr error) {
	if err := ctx.Err(); err != nil {
		return Result{}, err
	}
	ctx = WithDiskReserve(ctx, e.config.MinFreeDiskMiB)
	e.mu.Lock()
	if e.closed || e.done != nil {
		e.mu.Unlock()
		return Result{}, errors.New("image engine is closed or already running")
	}
	ctx, cancel := context.WithCancel(ctx)
	done := make(chan struct{})
	e.done = done
	e.cancel = cancel
	e.mu.Unlock()
	defer func() {
		cancel()
		e.mu.Lock()
		e.done = nil
		e.cancel = nil
		e.pid = 0
		close(done)
		e.mu.Unlock()
	}()
	runnerStatus := e.StatusContext(ctx)
	if err := ctx.Err(); err != nil {
		return Result{}, err
	}
	if !runnerStatus.Ready {
		return Result{}, errors.New(runnerStatus.Error)
	}
	if r.Video != nil {
		// Progress callbacks may edit the caller's next request. Keep the
		// admitted shape, fallback policy and publication checks together.
		video := *r.Video
		if video.Long != nil {
			long := *video.Long
			video.Long = &long
		}
		if video.History != nil {
			history := *video.History
			video.History = &history
		}
		video.WindowPrompts = slices.Clone(video.WindowPrompts)
		r.Video = &video
	}
	if err := runnerStatus.ValidateCapabilities(p, r); err != nil {
		return Result{}, err
	}
	p, mask, err := runnerStatus.prepareImageRequest(p, r)
	if err != nil {
		return Result{}, err
	}
	if r.CPUOnly {
		// Reject an unsupported backend before preparing references or staging adapters.
		if r.VideoCheckpoint.Step() > 0 && !r.Video.LongResume() {
			return Result{}, errors.New("Libere VRAM para retomar o passo que foi calculado na GPU.")
		}
		if cpuErr := r.Video.CPUFallbackError(); cpuErr != nil {
			return Result{}, cpuErr
		}
	}
	prompt, negativePrompt := r.Prompt, r.NegativePrompt
	var timeline string
	if r.Video != nil && p.IsMiniMaxVideo() {
		prompt, timeline, err = r.miniMaxVideoPrompts()
		if err != nil {
			return Result{}, err
		}
	}
	var original image.Point
	if r.Inpaint != nil && r.Inpaint.Crop {
		cfg, err := referenceImageConfig(r.ReferenceImages[0])
		if err != nil {
			return Result{}, err
		}
		original = image.Pt(cfg.Width, cfg.Height)
		var canvas image.Point
		r.crop, canvas = planInpaintCrop(mask, original, image.Pt(p.Width, p.Height))
		p.Width, p.Height = canvas.X, canvas.Y
	}
	output := filepath.Clean(r.OutputPath)
	extension := ".png"
	if r.Video != nil {
		extension = ".webm"
	}
	if !filepath.IsAbs(output) || !within(filepath.Clean(e.config.OutputDir), output) || strings.ToLower(filepath.Ext(output)) != extension || strings.Contains(filepath.Base(output), "%") {
		return Result{}, fmt.Errorf("output must be a %s file inside the configured output directory", extension)
	}
	if err := validateWritePath(output); err != nil {
		return Result{}, err
	}
	rootResolved, err := resolvedWritePath(e.config.OutputDir)
	if err != nil {
		return Result{}, err
	}
	outputResolved, err := resolvedWritePath(output)
	if err != nil {
		return Result{}, err
	}
	if !within(rootResolved, outputResolved) {
		return Result{}, errors.New("image output resolves outside the configured output directory")
	}
	if _, err := os.Lstat(output); err == nil {
		return Result{}, errors.New("image output already exists")
	} else if !errors.Is(err, os.ErrNotExist) {
		return Result{}, err
	}
	if r.Series != nil {
		if !runnerStatus.ImageSeriesSupported || r.Video != nil {
			return Result{}, errors.New("runner does not support image series")
		}
		if err := r.Series.validate(output, r.Seed); err != nil {
			return Result{}, err
		}
		// The stdin writer and publisher run independently. Keep their validated
		// names, seeds and prompt order stable across callbacks and child retries.
		plan := *r.Series
		plan.Outputs = slices.Clone(plan.Outputs)
		plan.Prompts = slices.Clone(plan.Prompts)
		r.Series = &plan
	}
	// Retries rebuild the arguments and cache key. Keep the validated inputs
	// even if a progress callback edits the caller's next image or video.
	r.ReferenceImages = slices.Clone(r.ReferenceImages)
	p.LoRAs = slices.Clone(p.LoRAs)
	if p.MOSSEditLoRA != nil {
		adapter := *p.MOSSEditLoRA
		p.MOSSEditLoRA = &adapter
	}
	source, err := r.captureHistorySource(runnerStatus)
	if err != nil {
		return Result{}, err
	}
	if err := runnerStatus.CheckGenerationSpace(ctx, filepath.Dir(output), e.config.WorkDir, p, r); err != nil {
		return Result{}, err
	}
	var diskGuard <-chan error
	if e.config.MinFreeDiskMiB > 0 {
		diskGuard = monitorImageDisks(ctx, cancel, []string{e.config.WorkDir, filepath.Dir(output)})
		// Preparation, composition and muxing can also trip the monitor.
		// Join it on every exit and keep the disk diagnosis on these paths.
		defer func() {
			cancel()
			if diskErr := <-diskGuard; diskErr != nil {
				runErr = errors.Join(diskErr, runErr)
			}
		}()
	}
	for _, dir := range []string{e.config.WorkDir, filepath.Dir(output)} {
		if err := os.MkdirAll(dir, 0700); err != nil {
			return Result{}, err
		}
	}
	for _, sub := range []string{"cuda-cache", "cache", "hf/hub", "hf/xet", "local", "appdata", "home"} {
		if err := os.MkdirAll(filepath.Join(e.config.WorkDir, sub), 0700); err != nil {
			return Result{}, err
		}
	}
	jobDir, err := os.MkdirTemp(e.config.WorkDir, "job-")
	if err != nil {
		return Result{}, err
	}
	defer os.RemoveAll(jobDir)
	r.ReferenceImages, err = focusedReferences(ctx, jobDir, r.ReferenceImages, r.ReferenceFocus)
	if err != nil {
		return Result{}, err
	}
	finalPath := output
	// A second engine or exporter may claim the destination during inference.
	// Keep all native writes and retry cleanup private until validation succeeds.
	staging, err := os.MkdirTemp(filepath.Dir(finalPath), ".wildimage-")
	if err != nil {
		return Result{}, err
	}
	defer os.RemoveAll(staging)
	output = filepath.Join(staging, "generated"+extension)
	if r.Inpaint != nil {
		if err := writeInpaintMask(mask, jobDir, p.Width, p.Height, r.crop, original); err != nil {
			return Result{}, err
		}
	}
	loraTags, pinnedLoRA, err := prepareRunnerLoRAs(ctx, p.requestLoRAs(r.ReferenceImages), e.config.ModelsDir, jobDir)
	if err != nil {
		return Result{}, err
	}
	if pinnedLoRA != nil {
		defer pinnedLoRA.Close()
		r.loraDir = filepath.Dir(pinnedLoRA.Name())
	} else if loraTags != "" {
		r.loraDir, r.loraAliases = filepath.Join(jobDir, "loras"), true
		active := 0
		for _, lora := range p.requestLoRAs(r.ReferenceImages) {
			if lora.Scale != 0 {
				defer forgetConditioningDigest(filepath.Join(r.loraDir, jobLoRAName(active, lora.Path)))
				active++
			}
		}
	}
	if r.Video == nil {
		if r.Series != nil || len(r.ReferenceImages) > 0 && p.StageComponents && p.OffloadToCPU {
			p = p.withReferenceProbe()
		}
		prompt, negativePrompt = p.runnerReferencePrompts(len(r.ReferenceImages), prompt, negativePrompt)
	} else if p.IsMiniMaxVideo() {
		if r.Video.History != nil && !r.resumeHasHistory(runnerStatus) {
			if err := prepareHistory(ctx, jobDir, r.HistoryFile, r.Video.History, p.Width, p.Height); err != nil {
				return Result{}, err
			}
			// Only retries of this job can reuse the decoded file. Do not
			// let unique temporary names evict hot weight identities.
			defer forgetConditioningDigest(filepath.Join(jobDir, "history.rgb"))
			if err := source.check(); err != nil {
				return Result{}, err
			}
		}
		if r.VoiceReference != nil {
			if err := os.WriteFile(filepath.Join(jobDir, "voice.wav"), r.VoiceReference, 0600); err != nil {
				return Result{}, err
			}
		}
		if timeline != "" {
			if err := os.WriteFile(filepath.Join(jobDir, "timeline.txt"), []byte(timeline), 0600); err != nil {
				return Result{}, err
			}
		}
	}
	if err := os.WriteFile(filepath.Join(jobDir, "prompt.txt"), []byte(p.runnerLoRAPrompt(prompt, loraTags)), 0600); err != nil {
		return Result{}, err
	}
	if err := os.WriteFile(filepath.Join(jobDir, "negative.txt"), []byte(negativePrompt), 0600); err != nil {
		return Result{}, err
	}
	seed := r.Seed
	if r.VideoCheckpoint.Step() > 0 {
		seed = r.VideoCheckpoint.seed
	}
	seed = ResolveSeed(seed)
	start := time.Now()
	log := &progressLog{start: start, expectedSteps: p.Steps, video: r.Video != nil}
	var progressErr, saveErr error
	log.callback = guardImageCallback(progress, "image progress", cancel, &progressErr)
	r.SaveVideoCheckpoint = guardImageCallback(r.SaveVideoCheckpoint, "video checkpoint", cancel, &saveErr)
	defer func() {
		// Count interrupted attempts from the same point as successful
		// ones. A resumed video should not charge the wait for other models.
		if r.Video != nil && result.DurationSeconds == 0 {
			result.DurationSeconds = time.Since(start).Seconds()
		}
		if progressErr != nil || saveErr != nil {
			runErr = errors.Join(progressErr, saveErr, runErr)
		}
	}()
	if r.Series != nil {
		series := &imageSeriesRun{plan: r.Series, staging: staging, destination: filepath.Dir(finalPath), started: start,
			width: p.Width, height: p.Height, group: seriesGroupSize(p, r), revision: runnerStatus.Revision}
		series.legacyGroup = series.group
		if runnerStatus.QwenStreamSeriesSupported && (len(r.ReferenceImages) == 0 || runnerStatus.QwenReferenceGroupsSupported) {
			series.group = qwenStreamGroupSize(p, r, series.legacyGroup)
		}
		if r.Inpaint != nil {
			series.compose = func(img image.Image, dest string) (image.Point, error) {
				return composeInpaint(ctx, mask, r.ReferenceImages[0], img, dest, r.crop)
			}
		}
		if r.Series.Sequential || len(r.Series.Prompts) != 0 {
			series.group, series.legacyGroup = 1, 1
		}
		if len(r.Series.Prompts) != 0 {
			if !runnerStatus.ImagePromptSeriesSupported {
				return Result{}, errors.New("runner does not support distinct image prompts")
			}
			if count := len(r.ReferenceImages); count > 0 {
				series.referenceFormat = p.imageReferenceFormat()
				series.referenceCount = count
			}
		}
		r.seriesRun = series
		log.series = series
		series.stop = cancel
		output = filepath.Join(staging, "series.png")
	}
	if !r.crop.Empty() {
		log.emit(Progress{Phase: "preparing", Message: fmt.Sprintf("Editando recorte de %d × %d pixels em %d × %d. A saída mantém as dimensões da referência.", r.crop.Dx(), r.crop.Dy(), p.Width, p.Height)}, true)
	}
	mode := imageGPUResident
	residentFailedAt := max(0, r.GPUResidentFailedAtMiB)
	if r.CPUOnly {
		mode = imageRAMCPU
	} else if p.OffloadToCPU && p.MaxVRAMMiB > 0 && p.MaxVRAMMiB <= residentFailedAt {
		mode = imageRAMGPU
		log.emit(Progress{Phase: "ram_offload", Message: "O modelo já excedeu esse limite de VRAM neste lote. Tentando a GPU com apoio da RAM."}, true)
	}
	reference, checkpoint, err := runnerStatus.prepareWanRecovery(p, r)
	if err != nil {
		return Result{}, err
	}
	defer reference.release()
	if checkpoint.close != nil {
		log.wan.savedStep = r.VideoCheckpoint.Step()
		defer func() {
			if step := checkpoint.publishedStep(r.Video.CheckpointUnits(p.Steps)); r.VideoCheckpoint != nil && step > 0 {
				*r.VideoCheckpoint = VideoCheckpoint{memory: checkpoint, step: step, size: checkpoint.size, seed: seed}
			} else {
				checkpoint.release()
				if r.VideoCheckpoint != nil {
					*r.VideoCheckpoint = VideoCheckpoint{}
				}
			}
		}()
	}
	var decoded image.Image
	pngValidated := false
	var videoCheck webMCheck
	defer videoCheck.release()
	eagerCUDA := false
	retriedStep := false
	retriedSeries := false
	allowCUDARetry := runtime.GOOS == "windows" && !cudaload.HasExplicitModuleLoading(os.Environ())
	for {
		firstPending := 0
		if s := r.seriesRun; s != nil {
			firstPending = s.next
		}
		childProfile := p
		if p.MaxRAMMiB > 0 {
			// The parent owns these mappings for the full attempt. Round their
			// combined size up once so native allocations stay inside the job cap.
			childProfile.MaxRAMMiB -= int((reference.size + checkpoint.size + (1 << 20) - 1) >> 20)
			if childProfile.MaxRAMMiB <= 0 {
				return Result{}, errors.New("O limite de RAM foi consumido pela memória de retomada do vídeo.")
			}
		}
		err = e.runChild(ctx, childProfile, r, jobDir, output, seed, mode, eagerCUDA, runnerStatus, log, reference, checkpoint)
		if s := r.seriesRun; s != nil {
			// The process can exit after a rename and before its stdout notification.
			s.collect(len(s.plan.Outputs))
			if s.err != nil {
				return s.last, s.err
			}
			if s.next == len(s.plan.Outputs) {
				// Each requested PNG was validated and published, including
				// any output renamed just before a native teardown failure.
				err = nil
				break
			}
			if err == nil {
				err = errors.New("native image series ended before all requested images were saved")
			}
		}
		if err != nil && checkpoint.view != nil {
			log.wan.savedStep = checkpoint.publishedStep(r.Video.CheckpointUnits(p.Steps))
		}
		select {
		case diskErr := <-diskGuard:
			runErr = diskErr
		default:
		}
		var exit *exec.ExitError
		if runErr != nil || ctx.Err() != nil || !errors.As(err, &exit) {
			break
		}
		if s := r.seriesRun; s != nil && exit.ExitCode() == seriesReopenExitCode && s.next > firstPending && runtime.GOOS == "windows" && len(r.ReferenceImages) > 0 {
			log.emit(Progress{Phase: "preparing", BatchIndex: s.next + 1,
				Message: fmt.Sprintf("Liberando a memória do gerador antes da imagem %d de %d.", s.next+1, len(s.plan.Outputs))}, true)
			continue
		}
		if s := r.seriesRun; s != nil && !retriedSeries && runtime.GOOS == "windows" && uint32(exit.ExitCode()) == 0xc0000005 {
			// The previous child has exited. Restart once with the original
			// remaining seeds and a single latent per group.
			retriedSeries = true
			s.group = 1
			log.emit(Progress{Phase: "preparing", BatchIndex: s.next + 1,
				Message: fmt.Sprintf("Reabrindo o gerador para continuar na imagem %d de %d.", s.next+1, len(s.plan.Outputs))}, true)
			continue
		}
		if r.Video != nil && exit.ExitCode() == RAMBudgetExitCode {
			reason := log.wan.ramShortfall
			if reason == "" {
				reason = "RAM insuficiente para concluir esta etapa do vídeo dentro da memória disponível."
			}
			log.emit(Progress{Phase: "ram_memory_limit", Message: reason}, true)
			err = errors.Join(errors.New(reason), err)
			break
		}
		if s := r.seriesRun; s != nil && (exit.ExitCode() == RAMBudgetExitCode ||
			exit.ExitCode() == GPUOutOfMemoryExitCode && (log.counterPhase == "decoding" || len(r.ReferenceImages) > 0)) {
			// Reduce resident latents on the current backend before changing placement.
			// The decoder phase survives tensor-load messages and requires no UI listener.
			// A streaming writer can publish all but the final image, with
			// or without references. If this attempt could group seeds,
			// retry the remaining work once at each smaller group size.
			if min(s.group, len(s.plan.Outputs)-firstPending) > 1 {
				remaining := min(s.group, len(s.plan.Outputs)-s.next)
				s.group = max(1, remaining/2)
				log.emit(Progress{Phase: "preparing", Message: "Reduzindo o grupo de imagens para respeitar a memória disponível."}, true)
				continue
			}
		}
		if mode == imageRAMCPU {
			break
		}
		retryCUDA := allowCUDARetry && !eagerCUDA && cudaload.IsSharedObjectInitFailure(log.tail())
		retryMemory := p.OffloadToCPU && exit.ExitCode() == GPUOutOfMemoryExitCode
		// Retry a terminated native process once with the last published step.
		// Host-budget exits, validation errors and user cancellations stay final.
		nativeCrash := exit.ExitCode() < 0 || runtime.GOOS == "windows" && uint64(exit.ExitCode()) >= 0x80000000
		resume := !retriedStep && checkpoint.name != "" && log.wan.savedStep > 0 && (nativeCrash || retryMemory && mode == imageRAMGPU)
		if !retryCUDA && !retryMemory && !resume {
			break
		}
		if r.Video != nil {
			native := r.Video.nativeVideoOutput(output, p.Width, p.Height, r.Video.omittedHistory(runnerStatus), p.IsMiniMaxVideo())
			if videoCheck.probe(ctx, native) == nil || ctx.Err() != nil {
				break
			}
		} else if r.seriesRun == nil {
			var checkErr error
			decoded, checkErr = readOutputPNG(output, p.Width, p.Height, r.Inpaint != nil)
			if checkErr == nil {
				pngValidated = true
				break
			}
		}
		// The failed process and its CPU/GPU resources have been fully closed.
		// A saved PNG, cancellation, and unrelated errors must never trigger a
		// second generation. Both recoveries keep the seed and image settings.
		if err := ctx.Err(); err != nil {
			break
		}
		if removeErr := os.Remove(output); removeErr != nil && !errors.Is(removeErr, os.ErrNotExist) {
			return Result{}, fmt.Errorf("remove incomplete GPU attempt: %w", removeErr)
		}
		if retryCUDA {
			eagerCUDA = true
			log.emit(Progress{Phase: "cuda_module_retry", Message: "O CUDA falhou ao inicializar um kernel. Tentando novamente na GPU com carregamento antecipado e a mesma seed."}, true)
			continue
		}
		if resume {
			retriedStep = true
			mode = imageRAMGPU
			msg := fmt.Sprintf("Reabrindo o gerador na GPU com o passo %d salvo na RAM.", log.wan.savedStep)
			if log.wan.motion {
				msg = fmt.Sprintf("Reabrindo o gerador na GPU com a janela %d salva na RAM.", log.wan.savedStep)
			}
			log.emit(Progress{Phase: "ram_offload", Message: msg}, true)
			continue
		}
		if mode == imageGPUResident {
			residentFailedAt = p.MaxVRAMMiB
			mode = imageRAMGPU
			log.emit(Progress{Phase: "ram_offload", Message: "Os pesos e buffers não couberam na GPU; usando RAM dentro do orçamento e mantendo o cálculo na GPU."}, true)
		} else {
			if cpuErr := r.Video.CPUFallbackError(); cpuErr != nil {
				if log.wan.vramShortfall != "" {
					cpuErr = errors.New(log.wan.vramShortfall)
				}
				log.emit(Progress{Phase: "gpu_memory_limit", Message: cpuErr.Error()}, true)
				err = errors.Join(cpuErr, err)
				break
			}
			mode = imageRAMCPU
			reference.release()
			if log.wan.savedStep == 0 && !r.Video.LongResume() {
				checkpoint.release()
			}
			log.emit(Progress{Phase: "cpu_fallback", Message: "A GPU não comportou o cálculo com offload; tentando na CPU dentro do orçamento de RAM."}, true)
		}
	}
	if runErr != nil {
		// Keep the actionable disk reason instead of reporting a generic cancel.
	} else if ctx.Err() != nil {
		runErr = ctx.Err()
	} else if err != nil {
		runErr = err
	}
	if r.seriesRun != nil {
		return r.seriesRun.last, runErr
	}
	if r.Video != nil {
		if r.Video.History != nil {
			// A native teardown failure can follow a complete window. Validate
			// it in finishHistory and retain the original error with the result.
			// Never start a mux after cancellation or a disk guard stop.
			var exit *exec.ExitError
			if runErr != nil && (ctx.Err() != nil || !errors.As(runErr, &exit)) {
				return Result{}, runErr
			}
			releaseHistoryScratch(jobDir)
			if r.Video.History.Include {
				if err := source.check(); err != nil {
					return Result{}, errors.Join(runErr, err)
				}
			}
			log.emit(Progress{Phase: "saving", Message: "Unindo vídeo e áudio sem repetir a sobreposição"}, true)
			output, err = videoCheck.finishHistory(ctx, r.HistoryFile, output, *r.Video, p.Width, p.Height, r.Video.omittedHistory(runnerStatus), r.HistorySilent)
			if err != nil {
				return Result{}, errors.Join(runErr, err)
			}
			if r.Video.History.Include {
				if err := source.check(); err != nil {
					return Result{}, errors.Join(runErr, err)
				}
			}
		}
		final := r.Video.nativeVideoOutput(output, p.Width, p.Height, 0, p.IsMiniMaxVideo())
		if r.Video.History != nil {
			final.frames, final.pcmFrames = r.Video.PublishedFrames(), 0 // The join produces Opus.
		}
		if err := videoCheck.publish(final, finalPath); err != nil {
			if runErr != nil {
				return Result{}, runErr
			}
			return Result{}, err
		}
		attentionUsed := log.wan.attentionUsed
		if mode == imageRAMCPU {
			attentionUsed = "cpu"
		}
		if runErr == nil {
			runErr = ctx.Err()
		}
		return Result{Path: finalPath, MIMEType: "video/webm", VideoAttentionUsed: attentionUsed, Width: p.Width, Height: p.Height, Seed: seed, DurationSeconds: time.Since(start).Seconds(), RunnerRevision: runnerStatus.Revision}, runErr
	}
	if !pngValidated {
		log.emit(Progress{Phase: "validating_output", Message: "Verificando o PNG salvo"}, true)
		var decodeErr error
		decoded, decodeErr = readOutputPNG(output, p.Width, p.Height, r.Inpaint != nil)
		if decodeErr != nil {
			_ = os.Remove(output)
			if runErr != nil {
				return Result{}, runErr
			}
			return Result{}, fmt.Errorf("runner did not produce a complete PNG with the requested dimensions: %w", decodeErr)
		}
	}
	if r.Inpaint != nil {
		if runErr != nil {
			return Result{}, runErr
		}
		output = filepath.Join(staging, "composite.png")
		size, err := composeInpaint(ctx, mask, r.ReferenceImages[0], decoded, output, r.crop)
		if err != nil {
			return Result{}, err
		}
		p.Width, p.Height = size.X, size.Y
	}
	if err := publishOutput(output, finalPath); err != nil {
		return Result{}, errors.Join(runErr, err)
	}
	result = Result{Path: finalPath, MIMEType: "image/png", Width: p.Width, Height: p.Height, Seed: seed, DurationSeconds: time.Since(start).Seconds(), RunnerRevision: runnerStatus.Revision}
	// A process can fail, or cancellation can arrive, immediately after it saves
	// the complete image. Return both facts so the caller can preserve the asset
	// while still reporting cancellation/failure and restoring the chat model.
	if runErr != nil {
		return result, runErr
	}
	if err := ctx.Err(); err != nil {
		return result, err
	}
	// A CPU fallback (or a CPU-only turn) does not invalidate a confirmed
	// resident failure. Keep trying GPU compute with RAM offload at this
	// budget, and retry full residency when the available budget grows.
	if mode != imageGPUResident {
		result.GPUResidentFailedAtMiB = residentFailedAt
	}
	log.emit(Progress{Phase: "completed", Message: "Image saved", Current: p.Steps, Total: p.Steps}, true)
	return result, nil
}

func (e *Engine) runChild(ctx context.Context, p Profile, r Request, jobDir, output string, seed int64, mode imageMemoryMode, eagerCUDA bool, status RunnerStatus, log *progressLog, reference, checkpoint wanReference) error {
	// A retry in this run may already have committed a motion window,
	// before the caller's checkpoint is updated at the end of Run.
	resume := r.miniMaxResume(status, checkpoint, p.Steps)
	args := status.buildArgumentsForMode(p, r, jobDir, output, seed, mode)
	if mode == imageRAMCPU {
		// CPU conditioning gets a separate exact cache namespace. The saved
		// profile, generation summary and user-selected resource caps stay intact.
		p.EncoderOnCPU, p.VAEOnCPU = true, true
	}
	if r.seriesRun != nil {
		args = append(args, "--wildimage-series")
	}
	cmd := exec.CommandContext(ctx, e.config.RunnerPath, args...)
	if s := r.seriesRun; s != nil {
		if mode != imageGPUResident && len(r.ReferenceImages) > 0 {
			s.group = 1
		}
		spaceForGroup := func(group int) error {
			return CheckDiskSpace(ctx, output, int64(min(group, len(s.plan.Outputs)-s.next))*OutputSpaceBudget(p.Width, p.Height, nil))
		}
		if err := spaceForGroup(s.group); err != nil {
			if s.group <= s.legacyGroup || !IsDiskSpaceError(err) {
				return err
			}
			s.group = s.legacyGroup
			if err := spaceForGroup(s.group); err != nil {
				return err
			}
		}
		cmd.Stdin = s.seedInput()
	}
	cmd.Dir = jobDir
	cmd.Env = isolatedEnvironment(e.config, jobDir)
	if mode == imageRAMCPU {
		// The CLI enumerates plugins before it applies --backend cpu.
		// Keep a failed or unsupported GPU out of the CPU child entirely.
		cmd.Env = append(cmd.Env, "CUDA_VISIBLE_DEVICES=-1")
	}
	if s := r.seriesRun; s != nil && len(s.plan.Prompts) != 0 {
		cmd.Env = append(cmd.Env, "WILDIMAGE_SERIES_ITEMS=1")
	}
	if runtime.GOOS == "windows" && r.seriesRun != nil && len(r.ReferenceImages) > 0 {
		cmd.Env = append(cmd.Env, "WILDIMAGE_SERIES_REOPEN=1")
	}
	if s := r.seriesRun; s != nil && s.group > s.legacyGroup {
		cmd.Env = append(cmd.Env, "WILDIMAGE_QWEN_SERIES_GROUP="+strconv.Itoa(s.group))
	}
	if r.Video != nil {
		cmd.Env = append(cmd.Env, "WILDLLAMA_VIDEO_PROGRESS=1")
		if p.IsMiniMaxVideo() {
			if mode != imageRAMCPU {
				switch choice := r.Video.MiniMaxAttentionPreference(); choice {
				case MiniMaxAttentionFlash, MiniMaxAttentionFlash4, MiniMaxAttentionCuDNN:
					cmd.Env = append(cmd.Env, "WILDLLAMA_H3_ATTENTION="+choice)
				}
			}
			r.VideoProjection.pass(cmd, r.Video.History)
		}
		if r.Video.LongEnabled() {
			cmd.Env = append(cmd.Env, "WILDLLAMA_H3_WINDOWS="+r.Video.WindowsSpec())
			if r.Video.History != nil {
				if !resume.reuseHistory {
					cmd.Env = append(cmd.Env, "WILDLLAMA_H3_HISTORY_RGB=history.rgb", "WILDLLAMA_H3_HISTORY_PCM=history.pcm")
				}
				if omit := r.Video.omittedHistory(status); omit > 0 {
					cmd.Env = append(cmd.Env, "WILDLLAMA_H3_SKIP_RGB="+strconv.Itoa(omit))
				}
			}
			if r.Video.WindowPrompts != nil {
				cmd.Env = append(cmd.Env, "WILDLLAMA_H3_WINDOW_PROMPTS="+filepath.Join(jobDir, "timeline.txt"))
			} else if r.Video.Story != "" {
				cmd.Env = append(cmd.Env, "WILDLLAMA_H3_STORY="+filepath.Join(jobDir, "timeline.txt"))
			}
			checkpoint.pass(cmd, "WILDLLAMA_H3_STEP")
		}
		if p.IsWanRapid() && mode != imageRAMCPU && r.Video.AttentionPreference() == WanAttentionSageFP8 {
			cmd.Env = append(cmd.Env, "WILDLLAMA_WAN_ATTENTION="+WanAttentionSageFP8)
		}
		if p.IsWanRapid() && mode != imageRAMCPU && (p.Steps > 1 || p.CFGScale > 1) {
			cmd.Env = append(cmd.Env, "WILDLLAMA_WAN_WEIGHT_CACHE=1")
		}
		if mode != imageRAMCPU {
			reference.pass(cmd, "WILDLLAMA_WAN_REFERENCE")
			if !r.Video.LongEnabled() {
				checkpoint.pass(cmd, "WILDLLAMA_WAN_STEP")
			}
		}
	}
	if eagerCUDA && mode != imageRAMCPU {
		cmd.Env = append(cmd.Env, cudaload.ModuleLoadingEnv+"=EAGER")
	}
	// Each H3 window is keyed by the final chapter text and the exact input
	// tensors in the runner. Do not persist conditioning for voice jobs.
	// A final committed H3 slot bypasses the encoders completely. Avoid
	// hashing multi-GB weights just to configure an unused prompt cache.
	// Native validation of the checkpoint layout and schedule is unchanged.
	cacheable := r.Video == nil || (p.IsMiniMaxVideo() && !resume.decodeOnly && status.MiniMaxVideoStaging && r.VoiceReference == nil &&
		(!r.Video.LongEnabled() || status.MiniMaxWindowCache))
	if cacheable && status.ConditioningCacheSupported && e.config.ConditioningCacheMiB > 0 {
		var attempt conditioningAttempt
		cacheEnv, cacheErr := attempt.environment(ctx, e.config, p, r, status.Revision, log.callback)
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if cacheErr == nil {
			cmd.Env = append(cmd.Env, cacheEnv...)
			if !resume.reuseHistory && status.MiniMaxHistoryCache && len(cacheEnv) > 0 && r.VideoHistoryCache != nil {
				if release := r.VideoHistoryCache.bind(ctx, cmd, p, r, e.config, mode, status, attempt.stagedDigests); release != nil {
					defer release()
				}
			}
		}
	}
	// Hashing the imported frames may have observed cancellation after
	// the prompt lookup. Do not reset the preview or announce a new try.
	if err := ctx.Err(); err != nil {
		return err
	}
	prepareCommand(cmd)
	cmd.Stdout, cmd.Stderr = log, log
	var guardMu sync.Mutex
	var guard io.Closer
	cmd.Cancel = func() error {
		guardMu.Lock()
		defer guardMu.Unlock()
		if guard != nil {
			_ = guard.Close()
		}
		if cmd.Process != nil {
			return cmd.Process.Kill()
		}
		return nil
	}
	cmd.WaitDelay = 5 * time.Second
	message := "Starting the isolated CUDA image runner"
	if r.Video != nil {
		message = "Iniciando o gerador de vídeo na GPU"
	}
	if mode == imageRAMCPU {
		message = "Iniciando a tentativa na CPU com os mesmos parâmetros e orçamento de RAM."
	} else if eagerCUDA {
		message = "Reiniciando o gerador com carregamento antecipado dos kernels CUDA."
	}
	log.mu.Lock()
	if r.VideoProjection != nil && log.wan.attempt > 0 {
		r.VideoProjection.resetAttempt()
	}
	log.counterPhase, log.loadPhase = "", ""
	if r.Video != nil {
		log.wan.restart(p.CFGScale)
		if p.IsMiniMaxVideo() {
			log.wan.startH3(*r.Video, status)
		}
	}
	log.lines = log.lines[:0]
	log.emit(Progress{Phase: "starting", Message: message, VideoAttempt: log.wan.attempt}, true)
	log.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return err
	}
	if r.Video.LongResume() && r.SaveVideoCheckpoint != nil && checkpoint.view != nil {
		wake, join := checkpoint.startVideoWriter(seed, r.Video.CheckpointUnits(p.Steps), r.SaveVideoCheckpoint)
		log.checkpointReady = wake
		defer func() {
			log.checkpointReady = nil
			join()
		}()
	}
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("start image runner: %w", err)
	}
	peak, closePeak := newImageWorkingSet(cmd.Process.Pid)
	if closePeak != nil {
		defer closePeak()
	}
	e.mu.Lock()
	e.pid = cmd.Process.Pid
	e.mu.Unlock()
	log.mu.Lock()
	log.pid = cmd.Process.Pid
	log.peakWorkingSet = peak
	log.mu.Unlock()
	defer func() {
		e.mu.Lock()
		e.pid = 0
		e.mu.Unlock()
		log.mu.Lock()
		log.sampleWorkingSet()
		log.peakWorkingSet = nil
		log.pid = 0
		log.mu.Unlock()
	}()
	guardMu.Lock()
	guard, err := attachChild(cmd)
	guardMu.Unlock()
	if err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return fmt.Errorf("isolate image process: %w", err)
	}
	defer func() { guardMu.Lock(); _ = guard.Close(); guardMu.Unlock() }()
	err = cmd.Wait()
	log.flush()
	if err != nil {
		return fmt.Errorf("image runner failed: %w: %s", err, log.tail())
	}
	return nil
}

func (status RunnerStatus) buildArgumentsForMode(p Profile, r Request, jobDir, output string, seed int64, mode imageMemoryMode) []string {
	p = p.WithLoRASampling()
	encoderFlag := "--llm"
	if p.IsWanRapid() {
		encoderFlag = "--t5xxl"
	}
	args := []string{"--diffusion-model", p.DiffusionModel, encoderFlag, p.TextEncoder, "--vae", p.VAE,
		"--prompt-file", filepath.Join(jobDir, "prompt.txt"), "--negative-prompt-file", filepath.Join(jobDir, "negative.txt"),
		"--width", strconv.Itoa(p.Width), "--height", strconv.Itoa(p.Height), "--steps", strconv.Itoa(p.Steps),
		"--cfg-scale", strconv.FormatFloat(p.CFGScale, 'g', -1, 64), "--sampling-method", p.Sampler, "--seed", strconv.FormatInt(seed, 10), "--output", output}
	if p.Tokenizer != "" {
		args = append(args, "--tokenizer", p.Tokenizer)
	}
	if r.Inpaint != nil {
		args = append(args, "--init-img", r.ReferenceImages[0], "--mask", filepath.Join(jobDir, "mask.png"), "--strength", "1")
		if !r.crop.Empty() {
			args = append(args, "--inpaint-crop", fmt.Sprintf("%d,%d,%d,%d", r.crop.Min.X, r.crop.Min.Y, r.crop.Dx(), r.crop.Dy()))
		}
	}
	stage := "off"
	if p.StageComponents {
		stage = "on"
	}
	args = append(args, "--stage-components", stage, "--max-ram", strconv.FormatFloat(float64(p.MaxRAMMiB)/1024, 'f', -1, 64),
		"--vram-reserve", strconv.FormatFloat(float64(p.VRAMReserveMiB)/1024, 'f', -1, 64))
	backend := "cuda0"
	if p.VAEOnCPU {
		backend += ",vae=cpu"
	}
	if p.EncoderOnCPU {
		backend += ",te=cpu"
	}
	if mode == imageRAMCPU {
		backend = "cpu"
	}
	if mode != imageGPUResident {
		args = append(args, "--params-backend", "cpu", "--offload-to-cpu", "--auto-fit", "off")
	} else if r.Video != nil {
		// Wan activation memory scales with the clip. Let the native planner fit the
		// graph and weights to the measured job budget on the first attempt.
		args = append(args, "--auto-fit", "on")
	} else if p.OffloadToCPU {
		placement := backend
		if p.StageComponents {
			// Keep the denoiser resident across steps and free inactive GPU
			// copies of the encoder and VAE between phases.
			placement = "cuda0"
			if p.EncoderOnCPU {
				placement += ",te=cpu"
			} else {
				placement += ",te=disk"
			}
			if p.VAEOnCPU {
				placement += ",vae=cpu"
			} else {
				placement += ",vae=disk"
			}
		}
		args = append(args, "--params-backend", placement, "--auto-fit", "off")
		if !allowMiniMaxSegmentation(p, mode) {
			args = append(args, "--disable-segmented-compute")
		} else {
			args = append(args, miniMaxAttentionArguments(p, r)...)
		}
	} else if p.StageComponents {
		args = append(args, "--params-backend", "disk", "--auto-fit", "off")
	} else {
		args = append(args, "--auto-fit", "on")
	}
	args = append(args, "--backend", backend)
	if p.Sigmas != "" {
		args = append(args, "--sigmas", p.Sigmas)
	}
	if p.Scheduler != "" {
		args = append(args, "--scheduler", p.Scheduler)
	}
	if p.MaxVRAMMiB > 0 {
		args = append(args, "--max-vram", strconv.FormatFloat(float64(p.MaxVRAMMiB)/1024, 'f', -1, 64))
	}
	if p.CPUThreads > 0 {
		args = append(args, "--threads", strconv.Itoa(p.CPUThreads))
	}
	flash, sage := p.FlashAttention, p.SageAttention
	if r.Video != nil && p.IsMiniMaxVideo() {
		// Eligible diffusion layers can use Sage. The encoder, VAE and
		// unsupported diffusion shapes retain the existing flash path.
		flash, sage = true, r.Video.MiniMaxAttentionPreference() == MiniMaxAttentionSage
	}
	if flash {
		args = append(args, "--flash-attn", "on")
	} else {
		args = append(args, "--flash-attn", "off")
	}
	if sage && !status.SageAttentionUnavailable && mode != imageRAMCPU {
		args = append(args, "--sage-attn")
	}
	if p.VAETiling {
		args = append(args, "--vae-tiling")
	}
	if r.Video != nil {
		args = append(args, "-M", "vid_gen", "--video-frames", strconv.Itoa(r.Video.NativeFrames()), "--fps", strconv.Itoa(r.Video.FPS), "--mmap", "--temporal-tiling")
		if p.IsMiniMaxVideo() {
			args = append(args, "--audio-vae", p.AudioVAE, "--flow-shift", "12")
		}
		if p.IsMiniMaxVideo() && r.VoiceReference != nil {
			args = append(args, "--ref-audio", filepath.Join(jobDir, "voice.wav"))
			if len(r.ReferenceImages) == 1 {
				args = append(args, "--ref-image", r.ReferenceImages[0])
			}
		} else if len(r.ReferenceImages) == 1 && r.Video.LongEnabled() && r.Video.Long.KeepReference {
			args = append(args, "--ref-image", r.ReferenceImages[0])
		} else if len(r.ReferenceImages) == 1 {
			args = append(args, "--init-img", r.ReferenceImages[0])
			if p.IsWanRapid() {
				args = append(args, "--clip_vision", p.VisionEncoder)
			}
		}
	} else if len(r.ReferenceImages) > 0 {
		if p.UsesMOSSEdit() {
			args = append(args, "--ref-image-args", "preset=moss_edit,vae_input_max_edge=384")
		} else if !sameComponentPath(p.VisionEncoder, p.TextEncoder) {
			args = append(args, "--llm_vision", p.VisionEncoder)
		}
		for _, path := range r.ReferenceImages {
			args = append(args, "-r", path)
		}
	}
	for _, lora := range p.requestLoRAs(r.ReferenceImages) {
		if lora.Scale != 0 {
			directory := r.loraDir
			if directory == "" {
				directory = filepath.Join(jobDir, "loras")
			}
			args = append(args, "--lora-model-dir", directory, "--lora-apply-mode", "at_runtime")
			break
		}
	}
	return args
}

func sameComponentPath(a, b string) bool {
	if runtime.GOOS == "windows" {
		return strings.EqualFold(filepath.Clean(a), filepath.Clean(b))
	}
	return filepath.Clean(a) == filepath.Clean(b)
}

func jobLoRAName(index int, path string) string {
	return fmt.Sprintf("lora-%d%s", index, strings.ToLower(filepath.Ext(path)))
}

func prepareLoRAs(ctx context.Context, loras []LoRA, jobDir string) (string, error) {
	var tags strings.Builder
	active := 0
	for _, lora := range loras {
		if lora.Scale == 0 {
			continue
		}
		if err := ctx.Err(); err != nil {
			return "", err
		}
		directory := filepath.Join(jobDir, "loras")
		if err := os.MkdirAll(directory, 0700); err != nil {
			return "", err
		}
		// Match the active order used by the conditioning cache, even if the
		// user keeps disabled entries in the middle of the profile.
		name := jobLoRAName(active, lora.Path)
		active++
		target := filepath.Join(directory, name)
		// Same-volume links avoid duplicating selected local adapters. A bounded
		// streaming copy handles cross-volume profiles; it is job-local and never
		// changes the original LoRA or quantized base model.
		if err := stageJobLoRA(ctx, lora.Path, target); err != nil {
			return "", err
		}
		fmt.Fprintf(&tags, "\n<lora:%s:%s>", name, strconv.FormatFloat(lora.Scale, 'g', -1, 64))
	}
	return tags.String(), nil
}

func isolatedEnvironment(config Config, jobDir string) []string {
	overrides := map[string]string{
		"TEMP": jobDir, "TMP": jobDir, "TMPDIR": jobDir,
		"PATH": filepath.Dir(config.RunnerPath) + string(os.PathListSeparator) + os.Getenv("PATH"),
	}
	for key, sub := range map[string]string{"CUDA_CACHE_PATH": "cuda-cache", "XDG_CACHE_HOME": "cache", "HF_HOME": "hf", "HF_HUB_CACHE": "hf/hub", "HF_XET_CACHE": "hf/xet", "LOCALAPPDATA": "local", "APPDATA": "appdata", "HOME": "home", "USERPROFILE": "home"} {
		overrides[key] = filepath.Join(config.WorkDir, sub)
	}
	// This upstream variable names an optional plugin FILE, not a directory.
	// Clear a parent text-runner override; the image loader discovers its own
	// modules beside sd-cli and dependent DLLs resolve from that private folder.
	overrides["GGML_BACKEND_PATH"] = ""
	// Long GPU image kernels need no busy-waiting CPU core. This only affects
	// the isolated image process; the text runner and numerical work are intact.
	// Keep an explicit override for driver/platform latency investigations.
	if runtime.GOOS == "windows" && strings.TrimSpace(os.Getenv("WILDIMAGE_CUDA_WAIT")) == "" {
		overrides["WILDIMAGE_CUDA_WAIT"] = "blocking"
	}
	for _, key := range []string{"WILDIMAGE_SERIES_ITEMS", "WILDIMAGE_SERIES_REOPEN", "WILDIMAGE_QWEN_SERIES_GROUP", "WILDIMAGE_QWEN_REFERENCE_GROUP", "WILDIMAGE_CONDITION_CACHE_DIR", "WILDIMAGE_CONDITION_NAMESPACE", "WILDIMAGE_CONDITION_STILL_NAMESPACE", "WILDIMAGE_CONDITION_CACHE_BYTES", "WILDLLAMA_VIDEO_PROGRESS", "WILDLLAMA_H3_WINDOWS", "WILDLLAMA_H3_HISTORY_RGB", "WILDLLAMA_H3_HISTORY_PCM", "WILDLLAMA_H3_HISTORY_CACHE", "WILDLLAMA_H3_SKIP_RGB", "WILDLLAMA_H3_STORY", "WILDLLAMA_H3_WINDOW_PROMPTS", "WILDLLAMA_H3_STEP", "WILDLLAMA_H3_PREVIEW", "WILDLLAMA_WAN_REFERENCE", "WILDLLAMA_WAN_STEP", "WILDLLAMA_WAN_WEIGHT_CACHE", "WILDLLAMA_WAN_ATTENTION", "WILDLLAMA_H3_ATTENTION"} {
		overrides[key] = ""
	}
	// Filter the inherited environment once. Only keys need case folding;
	// values such as PATH can be large and must retain their exact bytes.
	inherited := os.Environ()
	env := inherited[:0]
	for _, entry := range inherited {
		key, _, _ := strings.Cut(entry, "=")
		if _, replaced := overrides[strings.ToUpper(key)]; !replaced {
			env = append(env, entry)
		}
	}
	for key, value := range overrides {
		if value != "" {
			env = append(env, key+"="+value)
		}
	}
	return env
}

// Native events use decimal counters. Stay within the same nine-digit
// bounds as the native progress protocol without allocating regex captures per tile/segment.
func progressCounter(line string) (int, int) {
	for offset := 0; offset < len(line); {
		slash := strings.IndexByte(line[offset:], '/')
		if slash < 0 {
			break
		}
		slash += offset
		offset = slash + 1
		begin, end := slash, slash+1
		for begin > 0 && line[begin-1] >= '0' && line[begin-1] <= '9' {
			begin--
		}
		for end < len(line) && line[end] >= '0' && line[end] <= '9' {
			end++
		}
		if begin == slash || end == slash+1 || slash-begin > 9 || end-slash > 10 {
			continue
		}
		n, _ := strconv.Atoi(line[begin:slash])
		total, _ := strconv.Atoi(line[slash+1 : end])
		return n, total
	}
	return 0, 0
}

var byteRatePattern = regexp.MustCompile(`(?i)(?:^|[^a-z])(?:[kmgt]i?)?b/s\b`)

type progressLog struct {
	checkpointReady chan<- struct{}

	series         *imageSeriesRun
	wan            wanProgress
	mu             sync.Mutex
	pending        []byte
	suffix         uint16
	overlong       bool
	lines          []string
	callback       func(Progress)
	start          time.Time
	pid            int
	peakWorkingSet func() uint64
	peakRSSBytes   uint64
	lastProgress   Progress
	lastEmit       time.Time
	counterPhase   string
	loadPhase      string
	expectedSteps  int
	video          bool
}

const progressLineLimit = 1024

func (p *progressLog) Write(data []byte) (int, error) {
	p.mu.Lock()
	defer p.mu.Unlock()
	// Stdout and stderr can split a bar anywhere, including inside ESC[K.
	// Visit each input byte once. Never treat the tail of an oversized
	// diagnostic as a new progress event or a checkpoint notification.
	for _, b := range data {
		erase := b == 'K' && p.suffix == 0x1b5b
		if b == '\r' || b == '\n' || erase {
			if erase && !p.overlong {
				p.pending = p.pending[:len(p.pending)-2]
			}
			p.finishLine()
			continue
		}
		if len(p.pending) == 0 && (b == ' ' || b == '\t' || b == '\v' || b == '\f') {
			continue
		}
		p.suffix = p.suffix<<8 | uint16(b)
		// The UI and classifier only use the first KiB. Keep two more
		// bytes for an erase sequence split at the truncation boundary.
		if len(p.pending) < progressLineLimit+2 {
			p.pending = append(p.pending, b)
		} else {
			p.overlong = true
		}
	}
	return len(data), nil
}

func (p *progressLog) finishLine() {
	p.suffix, p.overlong = 0, false
	if len(p.pending) > 0 {
		line := bytes.TrimSpace(p.pending)
		p.line(string(line[:min(len(line), progressLineLimit)]))
		p.pending = p.pending[:0]
	}
}
func (p *progressLog) line(line string) {
	line = strings.TrimSpace(line)
	if line == "" {
		return
	}
	if len(line) > progressLineLimit {
		line = line[:progressLineLimit]
	}
	if len(p.lines) == 16 {
		copy(p.lines, p.lines[1:])
		p.lines[15] = line
	} else {
		p.lines = append(p.lines, line)
	}
	if p.series != nil && p.series.notice(line) {
		if len(p.series.plan.Prompts) > 0 && strings.HasPrefix(line, "WILDIMAGE_GROUP ") {
			p.expectedSteps = p.series.plan.Prompts[p.series.first].Steps
		}
		return
	}
	if p.video {
		// Tensor load bars are retained in the diagnostic tail. They cannot
		// advance video stages or sampling, even if the counters coincide.
		if line[0] == '|' && strings.HasSuffix(line, "B/s") {
			return
		}
		lower := strings.ToLower(line)
		if p.checkpointReady != nil && strings.Contains(lower, "wildvideo saved step ") {
			select {
			case p.checkpointReady <- struct{}{}:
			default:
			}
		}
		if update, ok := p.wan.observe(lower, p.expectedSteps); ok {
			update.VideoHostWeights = update.VideoHostWeights || p.wan.hostWeights
			p.emit(update, false)
		}
		return
	}
	lower := strings.ToLower(line)
	imageBatchHeader := strings.Contains(lower, "generating image:")
	samplerSelected := strings.Contains(lower, "sampling using ") || strings.Contains(lower, "sampling(high noise) using ")
	update := Progress{}
	switch {
	case strings.Contains(lower, "conditioning disk cache hit"), strings.Contains(lower, "reusing image series prompt encoding"):
		update.Phase = "conditioning_cache_hit"
		update.Message = "Reusing cached prompt encoding"
	case imageBatchHeader:
		update.Phase = "sampling"
		update.Message = "Generating image"
		update.Total = p.expectedSteps
		if p.series != nil {
			at := strings.Index(lower, "generating image:") + len("generating image:")
			counter, _, _ := strings.Cut(strings.TrimSpace(lower[at:]), "/")
			if n, err := strconv.Atoi(counter); err == nil && n > 0 && n <= p.series.activeCount {
				update.BatchIndex = p.series.first + n
			}
		}
	case samplerSelected:
		// The native request planner prints the sampler before reference
		// encoding. This is not the first diffusion step.
		update.Phase = "preparing"
		update.Message = "Preparing the image sampler"
		p.counterPhase = "preparing"
	case strings.Contains(lower, "loading tensors completed"):
		// Loading is finished, but the next (possibly untiled) GPU graph can
		// run silently for seconds. Resume its real phase immediately.
		update.Phase = p.counterPhase
		if update.Phase == "" {
			update.Phase = "preparing"
		}
	case strings.Contains(lower, "unloading") || strings.Contains(lower, "released inactive weights"):
		update.Phase = "releasing_components"
	case strings.Contains(lower, "loading") || strings.Contains(lower, "load tensors"):
		update.Phase = "loading"
		update.Message = "Loading image model components"
		switch {
		case strings.Contains(lower, "vae") || p.counterPhase == "decoding":
			update.Phase = "loading_vae"
		case strings.Contains(lower, "diffusion"):
			update.Phase = "loading_diffusion"
		case strings.Contains(lower, "text_encoder") || strings.Contains(lower, "loading llm") || strings.Contains(lower, "loading t5"):
			update.Phase = "loading_text_encoder"
		}
		p.loadPhase = update.Phase
	case strings.Contains(lower, "encoding") || strings.Contains(lower, "condition") || strings.Contains(lower, "vae encode") || strings.Contains(lower, "encode_first_stage"):
		update.Phase = "encoding"
		update.Message = "Encoding the prompt and reference images"
	case strings.Contains(lower, "decoding") || strings.Contains(lower, "vae decode") || strings.Contains(lower, "decode_first_stage"):
		update.Phase = "decoding"
		update.Message = "Decoding the image"
	case strings.Contains(lower, "saving") || strings.Contains(lower, "images saved"):
		update.Phase = "saving"
		update.Message = "Saving the image"
	}
	switch update.Phase {
	case "sampling", "encoding", "decoding", "saving":
		p.counterPhase = update.Phase
	}
	if current, total := progressCounter(line); !imageBatchHeader && total > 0 && current <= total {
		// Native tensor transfers and denoising both print unlabelled N/M
		// bars. Byte rates identify transfers; VAE tiles retain their semantic
		// phase even when loading weights interrupted the preceding message.
		if update.Phase == "" {
			if strings.Contains(lower, "b/s") && byteRatePattern.MatchString(line) {
				update.Phase = p.loadPhase
				if update.Phase == "" {
					update.Phase = "loading"
				}
				update.Message = "Loading image model components"
			} else if p.counterPhase == "decoding" {
				update.Phase = "decoding"
				update.Message = "Decoding the image"
			} else if p.counterPhase == "encoding" {
				update.Phase = "encoding"
				update.Message = "Encoding the prompt and reference images"
			} else if p.counterPhase == "saving" {
				update.Phase = "saving"
				update.Message = "Saving the image"
			} else {
				update.Phase = "sampling"
				update.Message = "Generating image"
			}
		}
		update.Current, update.Total = current, total
		if strings.Contains(lower, "tensors from") {
			// "loading 128/238 tensors from ..." selects 128 tensors out
			// of the file's 238; none has been transferred yet.
			update.Current, update.Total = 0, current
		}
	}
	if update.Phase != "" {
		p.emit(update, false)
	}
}
func (p *progressLog) emit(v Progress, force bool) {
	if p.callback == nil {
		return
	}
	if !force && v.BatchIndex == 0 && time.Since(p.lastEmit) < 500*time.Millisecond {
		// Preserve changes within a video step (window, tile, percentage,
		// ETA, placement and retry). Identical events need no process query.
		prev := p.lastProgress
		if v.VideoAttempt > 0 {
			if v == prev {
				return
			}
		} else if v.Phase == prev.Phase && v.Current == prev.Current && v.Total == prev.Total {
			return
		}
	}
	p.lastProgress = v
	p.lastEmit = time.Now()
	v.PID = p.pid
	p.sampleWorkingSet()
	v.PeakRSSBytes = p.peakRSSBytes
	v.ElapsedSeconds = time.Since(p.start).Seconds()
	p.callback(v)
}

func (p *progressLog) sampleWorkingSet() {
	if p.peakWorkingSet != nil {
		p.peakRSSBytes = max(p.peakRSSBytes, p.peakWorkingSet())
	}
}
func (p *progressLog) flush() { p.mu.Lock(); defer p.mu.Unlock(); p.finishLine() }
func (p *progressLog) tail() string {
	p.mu.Lock()
	defer p.mu.Unlock()
	return strings.Join(p.lines, "\n")
}
