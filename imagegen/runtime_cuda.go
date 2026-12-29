package imagegen

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/ollama/ollama/internal/cudaload"
	"golang.org/x/sync/semaphore"
)

type runtimeFile struct {
	Name   string `json:"name"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
}

// The bundled primary and compatibility manifests can both be consulted
// several times per admission. Compare the actual bytes on every read,
// including after a same-size replacement with a restored modification time.
type decodedRuntimeManifest struct {
	data  []byte
	value runtimeManifest
}

var runtimeManifests struct {
	sync.Mutex
	recent [2]decodedRuntimeManifest
	next   int
}

func (m runtimeManifest) clone() runtimeManifest {
	m.Build.Inputs = slices.Clone(m.Build.Inputs)
	m.Files = slices.Clone(m.Files)
	return m
}

func readRuntimeManifest(path string) (runtimeManifest, error) {
	var m runtimeManifest
	f, err := os.Open(path)
	if err != nil {
		return m, err
	}
	defer f.Close()
	const maxSize = 1 << 20
	info, err := f.Stat()
	if err != nil {
		return m, err
	}
	if !info.Mode().IsRegular() || info.Size() <= 0 || info.Size() > maxSize {
		return m, errors.New("invalid image runtime manifest")
	}
	data := make([]byte, info.Size()+1)
	n, err := f.ReadAt(data, 0)
	if err != io.EOF || int64(n) != info.Size() {
		return m, errors.New("image runtime manifest changed or could not be read")
	}
	data = data[:n]
	const cacheLimit = 256 << 10
	if n <= cacheLimit {
		runtimeManifests.Lock()
		for i := range runtimeManifests.recent {
			entry := &runtimeManifests.recent[i]
			if bytes.Equal(data, entry.data) {
				m = entry.value
				runtimeManifests.Unlock()
				return m.clone(), nil
			}
		}
		runtimeManifests.Unlock()
	}
	if json.Unmarshal(bytes.TrimPrefix(data, []byte("\xef\xbb\xbf")), &m) != nil {
		return m, errors.New("invalid image runtime manifest")
	}
	if n <= cacheLimit && len(m.Build.Inputs)+len(m.Files) <= 2048 {
		entry := decodedRuntimeManifest{data, m.clone()}
		runtimeManifests.Lock()
		runtimeManifests.recent[runtimeManifests.next] = entry
		runtimeManifests.next = (runtimeManifests.next + 1) % len(runtimeManifests.recent)
		runtimeManifests.Unlock()
	}
	return m, nil
}

// The first verification can read more than a GiB. Concurrent status and
// queue requests should share the warmed file digest cache.
var verifyImageCUDA = semaphore.NewWeighted(1)

// WithoutCUDADevice distinguishes a completed, empty CUDA inventory from an
// unknown device. Never persist discovery results in the user's profile.
func (c Config) WithoutCUDADevice() Config {
	c.cudaCC = -1
	return c
}

// WithCUDADevice selects an alternate only for a managed runner that cannot use this
// device. Keep the saved path unchanged, including when the card changes.
func (c Config) WithCUDADevice(ctx context.Context, major, minor int) (Config, error) {
	if err := ctx.Err(); err != nil {
		return c, err
	}
	if major < 1 || minor < 0 || minor > 9 {
		return c, nil
	}
	c.cudaCC = major*10 + minor
	dir := filepath.Dir(c.RunnerPath)
	alternate := filepath.Join(dir, "cuda_v12")
	info, err := os.Lstat(alternate)
	if os.IsNotExist(err) {
		return c, nil
	}
	const name = "wildimage-runtime.json"
	main, errMain := readRuntimeManifest(filepath.Join(dir, name))
	if errMain != nil {
		return c, errMain
	}
	if ok, known := cudaload.ArchitectureCompatible(main.Build.CUDAArchitectures, major, minor); ok || !known {
		return c, nil
	}
	if err != nil || !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
		return c, errors.New("invalid private CUDA image directory")
	}
	manifest, err := readRuntimeManifest(filepath.Join(alternate, name))
	if err != nil {
		return c, err
	}
	if !cudaload.HasNativeTarget(manifest.Build.CUDAArchitectures, major, minor) {
		return c, nil // leave CPU admission to the caller
	}
	if !strings.HasPrefix(manifest.Build.CUDAVersion, "12.") || !main.sameSource(manifest) {
		return c, errors.New("alternate CUDA 12 image engine differs from the installed source or patches")
	}
	exe := filepath.Base(c.RunnerPath)
	if err := verifyImageCUDA.Acquire(ctx, 1); err != nil {
		return c, err
	}
	defer verifyImageCUDA.Release(1)
	if err := manifest.checkCUDAFiles(ctx, alternate, exe); err != nil {
		return c, err
	}
	c.RunnerPath = filepath.Join(alternate, exe)
	return c, nil
}

func (m runtimeManifest) sameSource(other runtimeManifest) bool {
	if m.Revision == "" || m.Revision != other.Revision ||
		m.Build.SourceRevision == "" || m.Build.SourceRevision != other.Build.SourceRevision ||
		m.Build.GGMLRevision == "" || m.Build.GGMLRevision != other.Build.GGMLRevision {
		return false
	}
	// Toolchain and optional SDPA packaging scripts can legitimately differ.
	native := func(files []runtimeFile) map[string]string {
		result := make(map[string]string)
		for _, f := range files {
			if strings.HasPrefix(f.Name, "third_party/wildimage/") {
				if _, dup := result[f.Name]; dup || len(f.SHA256) != 64 {
					return nil
				}
				result[f.Name] = f.SHA256
			}
		}
		return result
	}
	a := native(m.Build.Inputs)
	return len(a) > 0 && maps.Equal(a, native(other.Build.Inputs))
}

// A sibling engine must be self-contained. Never resolve a missing DLL from
// the primary installation. File identities cache hashes across status polls.
func (m runtimeManifest) checkCUDAFiles(ctx context.Context, dir, exe string) error {
	binaries := make(map[string]bool)
	for _, f := range m.Files {
		if err := ctx.Err(); err != nil {
			return err
		}
		name := strings.ToLower(f.Name)
		if !strings.HasSuffix(name, ".dll") && !strings.EqualFold(name, exe) {
			continue
		}
		if name != filepath.Base(name) || !filepath.IsLocal(name) || binaries[name] || f.Size <= 0 {
			return errors.New("invalid isolated CUDA image file list")
		}
		path := filepath.Join(dir, f.Name)
		info, err := os.Lstat(path)
		if err != nil || !info.Mode().IsRegular() || info.Size() != f.Size {
			return fmt.Errorf("missing or changed CUDA image file: %s", f.Name)
		}
		hash, err := conditioningFileIdentity(ctx, path, true)
		if err != nil {
			return err
		}
		if !strings.EqualFold(hash, f.SHA256) {
			return fmt.Errorf("CUDA image file SHA256 mismatch: %s", f.Name)
		}
		binaries[name] = true
	}
	for _, name := range []string{strings.ToLower(exe), "stable-diffusion.dll", "ggml-base.dll", "ggml.dll", "ggml-cuda.dll", "cublas64_12.dll", "cublaslt64_12.dll", "cudart64_12.dll"} {
		if !binaries[name] {
			return fmt.Errorf("incomplete CUDA 12 image runtime: %s", name)
		}
	}
	return nil
}

type runtimeManifest struct {
	Revision string `json:"revision"`
	Build    struct {
		SourceRevision    string        `json:"source_revision"`
		GGMLRevision      string        `json:"ggml_revision"`
		CUDAVersion       string        `json:"cuda_version"`
		Inputs            []runtimeFile `json:"inputs"`
		CUDAArchitectures string        `json:"cuda_architectures"`
	} `json:"build"`
	Features struct {
		SageUnavailable         bool `json:"sage_attention_unavailable"`
		QwenStreamSeries        bool `json:"qwen_stream_series"`
		QwenReferenceGroups     bool `json:"qwen_reference_groups"`
		ImageSeries             bool `json:"image_series"`
		ImagePromptSeries       bool `json:"image_prompt_series"`
		ConditioningCache       bool `json:"conditioning_cache"`
		MiniMaxVideoHistory     bool `json:"minimax_video_history"`
		MiniMaxWindowCache      bool `json:"minimax_window_cache"`
		MiniMaxHistoryTrim      bool `json:"minimax_history_trim"`
		MiniMaxHistoryCache     bool `json:"minimax_history_cache"`
		MiniMaxHistoryResume    bool `json:"minimax_history_resume"`
		MiniMaxVideoWindows     bool `json:"minimax_video_windows"`
		MiniMaxLiveProjection   bool `json:"minimax_live_projection"`
		MiniMaxNormalProjection bool `json:"minimax_normal_projection"`
		MiniMaxWindowPrompts    bool `json:"minimax_window_prompts,omitempty"`
		MiniMaxVideoStaging     bool `json:"minimax_video_staging"`
		MiniMaxVideoFlash4      bool `json:"minimax_video_flash4"`
		MiniMaxVideoCuDNN       bool `json:"minimax_video_cudnn"`
		RAMBudget               bool `json:"ram_budget"`
		MOSSEdit                bool `json:"moss_edit"`
		WanExtendedUMT5         bool `json:"wan_extended_umt5"`
		WanVideoStaging         bool `json:"wan_video_staging"`
		WanSageFP8              bool `json:"wan_diffusion_sage_fp8"`
		InpaintCrop             bool `json:"inpaint_crop"`
	} `json:"features"`
	Files []runtimeFile `json:"files"`
}
