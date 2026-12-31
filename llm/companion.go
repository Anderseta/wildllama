package llm

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/cudaload"
	"github.com/ollama/ollama/internal/filesnapshot"
	"github.com/ollama/ollama/ml"
)

// CompanionDevices lets the scheduler plan for the actual engine before
// evicting anything. A companion carries its own GGML plugin, so discovering a
// working CUDA backend for the primary server doesn't prove it can use the GPU.
func CompanionDevices(arch string, gpus []ml.DeviceInfo, opts api.Options) ([]ml.DeviceInfo, error) {
	if runtime.GOOS != "windows" || nativeEngineDirectory(arch) == "" {
		if CPUOnlyRequested(opts) {
			return nil, nil
		}
		return gpus, nil
	}
	choice, err := selectCompanion(arch, gpus, opts)
	return choice.gpus, err
}

type companionChoice struct {
	exe        string
	runtimeDir string
	gpus       []ml.DeviceInfo
}

func (choice companionChoice) launchOptions(opts api.Options) api.Options {
	if len(choice.gpus) == 0 {
		opts.NumGPU, opts.MainGPU = 0, nil
	}
	return opts
}

func (launch llamaServerLaunchConfig) setBackendEnvironment(env map[string]string) {
	// The native parser reads its environment before the CLI. Some settings
	// append to the argument list, and a disabled sidecar has no CLI argument
	// to override an inherited file. Only load the inputs planned for this job.
	for _, key := range []string{
		"LLAMA_ARG_MODEL", "LLAMA_ARG_MODEL_URL", "LLAMA_ARG_SHARD", "LLAMA_ARG_HF_REPO", "LLAMA_ARG_HF_FILE",
		"LLAMA_ARG_MMPROJ", "LLAMA_ARG_MMPROJ_URL",
		"LLAMA_ARG_SPEC_DRAFT_MODEL", "LLAMA_ARG_SPEC_DRAFT_HF_REPO", "LLAMA_ARG_SPEC_TYPE",
		"LLAMA_ARG_DRAFT_MIN", "LLAMA_ARG_DRAFT_MAX", // removed by the native parser
	} {
		env[key] = ""
	}
	// The GGML ABI belongs to the selected engine, even when the primary
	// CUDA runtime directory supplies cuBLAS and cudart.
	if nativeEngineDirectory(launch.modelArch) != "" || launch.opts.NumGPU == 0 {
		env["GGML_BACKEND_PATH"] = ""
	}
	if launch.opts.NumGPU == 0 {
		env["CUDA_VISIBLE_DEVICES"] = "-1"
		env["LLAMA_ARG_N_GPU_LAYERS"] = ""
		env["LLAMA_ARG_N_GPU_LAYERS_DRAFT"] = "0"
		// A CPU-only launch has no GPU expert cache. Keep the independent
		// host weight limit and the CPU expert placement.
		env["LLAMA_ARG_MOE_CACHE_FIT"] = ""
		env["LLAMA_ARG_MOE_CACHE_MIB"] = ""
	}
}

func selectCompanion(arch string, gpus []ml.DeviceInfo, opts api.Options) (companionChoice, error) {
	cfg, err := api.ResolveGPUExecution(opts)
	if err != nil {
		return companionChoice{}, err
	}
	if cfg.Exclusive || cfg.VRAMLimitMiB > 0 || cfg.Diagnostics {
		return companionChoice{}, fmt.Errorf("%s cannot enforce gpu_exclusive, gpu_vram_limit_mib or gpu_diagnostics; these require the primary engine", arch)
	}
	exe, err := (llamaServerLaunchConfig{modelArch: arch}).nativeExecutable()
	if err != nil {
		return companionChoice{}, err
	}
	return chooseCompanion(exe, arch, gpus, opts)
}

type companionReceipt struct {
	Release       string            `json:"release"`
	Revision      string            `json:"revision"`
	PatchSHA256   string            `json:"patch_sha256"`
	ArchiveSHA256 string            `json:"archive_sha256"`
	Architectures string            `json:"cuda_architectures"`
	CUDAMajor     int               `json:"cuda_major"`
	Files         map[string]string `json:"files"`
}

// The prebuilt Inkling receipt identifies a release archive, while a local
// CUDA 12 build identifies its unmodified source commit. Only pair this tag.
const (
	inklingRelease        = "b12728"
	inklingArchiveSHA256  = "dc4a26a3b6c8b5c8a5437963e3dd7edd0a6ac4d1e585306291f5bb4d8ee235cd"
	inklingSourceRevision = "ea722948146befb23c9529c1ec7f59fb2f34911f"
)

func readCompanionReceipt(dir string) (companionReceipt, error) {
	var receipt companionReceipt
	f, err := os.Open(filepath.Join(dir, "engine.json"))
	if err != nil {
		return receipt, err
	}
	defer f.Close()
	const maxReceipt = 64 << 10
	data, err := io.ReadAll(io.LimitReader(f, maxReceipt+1))
	if err != nil || len(data) > maxReceipt {
		return receipt, fmt.Errorf("cannot read companion build metadata in %s", dir)
	}
	// Windows PowerShell can emit a UTF-8 BOM.
	err = json.Unmarshal(bytes.TrimPrefix(data, []byte("\xef\xbb\xbf")), &receipt)
	return receipt, err
}

func (r companionReceipt) supports(gpus []ml.DeviceInfo, exact bool) bool {
	for _, gpu := range gpus {
		if !strings.EqualFold(gpu.Library, "CUDA") {
			if exact || r.CUDAMajor > 0 || r.Architectures != "" {
				return false
			}
			continue
		}
		if r.CUDAMajor >= 13 && gpu.ComputeMajor > 0 && gpu.ComputeMajor*10+gpu.ComputeMinor < 75 {
			return false
		}
		supported, known := cudaload.ArchitectureCompatible(r.Architectures, gpu.ComputeMajor, gpu.ComputeMinor)
		if !supported && (known || exact) {
			return false
		}
		if !exact {
			continue
		}
		// A separate CUDA 12 package must list the actual device target.
		// A possible PTX upgrade from an older target isn't sufficient.
		if !cudaload.HasNativeTarget(r.Architectures, gpu.ComputeMajor, gpu.ComputeMinor) {
			return false
		}
	}
	return true
}

func chooseCompanion(exe, arch string, gpus []ml.DeviceInfo, opts api.Options) (companionChoice, error) {
	cpu := companionChoice{exe: exe}
	layers := gpuNativeEnvironment(opts, "LLAMA_ARG_N_GPU_LAYERS")
	if CPUOnlyRequested(opts) {
		return cpu, nil
	}
	dir := filepath.Dir(exe)
	if len(gpus) > 0 {
		base, err := readCompanionReceipt(dir)
		if err != nil && !os.IsNotExist(err) {
			return companionChoice{}, fmt.Errorf("read %s engine.json: %w", arch, err)
		}
		if arch == inkling2Architecture && base.ArchiveSHA256 == inklingArchiveSHA256 {
			// The pinned 13.5 archive has PTX starting at SM 7.5.
			base.CUDAMajor = 13
		}
		if base.supports(gpus, false) {
			return companionChoice{exe: exe, runtimeDir: companionRuntimeDir(dir, base.CUDAMajor), gpus: gpus}, nil
		}
		if variant, ok := cuda12Companion(dir, arch, base, gpus); ok {
			return variant, nil
		}
	}
	if opts.NumGPU > 0 || opts.MainGPU != nil || (layers != "" && layers != "-1" && layers != "auto") {
		return companionChoice{}, fmt.Errorf("%s has no compatible engine for the requested GPU; install a matching companion build or set num_gpu=0", arch)
	}
	if len(gpus) > 0 {
		slog.Warn("no compatible companion CUDA build, using CPU", "architecture", arch, "compute", gpus[0].Compute())
	}
	return cpu, nil
}

// The alternate is an entire build of the same pinned source. Never pass a
// primary ggml-cuda.dll to a companion, or mix the two companions' DLLs.
func cuda12Companion(dir, arch string, base companionReceipt, gpus []ml.DeviceInfo) (companionChoice, bool) {
	var none companionChoice
	private := filepath.Join(dir, "cuda_v12")
	if info, err := os.Lstat(private); err != nil || !info.IsDir() {
		return none, false
	}
	alt, err := readCompanionReceipt(private)
	if err != nil || alt.CUDAMajor != 12 || !alt.supports(gpus, true) ||
		base.Release == "" || alt.Release != base.Release || alt.PatchSHA256 != base.PatchSHA256 {
		return none, false
	}
	validDigest := func(value string, size int) bool {
		raw, err := hex.DecodeString(value)
		return err == nil && len(raw) == size
	}
	required := []string{"llama-server.exe", "llama-server-impl.dll", "llama-common.dll", "llama.dll", "mtmd.dll",
		"ggml.dll", "ggml-base.dll", "ggml-cpu.dll", "ggml-cuda.dll"}
	if arch == inkling2Architecture {
		if base.Release != inklingRelease || base.ArchiveSHA256 != inklingArchiveSHA256 || base.PatchSHA256 != "" ||
			(base.Revision != "" && base.Revision != inklingSourceRevision) || alt.Revision != inklingSourceRevision {
			return none, false
		}
	} else {
		if alt.Revision != base.Revision || !validDigest(base.Revision, 20) || !validDigest(base.PatchSHA256, 32) {
			return none, false
		}
		required = append(required, "mistralai-NemoChonk.jinja")
	}
	for _, name := range required {
		if !validDigest(alt.Files[name], 32) || !companionFileMatches(filepath.Join(private, name), alt.Files[name]) {
			return none, false
		}
	}
	runtimeDir := companionRuntimeDir(dir, alt.CUDAMajor)
	if runtimeDir == "" {
		return none, false
	}
	return companionChoice{exe: filepath.Join(private, "llama-server.exe"), runtimeDir: runtimeDir, gpus: gpus}, true
}

func companionRuntimeDir(dir string, major int) string {
	if major <= 0 {
		return ""
	}
	version := strconv.Itoa(major)
	runtimeDir := filepath.Join(filepath.Dir(dir), "cuda_v"+version)
	for _, stem := range []string{"cudart64_", "cublas64_", "cublasLt64_"} {
		if info, err := os.Lstat(filepath.Join(runtimeDir, stem+version+".dll")); err != nil || !info.Mode().IsRegular() || info.Size() == 0 {
			return ""
		}
	}
	return runtimeDir
}

// The CUDA plugin can be large. Check the staged hashes once per file
// identity, and revalidate replacement DLLs even if timestamps are preserved.
type companionFile struct {
	info   os.FileInfo
	digest string
}

var companionFiles = struct {
	sync.Mutex
	verified map[string]companionFile
}{verified: make(map[string]companionFile)}

func companionFileMatches(path, digest string) bool {
	companionFiles.Lock()
	defer companionFiles.Unlock()
	info, err := os.Lstat(path)
	if err != nil || !info.Mode().IsRegular() || info.Size() == 0 {
		return false
	}
	if prior, ok := companionFiles.verified[path]; ok && prior.digest == digest && filesnapshot.Same(prior.info, info) {
		return true
	}
	f, err := os.Open(path)
	if err != nil {
		return false
	}
	defer f.Close()
	opened, err := f.Stat()
	if err != nil || !filesnapshot.Same(info, opened) {
		return false
	}
	hash := sha256.New()
	if n, err := io.Copy(hash, f); err != nil || n != info.Size() || !strings.EqualFold(hex.EncodeToString(hash.Sum(nil)), digest) {
		return false
	}
	current, err := os.Lstat(path)
	if err != nil || !filesnapshot.Same(opened, current) {
		return false
	}
	if len(companionFiles.verified) >= 32 {
		clear(companionFiles.verified)
	}
	companionFiles.verified[path] = companionFile{opened, digest}
	return true
}
