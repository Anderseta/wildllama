package llm

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/ml"
)

func writeCompanionReceipt(t *testing.T, dir string, receipt companionReceipt) {
	t.Helper()
	data, err := json.Marshal(receipt)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "engine.json"), append([]byte("\xef\xbb\xbf"), data...), 0600); err != nil {
		t.Fatal(err)
	}
}

// Only small inert files are used. Neither server nor CUDA is executed.
func companionFixture(t *testing.T) (string, companionReceipt, []ml.DeviceInfo, api.Options) {
	t.Helper()
	for _, key := range []string{"LLAMA_ARG_N_GPU_LAYERS", "LLAMA_ARG_GPU_EXCLUSIVE", "OLLAMA_GPU_EXCLUSIVE",
		"LLAMA_ARG_GPU_DIAGNOSTICS", "OLLAMA_GPU_DIAGNOSTICS", "LLAMA_ARG_GPU_VRAM_LIMIT_MIB", "OLLAMA_GPU_VRAM_LIMIT_MIB"} {
		t.Setenv(key, "")
	}
	root := t.TempDir()
	base := filepath.Join(root, "nemochonk")
	alt := filepath.Join(base, "cuda_v12")
	deps := filepath.Join(root, "cuda_v12")
	for _, dir := range []string{base, alt, deps, filepath.Join(root, "cuda_v13"), filepath.Join(root, "inkling2")} {
		if err := os.Mkdir(dir, 0700); err != nil {
			t.Fatal(err)
		}
	}
	write := func(dir, name, content string) string {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0600); err != nil {
			t.Fatal(err)
		}
		return fmt.Sprintf("%x", sha256.Sum256([]byte(content)))
	}
	write(root, "llama-server.exe", "primary")
	write(filepath.Join(root, "inkling2"), "llama-server.exe", "inkling")
	for _, name := range []string{"cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll", "ggml-cuda.dll"} {
		write(deps, name, "runtime12-"+name)
	}
	for _, name := range []string{"cudart64_13.dll", "cublas64_13.dll", "cublasLt64_13.dll"} {
		write(filepath.Join(root, "cuda_v13"), name, "runtime13-"+name)
	}
	receipt := companionReceipt{Release: "b13558", Revision: strings.Repeat("a", 40), PatchSHA256: strings.Repeat("d", 64), Architectures: "120a"}
	for _, dir := range []string{base, alt} {
		receipt.Files = map[string]string{}
		if dir == alt {
			receipt.Architectures, receipt.CUDAMajor = "61", 12
		}
		for _, name := range []string{"llama-server.exe", "llama-server-impl.dll", "llama-common.dll", "llama.dll", "mtmd.dll",
			"ggml.dll", "ggml-base.dll", "ggml-cpu.dll", "ggml-cuda.dll"} {
			receipt.Files[name] = write(dir, name, filepath.Base(dir)+"-"+name)
		}
		receipt.Files["mistralai-NemoChonk.jinja"] = write(dir, "mistralai-NemoChonk.jinja", nemoChonkTemplate)
		writeCompanionReceipt(t, dir, receipt)
	}
	gpus := []ml.DeviceInfo{{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, ComputeMajor: 6, ComputeMinor: 1,
		TotalMemory: 8 << 30, FreeMemory: 7 << 30, LibraryPath: []string{root, deps}}}
	return root, receipt, gpus, api.DefaultOptions()
}

func TestCompanionSelectsPrivateCUDA12Build(t *testing.T) {
	root, receipt, devices, opts := companionFixture(t)
	base := filepath.Join(root, "nemochonk")
	exe := filepath.Join(base, "llama-server.exe")
	for _, arch := range []string{NemoChonkArchitecture, MuseGlimmerArchitecture} {
		if arch == MuseGlimmerArchitecture {
			receipt.Architectures = "75; 61-real"
			writeCompanionReceipt(t, filepath.Join(base, "cuda_v12"), receipt)
		}
		choice, err := chooseCompanion(exe, arch, devices, opts)
		if err != nil || choice.exe != filepath.Join(base, "cuda_v12", "llama-server.exe") ||
			choice.runtimeDir != filepath.Join(root, "cuda_v12") || !reflect.DeepEqual(choice.gpus, devices) {
			t.Fatalf("%s chose %+v, %v", arch, choice, err)
		}
		launch := llamaServerLaunchConfig{modelArch: arch, opts: opts, companionExe: choice.exe}
		selected, err := launch.nativeExecutable()
		if err != nil || selected != choice.exe {
			t.Fatalf("private executable lost: %q, %v", selected, err)
		}
		if _, err := launch.appendNemoChonkArgs(nil, selected); err != nil {
			t.Fatal(err)
		}
		env := map[string]string{}
		launch.setBackendEnvironment(env)
		t.Setenv("GGML_BACKEND_PATH", filepath.Join(root, "cuda_v13", "ggml-cuda.dll"))
		path := llamaServerLibraryPathEnv()
		t.Setenv(path, filepath.Join(root, "cuda_v13"))
		cmd := &exec.Cmd{}
		SetupLlamaServerCommandEnv(cmd, selected, []string{choice.runtimeDir}, env)
		found := false
		for _, entry := range cmd.Env {
			name, value, _ := strings.Cut(entry, "=")
			if strings.EqualFold(name, "GGML_BACKEND_PATH") {
				t.Fatal("companion inherited an incompatible primary plugin")
			}
			if strings.EqualFold(name, path) {
				found = true
				dirs := filepath.SplitList(value)
				if len(dirs) < 2 || dirs[0] != filepath.Dir(selected) || dirs[1] != choice.runtimeDir {
					t.Fatalf("incorrect runtime precedence: %v", dirs)
				}
			}
		}
		if !found {
			t.Fatal("missing runtime path")
		}
	}
	devices[0].ComputeMajor, devices[0].ComputeMinor = 12, 0
	choice, err := chooseCompanion(exe, NemoChonkArchitecture, devices, opts)
	if err != nil || choice.exe != exe || !reflect.DeepEqual(choice.gpus, devices) {
		t.Fatalf("compatible default engine was replaced: %+v, %v", choice, err)
	}
}

func TestCompanionMatchesDefaultArchitecture(t *testing.T) {
	root, _, devices, opts := companionFixture(t)
	dir := filepath.Join(root, "nemochonk")
	exe := filepath.Join(dir, "llama-server.exe")
	base, err := readCompanionReceipt(dir)
	if err != nil {
		t.Fatal(err)
	}
	devices[0].ComputeMajor, devices[0].ComputeMinor = 8, 6
	base.CUDAMajor = 13
	for _, target := range []string{"75-virtual", "80-real", "86", "86-real; 120a"} {
		base.Architectures = target
		writeCompanionReceipt(t, dir, base)
		choice, err := chooseCompanion(exe, NemoChonkArchitecture, devices, opts)
		if err != nil || choice.exe != exe || choice.runtimeDir != filepath.Join(root, "cuda_v13") || !reflect.DeepEqual(choice.gpus, devices) {
			t.Errorf("compatible default %q bypassed or wrong runtime: %+v, %v", target, choice, err)
		}
	}
	devices[0].Library = "Vulkan"
	if choice, err := chooseCompanion(exe, NemoChonkArchitecture, devices, opts); err != nil || len(choice.gpus) != 0 {
		t.Fatalf("Windows CUDA companion selected a Vulkan device: %+v, %v", choice, err)
	}
}

func TestCompanionRejectsMismatchedPrivateBuilds(t *testing.T) {
	for _, test := range []string{"release", "revision", "patch", "wrong CUDA", "unlisted architecture", "partial match",
		"missing hash", "missing DLL", "wrong DLL", "missing runtime", "missing metadata", "mixed devices", "PTX only match", "unknown architecture"} {
		t.Run(test, func(t *testing.T) {
			root, receipt, devices, opts := companionFixture(t)
			dir := filepath.Join(root, "nemochonk")
			alt := filepath.Join(dir, "cuda_v12")
			switch test {
			case "release":
				receipt.Release += "-other"
			case "revision":
				receipt.Revision = strings.Repeat("e", 40)
			case "patch":
				receipt.PatchSHA256 = strings.Repeat("b", 64)
			case "wrong CUDA":
				receipt.CUDAMajor = 13
			case "unlisted architecture":
				receipt.Architectures = "75;86;120a"
			case "partial match":
				receipt.Architectures = "610"
			case "PTX only match":
				devices[0].ComputeMajor, devices[0].ComputeMinor = 8, 6
			case "unknown architecture":
				receipt.Architectures = "native"
			case "missing hash":
				delete(receipt.Files, "ggml-cuda.dll")
			case "missing DLL":
				if err := os.Remove(filepath.Join(alt, "ggml-base.dll")); err != nil {
					t.Fatal(err)
				}
			case "wrong DLL":
				if err := os.WriteFile(filepath.Join(alt, "ggml-cuda.dll"), []byte("different build"), 0600); err != nil {
					t.Fatal(err)
				}
			case "missing runtime":
				if err := os.Remove(filepath.Join(root, "cuda_v12", "cublas64_12.dll")); err != nil {
					t.Fatal(err)
				}
			case "mixed devices":
				devices = append(devices, ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "CUDA"}, ComputeMajor: 12})
			}
			writeCompanionReceipt(t, alt, receipt)
			if test == "missing metadata" {
				if err := os.Remove(filepath.Join(alt, "engine.json")); err != nil {
					t.Fatal(err)
				}
			}
			exe := filepath.Join(dir, "llama-server.exe")
			choice, err := chooseCompanion(exe, MuseGlimmerArchitecture, devices, opts)
			if err != nil || len(choice.gpus) != 0 || choice.exe != exe || choice.runtimeDir != "" {
				t.Fatalf("unsafe private build selected: %+v, %v", choice, err)
			}
			opts.NumGPU = 1
			if _, err := chooseCompanion(exe, MuseGlimmerArchitecture, devices, opts); err == nil {
				t.Fatal("forced GPU request silently ran on the CPU")
			}
		})
	}
}

func TestCompanionInklingArchiveAndPrivateSourceMustMatch(t *testing.T) {
	root, receipt, devices, opts := companionFixture(t)
	base := filepath.Join(root, "inkling2")
	exe := filepath.Join(base, "llama-server.exe")
	alt := filepath.Join(base, "cuda_v12")
	if err := os.Rename(filepath.Join(root, "nemochonk", "cuda_v12"), alt); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(filepath.Join(alt, "mistralai-NemoChonk.jinja")); err != nil {
		t.Fatal(err)
	}
	delete(receipt.Files, "mistralai-NemoChonk.jinja")
	main := companionReceipt{Release: inklingRelease, ArchiveSHA256: inklingArchiveSHA256}
	receipt.Release, receipt.Revision, receipt.PatchSHA256 = inklingRelease, inklingSourceRevision, ""
	for _, name := range []string{"valid", "newer card", "source changed", "modified", "wrong release", "missing plugin"} {
		t.Run(name, func(t *testing.T) {
			a, b, gpu := main, receipt, devices[0]
			switch name {
			case "newer card":
				gpu.ComputeMajor, gpu.ComputeMinor = 12, 0
			case "source changed":
				b.Revision = strings.Repeat("0", 40)
			case "modified":
				a.PatchSHA256, b.PatchSHA256 = strings.Repeat("b", 64), strings.Repeat("b", 64)
			case "wrong release":
				a.Release, b.Release = "other", "other"
			case "missing plugin":
				if err := os.Remove(filepath.Join(alt, "ggml-cuda.dll")); err != nil {
					t.Fatal(err)
				}
			}
			writeCompanionReceipt(t, base, a)
			writeCompanionReceipt(t, alt, b)
			got, err := chooseCompanion(exe, inkling2Architecture, []ml.DeviceInfo{gpu}, opts)
			want := exe
			if name == "valid" {
				want = filepath.Join(alt, "llama-server.exe")
			}
			if err != nil || got.exe != want || (len(got.gpus) > 0) != (name == "valid" || name == "newer card") {
				t.Fatalf("unexpected Inkling placement: %+v, %v", got, err)
			}
		})
	}
}

func TestCompanionDevicesBeforeScheduling(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("Windows companion layout")
	}
	root, _, devices, opts := companionFixture(t)
	prior := ml.LibOllamaPath
	ml.LibOllamaPath = root
	t.Cleanup(func() { ml.LibOllamaPath = prior })
	writeCompanionReceipt(t, filepath.Join(root, "inkling2"), companionReceipt{
		Release: "b12728", ArchiveSHA256: "dc4a26a3b6c8b5c8a5437963e3dd7edd0a6ac4d1e585306291f5bb4d8ee235cd",
	})
	for _, arch := range []string{NemoChonkArchitecture, MuseGlimmerArchitecture, "qwen35"} {
		if got, err := CompanionDevices(arch, devices, opts); err != nil || !reflect.DeepEqual(got, devices) {
			t.Fatalf("%s device list changed: %+v, %v", arch, got, err)
		}
	}
	if got, err := CompanionDevices(inkling2Architecture, devices, opts); err != nil || len(got) != 0 {
		t.Fatalf("pinned Inkling build selected for Pascal: %+v, %v", got, err)
	}
	for _, arch := range []string{NemoChonkArchitecture, MuseGlimmerArchitecture, inkling2Architecture} {
		if got, err := CompanionDevices(arch, nil, opts); err != nil || len(got) != 0 {
			t.Fatalf("%s auto on CPU: %+v, %v", arch, got, err)
		}
		limited := opts
		limited.RunnerEnv = map[string]string{"LLAMA_ARG_GPU_VRAM_LIMIT_MIB": "4096"}
		if _, err := CompanionDevices(arch, nil, limited); err == nil || !strings.Contains(err.Error(), "gpu_vram_limit_mib") {
			t.Fatalf("%s ignored a GPU limit: %v", arch, err)
		}
	}
}

func TestCompanionRespectsExplicitDeviceChoice(t *testing.T) {
	root, _, devices, opts := companionFixture(t)
	exe := filepath.Join(root, "nemochonk", "llama-server.exe")
	main := 0
	opts.MainGPU = &main
	if _, err := chooseCompanion(exe, NemoChonkArchitecture, nil, opts); err == nil {
		t.Fatal("a pinned GPU was silently ignored")
	}
	opts.MainGPU = nil
	opts.RunnerEnv = map[string]string{"LLAMA_ARG_N_GPU_LAYERS": "all"}
	if _, err := chooseCompanion(exe, NemoChonkArchitecture, nil, opts); err == nil {
		t.Fatal("a forced native offload was silently ignored")
	}
	opts.NumGPU = 0
	if choice, err := chooseCompanion(exe, NemoChonkArchitecture, devices, opts); err != nil || len(choice.gpus) != 0 {
		t.Fatalf("explicit CPU setting lost to profile: %+v, %v", choice, err)
	}
	opts.NumGPU = -1
	opts.RunnerEnv["LLAMA_ARG_N_GPU_LAYERS"] = "0"
	if choice, err := chooseCompanion(exe, NemoChonkArchitecture, devices, opts); err != nil || len(choice.gpus) != 0 {
		t.Fatalf("profile CPU setting lost to automatic placement: %+v, %v", choice, err)
	}
}

func TestCompanionCPUProfilePreservesHostBudget(t *testing.T) {
	root, _, _, opts := companionFixture(t)
	t.Setenv("LLAMA_ARG_N_GPU_LAYERS_DRAFT", "all")
	t.Setenv("GGML_BACKEND_PATH", filepath.Join(root, "cuda_v13", "ggml-cuda.dll"))
	opts.NumCtx = 32768
	opts.RunnerEnv = map[string]string{"LLAMA_ARG_N_GPU_LAYERS": "auto", "LLAMA_ARG_MOE_CACHE_MIB": "auto",
		"LLAMA_ARG_FIT_TARGET": "512", "LLAMA_ARG_CPU_MOE": "1", "WILDLLAMA_NEMO_THREADS": "6"}
	exe := filepath.Join(root, "nemochonk", "llama-server.exe")
	choice, err := chooseCompanion(exe, NemoChonkArchitecture, nil, opts)
	if err != nil || choice.exe != exe || len(choice.gpus) != 0 {
		t.Fatalf("missing CUDA device failed to select CPU: %+v, %v", choice, err)
	}
	launch := llamaServerLaunchConfig{modelArch: NemoChonkArchitecture, opts: choice.launchOptions(opts),
		projectors: []string{"projector"}, draftType: draftTypeMTP, config: LlamaServerConfig{DraftModelPath: "draft"}}
	if launch.opts.NumGPU != 0 || launch.opts.NumCtx != 32768 || opts.NumGPU != -1 {
		t.Fatal("CPU selection modified the input profile or the requested context")
	}
	env := cloneStringMap(launch.opts.RunnerEnv)
	launch.setNemoChonkEnvironment(env, []string{"--moe-ram-limit-mib", "40960"})
	launch.setBackendEnvironment(env)
	command := &exec.Cmd{}
	SetupLlamaServerCommandEnv(command, choice.exe, nil, env)
	got := map[string]string{}
	for _, entry := range command.Env {
		key, value, _ := strings.Cut(entry, "=")
		got[strings.ToUpper(key)] = value
	}
	for key, value := range map[string]string{"CUDA_VISIBLE_DEVICES": "-1", "LLAMA_ARG_N_GPU_LAYERS_DRAFT": "0",
		"WILDLLAMA_NEMO_HOST_WEIGHT_MIB": "40960", "LLAMA_ARG_FIT_TARGET": "512", "LLAMA_ARG_THREADS": "6"} {
		if got[key] != value {
			t.Errorf("CPU launch %s=%q, want %q", key, got[key], value)
		}
	}
	for _, key := range []string{"GGML_BACKEND_PATH", "LLAMA_ARG_N_GPU_LAYERS", "LLAMA_ARG_MOE_CACHE_MIB", "LLAMA_ARG_MOE_CACHE_FIT"} {
		if _, exists := got[key]; exists {
			t.Errorf("CPU launch inherited %s", key)
		}
	}
	if disabled, _ := launch.mmprojOffloadDisabled(); !disabled {
		t.Fatal("CPU launch retained GPU projector")
	}
}

func TestPrimaryCPUPlacementMatchesNativeLayerCount(t *testing.T) {
	_, _, devices, opts := companionFixture(t)
	t.Setenv("LLAMA_ARG_N_GPU_LAYERS", "0")
	for _, tc := range []struct {
		name, raw string
		numGPU    int
		cpu       bool
	}{
		{"inherited zero", "inherit", -1, true},
		{"profile zero", "0", -1, true},
		{"padded zero", "000", -1, true},
		{"profile cleared", "", -1, false},
		{"partial", "3", -1, false},
		{"all", "all", -1, false},
		{"automatic", "auto", -1, false},
		{"explicit CPU", "all", 0, true},
		{"explicit GPU", "0", 4, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			local := opts
			local.NumGPU = tc.numGPU
			if tc.raw != "inherit" {
				local.RunnerEnv = map[string]string{"LLAMA_ARG_N_GPU_LAYERS": tc.raw}
			}
			got, err := CompanionDevices("qwen4exp", devices, local)
			if err != nil || (len(got) == 0) != tc.cpu {
				t.Fatalf("devices=%v error=%v, want CPU=%t", got, err, tc.cpu)
			}
			limit := 4096
			local.GPUVRAMLimitMiB = &limit
			if err := ValidateGPUExecution(local, devices, 12); (err != nil) != tc.cpu {
				t.Fatalf("unexpected managed VRAM policy, error=%v", err)
			}
		})
	}
}

func TestModelLaunchOwnsNativeInputs(t *testing.T) {
	stale := []string{
		"LLAMA_ARG_MODEL", "LLAMA_ARG_MODEL_URL", "LLAMA_ARG_HF_REPO", "LLAMA_ARG_HF_FILE", "LLAMA_ARG_SHARD",
		"LLAMA_ARG_MMPROJ", "LLAMA_ARG_MMPROJ_URL", "LLAMA_ARG_SPEC_TYPE", "LLAMA_ARG_SPEC_DRAFT_MODEL",
		"LLAMA_ARG_SPEC_DRAFT_HF_REPO", "LLAMA_ARG_DRAFT_MAX", "LLAMA_ARG_DRAFT_MIN",
	}
	for _, key := range stale {
		t.Setenv(key, "unrelated")
	}
	t.Setenv("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K", "q8_0")
	t.Setenv("LLAMA_ARG_N_GPU_LAYERS_DRAFT", "all")
	for _, arch := range []string{"qwen4exp", "llama", inkling2Architecture, NemoChonkArchitecture} {
		for _, gpu := range []int{-1, 0} {
			opts := api.DefaultOptions()
			opts.NumGPU = gpu
			env := map[string]string{"LLAMA_ARG_CPU_MOE": "1", "LLAMA_ARG_MOE_CACHE_MIB": "128", "LLAMA_ARG_FIT_TARGET": "512"}
			launch := llamaServerLaunchConfig{modelArch: arch, opts: opts}
			launch.setBackendEnvironment(env)
			cmd := &exec.Cmd{}
			SetupLlamaServerCommandEnv(cmd, "llama-server", nil, env)
			got := map[string]string{}
			for _, entry := range cmd.Env {
				key, value, _ := strings.Cut(entry, "=")
				got[strings.ToUpper(key)] = value
			}
			for _, key := range stale {
				if _, exists := got[key]; exists || os.Getenv(key) != "unrelated" {
					t.Errorf("model selection leaked across processes: %s, %s", arch, key)
				}
			}
			if got["LLAMA_ARG_FIT_TARGET"] != "512" || got["LLAMA_ARG_CPU_MOE"] != "1" || got["LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K"] != "q8_0" {
				t.Errorf("%s changed independent memory options", arch)
			}
			cache, draft := got["LLAMA_ARG_MOE_CACHE_MIB"], got["LLAMA_ARG_N_GPU_LAYERS_DRAFT"]
			if gpu == 0 && (cache != "" || draft != "0" || got["CUDA_VISIBLE_DEVICES"] != "-1") ||
				gpu != 0 && (cache != "128" || draft != "all") {
				t.Errorf("%s num_gpu=%d got expert cache %q, draft layers %q", arch, gpu, cache, draft)
			}
		}
	}
}

func TestCompanionRevalidatesReplacedDLL(t *testing.T) {
	root, _, devices, opts := companionFixture(t)
	dir := filepath.Join(root, "nemochonk")
	exe := filepath.Join(dir, "llama-server.exe")
	if choice, err := chooseCompanion(exe, NemoChonkArchitecture, devices, opts); err != nil || choice.exe == exe {
		t.Fatalf("fixture did not select private engine: %+v, %v", choice, err)
	}
	file := filepath.Join(dir, "cuda_v12", "ggml-cuda.dll")
	info, err := os.Stat(file)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(file+".new", make([]byte, info.Size()), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(file+".new", info.ModTime(), info.ModTime()); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(file+".new", file); err != nil {
		t.Fatal(err)
	}
	if choice, err := chooseCompanion(exe, NemoChonkArchitecture, devices, opts); err != nil || len(choice.gpus) != 0 {
		t.Fatalf("cached stale private DLL after replacement: %+v, %v", choice, err)
	}
}
