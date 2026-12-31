package llm

import (
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/ml"
)

// ValidateGPUExecution rejects conflicts before native loading can select a CPU
// fallback. Native per-operator enforcement remains authoritative for computation.
func ValidateGPUExecution(opts api.Options, gpus []ml.DeviceInfo, modelLayers uint64) error {
	return validateGPUExecution(opts, gpus, modelLayers, false)
}

func validateGPUExecution(opts api.Options, gpus []ml.DeviceInfo, modelLayers uint64, hostExperts bool) error {
	cfg, err := api.ResolveGPUExecution(opts)
	if err != nil {
		return err
	}
	if cfg.VRAMLimitMiB > 0 && CPUOnlyRequested(opts) {
		return fmt.Errorf("gpu_vram_limit_mib conflicts with CPU-only placement (zero GPU layers)")
	}
	if !cfg.Exclusive {
		return nil
	}
	if len(gpus) == 0 {
		return fmt.Errorf("gpu_exclusive requires an available CUDA device; CPU fallback is disabled")
	}
	for _, gpu := range gpus {
		if !strings.EqualFold(gpu.Library, "CUDA") {
			return fmt.Errorf("gpu_exclusive requires CUDA devices, got %s", gpu.Library)
		}
	}
	if opts.NumGPU == 0 || (opts.NumGPU > 0 && modelLayers > 0 && uint64(opts.NumGPU) < modelLayers) {
		return fmt.Errorf("gpu_exclusive conflicts with num_gpu=%d; use -1 or all model layers", opts.NumGPU)
	}
	if opts.MainGPU != nil && (*opts.MainGPU < 0 || *opts.MainGPU >= len(gpus)) {
		return fmt.Errorf("gpu_exclusive main_gpu is outside the selected CUDA device group")
	}
	if raw := gpuNativeEnvironment(opts, "LLAMA_ARG_N_GPU_LAYERS"); opts.NumGPU < 0 && raw != "" && raw != "auto" && raw != "all" && raw != "-1" {
		n, err := strconv.ParseUint(raw, 10, 64)
		if err != nil || n == 0 || (modelLayers > 0 && n < modelLayers) {
			return fmt.Errorf("gpu_exclusive conflicts with LLAMA_ARG_N_GPU_LAYERS=%q; use all", raw)
		}
	}
	if LlamaServerFlashAttentionForOptions(gpus, opts) == ml.FlashAttentionEnabled && !ml.FlashAttentionSupported(gpus) {
		return fmt.Errorf("gpu_exclusive requested Flash Attention on a CUDA device that does not support it; select a supported device or explicitly disable Flash Attention")
	}
	cacheSize := gpuNativeEnvironment(opts, "LLAMA_ARG_MOE_CACHE_MIB")
	if cacheSize == "auto" {
		return fmt.Errorf("gpu_exclusive requires an explicit GPU expert cache size in MiB")
	}
	if raw := gpuNativeEnvironment(opts, "LLAMA_ARG_CPU_MOE"); raw != "" {
		cpuStorage, err := strconv.ParseBool(raw)
		if err != nil {
			return fmt.Errorf("invalid LLAMA_ARG_CPU_MOE: %w", err)
		}
		hostExperts = hostExperts || cpuStorage
	}
	if hostExperts {
		cache, err := strconv.ParseUint(cacheSize, 10, 64)
		if err != nil || cache == 0 {
			return fmt.Errorf("gpu_exclusive with CPU-stored experts requires a positive LLAMA_ARG_MOE_CACHE_MIB for CUDA execution")
		}
	}
	return nil
}

// --n-cpu-moe applies to a prefix of the block table. Some models start
// with dense blocks, so a positive count alone does not prove host placement.
func explicitHostExperts(opts api.Options, kv *gguf.Metadata) bool {
	if kv.ExpertCount() == 0 {
		return false
	}
	if all, _ := strconv.ParseBool(gpuNativeEnvironment(opts, "LLAMA_ARG_CPU_MOE")); all {
		return true
	}
	raw := gpuNativeEnvironment(opts, "LLAMA_ARG_N_CPU_MOE")
	var n uint64
	if raw == "" {
		// The primary parser applies its host override to all expert blocks
		// for a positive weight budget unless --n-cpu-moe was supplied.
		// A companion's host limit does not imply the same placement.
		limit, err := strconv.ParseUint(moeRAMLimitSetting(opts), 10, 32)
		if err != nil || limit == 0 || nativeEngineDirectory(kv.Architecture()) != "" {
			return false
		}
		n = kv.BlockCount()
	} else {
		count, err := strconv.ParseInt(raw, 10, 32)
		if err != nil || count <= 0 {
			return false
		}
		n = uint64(count)
	}
	for name := range kv.TensorTypes() {
		rest, ok := strings.CutPrefix(name, "blk.")
		if !ok || !strings.HasSuffix(rest, "_exps.weight") {
			continue
		}
		index, _, _ := strings.Cut(rest, ".")
		if block, err := strconv.ParseUint(index, 10, 32); err == nil && block < n {
			return true
		}
	}
	return false
}

func gpuNativeEnvironment(opts api.Options, key string) string {
	if value, exists := opts.RunnerEnv[key]; exists {
		return value
	}
	return envconfig.Var(key)
}

// CPUOnlyRequested reports whether a GGUF launch explicitly requests CPU
// placement. An explicit num_gpu wins over the profile's native layer count,
// which in turn can override or clear the inherited environment.
func CPUOnlyRequested(opts api.Options) bool {
	if opts.NumGPU >= 0 {
		return opts.NumGPU == 0
	}
	raw := gpuNativeEnvironment(opts, "LLAMA_ARG_N_GPU_LAYERS")
	if raw == "" || raw == "auto" || raw == "all" {
		return false
	}
	n, err := strconv.ParseInt(raw, 10, 32)
	return err == nil && n == 0
}

func setMOERuntimeEnvironment(environment map[string]string, enabled bool) {
	environment["WILDLLAMA_MOE_RUNTIME"] = "0"
	if enabled {
		environment["WILDLLAMA_MOE_RUNTIME"] = "1"
	}
}

func useAutomaticCUDAKV(opts api.Options, gpus []ml.DeviceInfo, architecture string, embedding bool) bool {
	if opts.KVCacheInitialTokens != nil || envconfig.Var("OLLAMA_KV_CACHE_INITIAL_TOKENS") != "" ||
		embedding || opts.HostKVRecovery || nativeEngineDirectory(architecture) != "" || opts.NumGPU == 0 ||
		len(gpus) != 1 || !strings.EqualFold(gpus[0].Library, "CUDA") {
		return false
	}
	if unified := envconfig.Var("GGML_CUDA_ENABLE_UNIFIED_MEMORY"); unified != "" && strings.Trim(unified, "0") != "" {
		return false
	}
	limit := gpuNativeEnvironment(opts, "WILDLLAMA_KV_HOST_MIB")
	return limit == "" || strings.Trim(limit, "0") != ""
}

func setKVCacheInitialEnvironment(environment map[string]string, tokens int) {
	environment["WILDLLAMA_KV_CACHE_INITIAL_TOKENS"] = strconv.Itoa(tokens)
}

func appendGPUExecutionArgs(params []string, opts api.Options) ([]string, error) {
	cfg, err := api.ResolveGPUExecution(opts)
	if err != nil {
		return nil, err
	}
	if cfg.Exclusive {
		params = append(params, "--gpu-exclusive", "-ngl", "all", "--fit", "off")
	}
	if cfg.Exclusive || cfg.VRAMLimitMiB > 0 {
		params = append(params, "--gpu-vram-limit-mib", strconv.Itoa(cfg.VRAMLimitMiB))
	}
	if cfg.Diagnostics {
		params = append(params, "--gpu-diagnostics")
	}
	return params, nil
}

func appendRunnerWarmupArgs(params []string, opts api.Options) ([]string, error) {
	raw, exists := opts.RunnerEnv["LLAMA_ARG_NO_WARMUP"]
	if !exists {
		raw, exists = os.LookupEnv("LLAMA_ARG_NO_WARMUP")
	}
	if !exists || raw == "" {
		return params, nil
	}
	disabled, err := strconv.ParseBool(raw)
	if err != nil {
		return nil, fmt.Errorf("LLAMA_ARG_NO_WARMUP must be a boolean: %w", err)
	}
	if disabled {
		return append(params, "--no-warmup"), nil
	}
	return append(params, "--warmup"), nil
}
