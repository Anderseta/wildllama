package llm

import (
	_ "embed"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/ollama/ollama/api"
)

// Some NemoChonk GGUFs only ship the short text-only template. The native
// server recognizes Mistral's tool protocol and separates [THINK] blocks using
// this template from our pinned llama.cpp source (see nemochonk/LICENSE).
//
//go:embed nemochonk/mistralai-NemoChonk.jinja
var nemoChonkTemplate string

func NativeChatTemplate(arch, embedded string) string {
	if arch == NemoChonkArchitecture {
		return nemoChonkTemplate
	}
	return embedded
}

func (launch llamaServerLaunchConfig) appendNemoChonkArgs(params []string, exe string) ([]string, error) {
	// Do not pass WildLlama-only flags to a different ABI or silently drop
	// an explicit memory cap.
	cfg, err := api.ResolveGPUExecution(launch.opts)
	if err != nil {
		return nil, err
	}
	if cfg.Exclusive || cfg.VRAMLimitMiB > 0 || cfg.Diagnostics {
		return nil, fmt.Errorf("NemoChonk uses native MoE cache and fit target; gpu_exclusive, gpu_vram_limit_mib and gpu_diagnostics require the primary engine")
	}
	if !launch.config.DisableJinja {
		path := filepath.Join(filepath.Dir(exe), "mistralai-NemoChonk.jinja")
		template, err := os.ReadFile(path)
		if err != nil {
			return nil, fmt.Errorf("NemoChonk chat template: %w", err)
		}
		if strings.ReplaceAll(string(template), "\r\n", "\n") != strings.ReplaceAll(nemoChonkTemplate, "\r\n", "\n") {
			return nil, fmt.Errorf("NemoChonk chat template does not match this engine; reinstall the matching runtime")
		}
		params = append(params, "--jinja", "--chat-template-file", path)
	}
	return params, nil
}

func (launch llamaServerLaunchConfig) setNemoChonkEnvironment(env map[string]string, moeArgs []string) {
	env["WILDLLAMA_NEMO_HOST_WEIGHT_MIB"] = ""
	if len(moeArgs) == 2 {
		env["WILDLLAMA_NEMO_HOST_WEIGHT_MIB"] = moeArgs[1]
	}
	// This engine uses a separate boolean for auto placement. Passing "auto"
	// to its numeric cache size flag aborts before the model is opened.
	if gpuNativeEnvironment(launch.opts, "LLAMA_ARG_MOE_CACHE_MIB") == "auto" {
		env["LLAMA_ARG_MOE_CACHE_MIB"] = ""
		env["LLAMA_ARG_MOE_CACHE_FIT"] = "1"
	} else {
		env["LLAMA_ARG_MOE_CACHE_FIT"] = ""
	}
	// These options belong to this native engine only. A per-request
	// num_thread still takes precedence over the profile's default.
	if threads := launch.opts.RunnerEnv["WILDLLAMA_NEMO_THREADS"]; threads != "" && launch.opts.NumThread <= 0 {
		env["LLAMA_ARG_THREADS"] = threads
		env["LLAMA_ARG_THREADS_BATCH"] = threads
	}
	switch launch.opts.RunnerEnv["WILDLLAMA_NEMO_LOOKUP"] {
	case "host":
		env["LLAMA_MOE_CACHE_IN_GRAPH"] = "0"
	case "device":
		env["LLAMA_MOE_CACHE_IN_GRAPH"] = "1"
	}
	if launch.draftType != draftTypeMTP || launch.config.DraftModelPath == "" || launch.opts.DraftNumPredict <= 0 ||
		launch.opts.NumGPU == 0 || len(launch.gpus) != 1 || !strings.EqualFold(launch.gpus[0].Library, "cuda") {
		return
	}
	switch launch.opts.SpeculativeType {
	case "", "auto", draftTypeMTP:
	default:
		return
	}
	// Fit the paired MTP head before sizing the automatic expert cache.
	// The small draft microbatch bounds its prefill workspace independently
	// of the large microbatch used for the target model.
	setDefault := func(name, value string) {
		if env[name] == "" && gpuNativeEnvironment(launch.opts, name) == "" {
			env[name] = value
		}
	}
	setDefault("LLAMA_ARG_SPEC_DRAFT_N_UBATCH", "512")
	setDefault("LLAMA_ARG_SPEC_DRAFT_SAMPLING", "probabilistic")
	if gpuNativeEnvironment(launch.opts, "LLAMA_ARG_MOE_CACHE_MIB") == "auto" && launch.opts.NumGPU < 0 {
		setDefault("LLAMA_ARG_N_GPU_LAYERS_DRAFT", "all")
	}
	k, v := launch.cacheStorageTypes()
	if k == "f8_e4m3" && v == k {
		setDefault("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K", k)
		setDefault("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V", v)
	}
}
