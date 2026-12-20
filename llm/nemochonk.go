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
}
