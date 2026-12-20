package llm

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestNemoChonkSidecar(t *testing.T) {
	cases := map[string]string{"qwen4exp": "", "inkling2_loop": "inkling2", "nemochonk": "nemochonk", "my-nemochonk": ""}
	for arch, want := range cases {
		if got := nativeEngineDirectory(arch); got != want {
			t.Fatalf("architecture %q chose %q, want %q", arch, got, want)
		}
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "mistralai-NemoChonk.jinja")
	exe := filepath.Join(dir, "llama-server")
	launch := llamaServerLaunchConfig{modelArch: NemoChonkArchitecture, opts: api.DefaultOptions()}
	if _, err := launch.appendNemoChonkArgs(nil, exe); err == nil {
		t.Fatal("missing template was accepted")
	}
	if err := os.WriteFile(path, []byte(nemoChonkTemplate), 0600); err != nil {
		t.Fatal(err)
	}
	args, err := launch.appendNemoChonkArgs(nil, exe)
	if err != nil || !slices.Contains(args, path) {
		t.Fatalf("native template args %q: %v", args, err)
	}
	launch.config.DisableJinja = true
	if args, err := launch.appendNemoChonkArgs(nil, exe); err != nil || len(args) > 0 {
		t.Fatalf("overrode external rendering: %q, %v", args, err)
	}
	if NativeChatTemplate("qwen4exp", "original") != "original" {
		t.Fatal("unexpected template override")
	}
}

func TestNemoChonkEnvironment(t *testing.T) {
	for _, size := range []string{"auto", "6144", "0"} {
		launch := llamaServerLaunchConfig{modelArch: NemoChonkArchitecture, opts: api.DefaultOptions()}
		launch.opts.RunnerEnv = map[string]string{"LLAMA_ARG_MOE_CACHE_MIB": size}
		env := map[string]string{"LLAMA_ARG_MOE_CACHE_MIB": size, "WILDLLAMA_NEMO_HOST_WEIGHT_MIB": "9"}
		launch.setNemoChonkEnvironment(env, []string{"--moe-ram-limit-mib", "61440"})
		if env["WILDLLAMA_NEMO_HOST_WEIGHT_MIB"] != "61440" {
			t.Fatal(env)
		}
		if size == "auto" {
			if env["LLAMA_ARG_MOE_CACHE_FIT"] != "1" || env["LLAMA_ARG_MOE_CACHE_MIB"] != "" {
				t.Fatal(env)
			}
		} else if env["LLAMA_ARG_MOE_CACHE_FIT"] != "" || env["LLAMA_ARG_MOE_CACHE_MIB"] != size {
			t.Fatal(env)
		}
		launch.setNemoChonkEnvironment(env, nil)
		if env["WILDLLAMA_NEMO_HOST_WEIGHT_MIB"] != "" {
			t.Fatal(env)
		}
	}
}

func TestNemoChonkEffort(t *testing.T) {
	runner := &llamaServerRunner{launch: llamaServerLaunchConfig{modelArch: NemoChonkArchitecture}}
	opts := api.DefaultOptions()
	for value, want := range map[any]string{nil: "max", true: "max", false: "low", "high": "high", "max": "max", "low": "low"} {
		var think *api.ThinkValue
		if value != nil {
			think = &api.ThinkValue{Value: value}
		}
		body, err := runner.llamaServerChatRequest(ChatRequest{Options: &opts, Think: think, Messages: []api.Message{{Role: "user", Content: "hello"}}}, false)
		if err != nil {
			t.Fatal(err)
		}
		if len(body.ChatTemplateKwargs) != 1 || body.ChatTemplateKwargs["reasoning_effort"] != want {
			t.Fatalf("effort %v -> %v", value, body.ChatTemplateKwargs)
		}
	}
}
