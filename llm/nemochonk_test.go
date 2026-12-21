package llm

import (
	"bytes"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/ml"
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

func TestNemoChonkExternalMTP(t *testing.T) {
	launch := llamaServerLaunchConfig{
		modelArch: NemoChonkArchitecture, draftType: draftTypeMTP, kvCacheType: "q8_0",
		gpus: []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA"}, ComputeMajor: 12, FreeMemory: 15 << 30}},
		opts: api.DefaultOptions(),
	}
	launch.config.DraftModelPath = "mtp.gguf"
	launch.opts.DraftNumPredict = 1
	launch.opts.RunnerEnv = map[string]string{
		"LLAMA_ARG_MOE_CACHE_MIB": "auto", "OLLAMA_FLASH_ATTENTION": "1", "WILDLLAMA_FP8_KV": "1",
	}
	want := map[string]string{
		"LLAMA_ARG_SPEC_DRAFT_N_UBATCH": "512", "LLAMA_ARG_N_GPU_LAYERS_DRAFT": "all",
		"LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K": "f8_e4m3", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V": "f8_e4m3",
		"LLAMA_ARG_SPEC_DRAFT_SAMPLING": "probabilistic",
	}
	for key := range want {
		t.Setenv(key, "")
	}
	check := func() map[string]string {
		env := map[string]string{}
		launch.setNemoChonkEnvironment(env, nil)
		return env
	}
	env := check()
	for key, value := range want {
		if env[key] != value {
			t.Fatalf("%s: got %q, want %q", key, env[key], value)
		}
	}
	t.Setenv("LLAMA_ARG_SPEC_DRAFT_N_UBATCH", "256")
	launch.opts.RunnerEnv["WILDLLAMA_FP8_KV"] = "0"
	launch.opts.RunnerEnv["LLAMA_ARG_MOE_CACHE_MIB"] = "2048"
	env = check()
	if env["LLAMA_ARG_SPEC_DRAFT_N_UBATCH"] != "" || env["LLAMA_ARG_N_GPU_LAYERS_DRAFT"] != "" ||
		env["LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K"] != "" || env["LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V"] != "" {
		t.Fatalf("unexpected overrides: %v", env)
	}
	for _, mode := range []string{"none", "ngram-simple", draftTypeDFlash} {
		launch.opts.SpeculativeType = mode
		if check()["LLAMA_ARG_SPEC_DRAFT_SAMPLING"] != "" {
			t.Fatalf("configured MTP for %s", mode)
		}
	}
	launch.opts.SpeculativeType = draftTypeMTP
	launch.opts.DraftNumPredict = 0
	if check()["LLAMA_ARG_SPEC_DRAFT_SAMPLING"] != "" {
		t.Fatal("configured disabled MTP")
	}
}

func TestNemoChonkScheduling(t *testing.T) {
	launch := llamaServerLaunchConfig{modelArch: NemoChonkArchitecture, opts: api.DefaultOptions()}
	launch.opts.RunnerEnv = map[string]string{"WILDLLAMA_NEMO_THREADS": "10"}
	for mode, flag := range map[string]string{"": "", "host": "0", "device": "1"} {
		launch.opts.RunnerEnv["WILDLLAMA_NEMO_LOOKUP"] = mode
		env := map[string]string{}
		launch.setNemoChonkEnvironment(env, nil)
		if env["LLAMA_MOE_CACHE_IN_GRAPH"] != flag || env["LLAMA_ARG_THREADS"] != "10" || env["LLAMA_ARG_THREADS_BATCH"] != "10" {
			t.Fatalf("lookup=%s: %v", mode, env)
		}
	}
	launch.opts.NumThread = 4
	env := map[string]string{}
	launch.setNemoChonkEnvironment(env, nil)
	if env["LLAMA_ARG_THREADS"] != "" || env["LLAMA_ARG_THREADS_BATCH"] != "" {
		t.Fatal("overrode explicit thread count")
	}
}

// The native server must already be running in isolation with a paired
// NemoChonk head. Loading a large model is never part of a normal test run.
func TestNemoChonkMTPTransition(t *testing.T) {
	port := os.Getenv("WILDLLAMA_NEMO_TEST_PORT")
	if port == "" {
		t.Skip("requires an isolated NemoChonk llama-server with MTP")
	}
	n, err := strconv.ParseUint(port, 10, 16)
	if err != nil || n == 0 {
		t.Fatal("expected a local TCP port")
	}
	client := http.Client{Timeout: 2 * time.Minute}
	defer client.CloseIdleConnections()
	endpoint := "http://127.0.0.1:" + strconv.Itoa(int(n)) + "/completion"
	// Cache-only passes must populate K, V and indexer state without
	// binding output IDs. Alternate with verification and sampling, also
	// crossing the default draft microbatch (512) during prefill.
	for _, words := range []int{1, 29, 1025, 3} {
		body, err := json.Marshal(map[string]any{
			"prompt":    "Continue:" + strings.Repeat(" red", words),
			"n_predict": 16, "cache_prompt": false, "temperature": 0,
			"stream": false, "ignore_eos": true,
		})
		if err != nil {
			t.Fatal(err)
		}
		resp, err := client.Post(endpoint, "application/json", bytes.NewReader(body))
		if err != nil {
			t.Fatalf("prompt of %d words: %v", words, err)
		}
		var out struct {
			Timings struct {
				Predicted int `json:"predicted_n"`
				Drafted   int `json:"draft_n"`
			} `json:"timings"`
		}
		err = json.NewDecoder(resp.Body).Decode(&out)
		resp.Body.Close()
		if err != nil || resp.StatusCode != http.StatusOK || out.Timings.Predicted != 16 || out.Timings.Drafted <= 0 {
			t.Fatalf("prompt of %d words: %s, timings %+v, decode error %v", words, resp.Status, out.Timings, err)
		}
	}
}
