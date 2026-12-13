package llm

import (
	"io"
	"os/exec"
	"reflect"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
)

func TestExpertReadPolicy(t *testing.T) {
	t.Setenv(expertModeEnv, "")
	t.Setenv(legacyResidentEnv, "1")
	t.Setenv("LLAMA_ARG_MOE_RAM_LIMIT_MIB", "4096")
	for _, tc := range []struct {
		name, profile, want                 string
		dense, noBudget, exclusive, invalid bool
	}{
		{name: "inherited", want: "resident"},
		{name: "dense", dense: true},
		{name: "zero budget", noBudget: true},
		{name: "explicit clear", profile: "clear"},
		{name: "switch to disk", profile: "warm", want: "warm"},
		{name: "explicit off", profile: "0", want: "0"},
		{name: "exclusive", exclusive: true},
		{name: "invalid resident", profile: "resident", noBudget: true, invalid: true},
		{name: "exclusive resident", profile: "resident", exclusive: true, invalid: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			opts := api.DefaultOptions()
			opts.GPUExclusive = &tc.exclusive
			if tc.profile != "" {
				opts.RunnerEnv = map[string]string{expertModeEnv: strings.TrimPrefix(tc.profile, "clear")}
			}
			experts := uint64(256)
			if tc.dense {
				experts = 0
			}
			mode, err := resolveExpertReadMode(opts, experts, !tc.noBudget)
			if (err != nil) != tc.invalid || mode != tc.want {
				t.Fatalf("mode=%q err=%v", mode, err)
			}
			if tc.invalid {
				return
			}
			env := map[string]string{}
			setExpertReadEnvironment(env, mode)
			cmd := &exec.Cmd{}
			SetupLlamaServerCommandEnv(cmd, "llama-server", nil, env)
			for _, entry := range cmd.Env {
				k, v, _ := strings.Cut(entry, "=")
				if k == "LLAMA_ARG_MOE_RAM_LIMIT_MIB" || (k == legacyResidentEnv && mode != "resident") || (k == expertModeEnv && v != mode) {
					t.Errorf("stale setting %q", entry)
				}
			}
		})
	}
}

func TestMoeRAMLimitArguments(t *testing.T) {
	zero, override, invalid := 0, 2048, -1
	for _, tt := range []struct {
		name, server, native, profile string
		model                         *int
		experts                       uint64
		want                          []string
		failure                       bool
	}{
		{name: "default", experts: 512},
		{name: "Qwen4 profile", profile: "20480", experts: 256, want: []string{"--moe-ram-limit-mib", "20480"}},
		{name: "server", server: "10240", experts: 512, want: []string{"--moe-ram-limit-mib", "10240"}},
		{name: "native environment", native: "4096", experts: 512, want: []string{"--moe-ram-limit-mib", "4096"}},
		{name: "model override", server: "10240", model: &override, experts: 512, want: []string{"--moe-ram-limit-mib", "2048"}},
		{name: "model disable", server: "10240", model: &zero, experts: 512, want: []string{"--moe-ram-limit-mib", "0"}},
		{name: "dense default", server: "10240", want: []string{"--moe-ram-limit-mib", "0"}},
		{name: "invalid server", server: "10GiB", experts: 512, failure: true},
		{name: "negative model", model: &invalid, experts: 512, failure: true},
		{name: "overflow", server: "2147483648", experts: 512, failure: true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MOE_RAM_LIMIT_MIB", tt.server)
			t.Setenv("LLAMA_ARG_MOE_RAM_LIMIT_MIB", tt.native)
			opts := api.DefaultOptions()
			opts.MoeRAMLimitMiB = tt.model
			if tt.profile != "" {
				opts.RunnerEnv = map[string]string{"LLAMA_ARG_MOE_RAM_LIMIT_MIB": tt.profile}
			}
			kv := gguftest.KV{"general.architecture": "llama"}
			if tt.experts > 0 {
				kv = gguftest.KV{"general.architecture": "qwen4exp", "qwen4exp.expert_count": uint32(tt.experts)}
			}
			_, model := writeTestGGUF(t, kv, nil)
			got, err := appendMoeRAMLimitArgs(nil, opts, model.KV().ExpertCount())
			if (err != nil) != tt.failure {
				t.Fatalf("error=%v failure=%v", err, tt.failure)
			}
			if !tt.failure && !reflect.DeepEqual(got, tt.want) {
				t.Fatalf("got %v want %v", got, tt.want)
			}
			if opts.NumCtx != api.DefaultOptions().NumCtx {
				t.Fatal("weight budget changed context")
			}
		})
	}
}

func TestMoeRAMMemoryAccounting(t *testing.T) {
	const mib = uint64(1024 * 1024)
	runner := &llamaServerRunner{}
	w := &memoryParsingWriter{inner: io.Discard, runner: runner}
	for _, line := range []string{
		"moe_ram: host weight budget = 10737418240 bytes\n",
		"load_tensors: CPU_Mapped model buffer size = 110000.00 MiB\n",
		"load_tensors: CUDA0 model buffer size = 7000.00 MiB\n",
		"llama_kv_cache: CUDA0 KV buffer size = 2000.00 MiB\n",
		"llama_context: CPU compute buffer size = 500.00 MiB\n",
		"load_tensors: offloaded 49/49 layers to GPU\n",
	} {
		if _, err := w.Write([]byte(line)); err != nil {
			t.Fatal(err)
		}
	}
	total, vram := runner.MemorySize()
	if total != (10240+7000+2000+500)*mib || vram != 9000*mib {
		t.Fatalf("memory accounting lost weight cache or non-weight buffers: total=%d vram=%d", total, vram)
	}
}

func TestMoeRAMWarmupConfiguration(t *testing.T) {
	for _, tt := range []struct {
		raw           string
		flag, failure bool
	}{
		{"", false, false}, {"1", true, false}, {"true", true, false},
		{"0", false, false}, {"false", false, false}, {"invalid", false, true},
	} {
		t.Run(tt.raw, func(t *testing.T) {
			t.Setenv("LLAMA_ARG_NO_WARMUP", tt.raw)
			got, err := appendWarmupArgs(nil)
			if (err != nil) != tt.failure {
				t.Fatalf("error=%v failure=%v", err, tt.failure)
			}
			if tt.failure {
				return
			}
			if len(got) != 0 && (len(got) != 1 || got[0] != "--no-warmup") {
				t.Fatalf("unexpected flags %v", got)
			}
			if (len(got) > 0) != tt.flag {
				t.Fatalf("flags=%v expected no-warmup=%v", got, tt.flag)
			}
		})
	}
}
