package api

import (
	"encoding/json"
	"testing"
)

func TestFormatRunnerEnvironmentRejectsInvalidValues(t *testing.T) {
	for _, vals := range [][]string{
		{"null"}, {"{} {}"}, {"{}", "{}"}, {"[]"},
		{`{"PATH":"anything"}`}, {`{"LLAMA_ARG_UBATCH":128}`},
	} {
		if _, err := FormatParams(map[string][]string{"runner_env": vals}); err == nil {
			t.Errorf("accepted invalid runner_env values %v", vals)
		}
	}
}

func TestRunnerEnvironmentValidation(t *testing.T) {
	for _, input := range []string{
		`{"runner_env":{"PATH":"evil"}}`,
		`{"runner_env":{"LLAMA_ARG_MODEL":"other.gguf"}}`,
		`{"runner_env":{"OLLAMA_NUM_PARALLEL":"0"}}`,
		`{"runner_env":{"LLAMA_ARG_FIT_TARGET":"4096,-1"}}`,
		`{"runner_env":{"LLAMA_ARG_MOE_RAM_LIMIT_MIB":"2097152"}}`,
		`{"runner_env":{"LLAMA_ARG_MOE_CACHE_MIB":"automatic"}}`,
		`{"runner_env":{"WILDLLAMA_MOE_FILE_EXPERTS":"preload"}}`,
		`{"runner_env":{"WILDLLAMA_QWEN4_LOOP":"t4"}}`,
		`{"runner_env":{"WILDLLAMA_QWEN4_LOOP_FILE":"sidecar.gguf"}}`,
		`{"runner_env":{"LLAMA_ARG_CPU_MOE":"true\n--model=other"}}`,
		`{"runner_env":{"LLAMA_ARG_UBATCH":128}}`,
		`{"num_ubatch":-1}`, `{"num_ubatch":1.5}`,
	} {
		var values map[string]any
		if err := json.Unmarshal([]byte(input), &values); err != nil {
			t.Fatal(err)
		}
		opts := DefaultOptions()
		if err := opts.FromMap(values); err == nil {
			t.Errorf("accepted %s", input)
		}
	}
	values := map[string]string{"LLAMA_ARG_CACHE_RAM": "8192", "LLAMA_ARG_MOE_CACHE_MIB": "auto", "LLAMA_ARG_FIT_TARGET": "4096,1024", "LLAMA_ARG_UBATCH": "128", "OLLAMA_FLASH_ATTENTION": "1"}
	opts := DefaultOptions()
	if err := opts.FromMap(map[string]any{"runner_env": values, "num_ubatch": float64(128)}); err != nil {
		t.Fatal(err)
	}
	values["LLAMA_ARG_CACHE_RAM"] = "1"
	if opts.RunnerEnv["LLAMA_ARG_CACHE_RAM"] != "8192" || opts.NumUbatch != 128 {
		t.Fatal("options alias input or lost physical batch")
	}
}

func TestRunnerEnvironmentNemoChonkCPUShare(t *testing.T) {
	const key = "LLAMA_ARG_MOE_CACHE_CPU_SHARE"
	for _, value := range []string{"", "0", "0.8", "1"} {
		m, err := ParseRunnerEnvironment(map[string]string{key: value})
		if err != nil || m[key] != value {
			t.Fatalf("failed to parse %q: %v %v", value, m, err)
		}
	}
	for _, value := range []string{"0,7", "-0.1", "1.01", "NaN", "0.8tail", "Inf", "80", "1e-1", "0.1.2"} {
		if _, err := ParseRunnerEnvironment(map[string]string{key: value}); err == nil {
			t.Fatalf("accepted invalid share %q", value)
		}
	}
}

func TestRunnerEnvironmentNemoChonkScheduling(t *testing.T) {
	for key, valid := range map[string]string{"WILDLLAMA_NEMO_LOOKUP": "host", "WILDLLAMA_NEMO_THREADS": "10"} {
		for _, v := range []string{"", valid} {
			env, err := ParseRunnerEnvironment(map[string]string{key: v})
			if err != nil || env[key] != v {
				t.Fatalf("runner_env %s=%q: %v %v", key, v, env, err)
			}
		}
		for _, v := range []string{"-1", "0", "257", "unknown", "1.5"} {
			if _, err := ParseRunnerEnvironment(map[string]string{key: v}); err == nil {
				t.Fatalf("accepted %s=%q", key, v)
			}
		}
	}
}
