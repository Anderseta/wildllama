package api

import "testing"

func TestRuntimeFeatureRunnerEnvironment(t *testing.T) {
	keys := []string{
		"WILDLLAMA_MOE_SSD_LOOKAHEAD",
		"WILDLLAMA_DRY_BACKEND", "WILDLLAMA_DECODE_OVERLAP", "WILDLLAMA_MTP_DEVICE_STATE", "WILDLLAMA_KV_CACHE_PAGING", "WILDLLAMA_PAGED_ATTENTION",
		"WILDLLAMA_QWEN4_VISION_DETAIL", "WILDLLAMA_MOE_PINNED_ROUTE", "WILDLLAMA_MOE_ROUTE_AUTO", "WILDLLAMA_MOE_RESIDENT_QUEUE",
		"WILDLLAMA_FP8_KV", "WILDLLAMA_COMPUTE_GROWTH", "WILDLLAMA_COMPACT_ATTN_MASK", "WILDLLAMA_CUDA_POOL_TRIM", "WILDLLAMA_PAGED_DRAFT",
		"WILDLLAMA_GDN_COMPACT_ROLLBACK",
		"WILDLLAMA_MTP_SELECTIVE_CATCHUP", "WILDLLAMA_GPU_THINKING_SAMPLE", "WILDLLAMA_EXACT_GPU_TOP_K",
		"WILDLLAMA_CUDA_IQ3_COLUMN_REUSE", "WILDLLAMA_MTP_BLOCK_VERIFY",
		"WILDLLAMA_MTP_BLOCK_PREVIEW", "WILDLLAMA_CUDA_Q4_HEAD_SINGLE",
		"WILDLLAMA_MTP_PROPOSAL_TUNE", "WILDLLAMA_MTP_DYNAMIC_VOCAB",
		"WILDLLAMA_SINGLE_PREFILL_TUNE", "WILDLLAMA_MTP_RESPONSE_LOOKUP", "WILDLLAMA_MTP_AUTO_STRATEGY", "WILDLLAMA_MTP_EARLY_STOP",
		"WILDLLAMA_MTP_GPU_DISTRIBUTION", "WILDLLAMA_GDN_COMPACT_EXTENDED",
		"WILDLLAMA_MTP_GPU_VERIFY", "WILDLLAMA_MTP_PACKED_HEAD",
		"WILDLLAMA_CUDA_IQ3_FAST_SIGN", "WILDLLAMA_GDN_REUSE_REPLAY",
		"WILDLLAMA_MTP_EDIT_LOOKUP", "WILDLLAMA_MTP_REUSE_TARGET_FENCE",
		"WILDLLAMA_NGRAM_FEEDBACK", "WILDLLAMA_CUDA_TOKEN_REUSE", "WILDLLAMA_CUDA_L2_REUSE",
	}
	for _, key := range keys {
		t.Run(key, func(t *testing.T) {
			for _, value := range []string{"", "0", "1"} {
				input := map[string]string{key: value}
				parsed, err := ParseRunnerEnvironment(input)
				if err != nil || parsed[key] != value {
					t.Fatalf("profile setting %q: parsed=%v err=%v", value, parsed, err)
				}
				input[key] = "changed"
				if parsed[key] != value {
					t.Fatal("runner options retained the caller's mutable map")
				}
			}
			for _, value := range []string{"true", "auto", "2", "-1", "1\nPATH=other"} {
				if _, err := ParseRunnerEnvironment(map[string]string{key: value}); err == nil {
					t.Fatalf("accepted invalid profile value %q", value)
				}
			}
		})
	}
	for _, value := range []string{"", "0", "128", "1024"} {
		if _, err := ParseRunnerEnvironment(map[string]string{"WILDLLAMA_GRAPH_VARIANTS_MIB": value}); err != nil {
			t.Fatalf("graph cache value %q: %v", value, err)
		}
	}
	for _, value := range []string{"-1", "1025", "1.5", "128\n"} {
		if _, err := ParseRunnerEnvironment(map[string]string{"WILDLLAMA_GRAPH_VARIANTS_MIB": value}); err == nil {
			t.Fatalf("accepted invalid graph budget %q", value)
		}
	}
	for _, value := range []string{"", "0", "1", "32"} {
		if _, err := ParseRunnerEnvironment(map[string]string{"WILDLLAMA_MTP_DEVICE_STATE_MIB": value}); err != nil {
			t.Fatalf("MTP state budget %q: %v", value, err)
		}
	}
	for _, value := range []string{"-1", "33", "1.5", "32\n"} {
		if _, err := ParseRunnerEnvironment(map[string]string{"WILDLLAMA_MTP_DEVICE_STATE_MIB": value}); err == nil {
			t.Fatalf("accepted invalid MTP state budget %q", value)
		}
	}
	for _, key := range []string{"WILDLLAMA_PREFILL_TRACE", "WILDLLAMA_PREFILL_LATENCY_US", "PATH", "HF_TOKEN"} {
		if _, err := ParseRunnerEnvironment(map[string]string{key: "1"}); err == nil {
			t.Fatalf("profile runtime controls admitted unrelated or diagnostic key %q", key)
		}
	}
	for _, key := range []string{"WILDLLAMA_VERIFY_DEVICE_MIB", "WILDLLAMA_PREFIX_DISK_PAGE_CACHE_MIB"} {
		for _, value := range []string{"", "0", "1", "64"} {
			if _, err := ParseRunnerEnvironment(map[string]string{key: value}); err != nil {
				t.Fatalf("%s budget %q: %v", key, value, err)
			}
		}
		for _, value := range []string{"-1", "+1", "-0", "65", "1.5", "64\n", "99999999999999999999"} {
			if _, err := ParseRunnerEnvironment(map[string]string{key: value}); err == nil {
				t.Fatalf("accepted invalid %s budget %q", key, value)
			}
		}
	}
}

func TestHostKVBudgetEnvironment(t *testing.T) {
	for _, value := range []string{"", "0", "10240", "2097152", "-1", "+1", "1.5", " 4", "2097153"} {
		_, err := ParseRunnerEnvironment(map[string]string{"WILDLLAMA_KV_HOST_MIB": value})
		valid := value == "" || value == "0" || value == "10240" || value == "2097152"
		if (err == nil) != valid {
			t.Errorf("host KV budget %q: %v", value, err)
		}
	}
}

func TestRunnerEnvironmentMoERouteOrder(t *testing.T) {
	const key = "WILDLLAMA_MOE_ROUTE_LAYERS"
	for _, value := range []string{"", "0", "38,3,0", "03,2"} {
		got, err := ParseRunnerEnvironment(map[string]any{key: value})
		if err != nil || got[key] != value {
			t.Errorf("order %q = %q, %v", value, got[key], err)
		}
	}
	for _, value := range []string{"1,", ",1", "1,,2", "1,01", "3,2,3", "-1", "0x1", " 1", "3, 1", "+1", "2147483648"} {
		if _, err := ParseRunnerEnvironment(map[string]string{key: value}); err == nil {
			t.Errorf("accepted invalid layer order %q", value)
		}
	}
}
