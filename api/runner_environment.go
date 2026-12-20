package api

import (
	"fmt"
	"strconv"
	"strings"
)

// RunnerEnvironment contains only model-runner settings, never process paths or credentials.
func ParseRunnerEnvironment(value any) (map[string]string, error) {
	result := make(map[string]string)
	switch values := value.(type) {
	case map[string]string:
		for key, value := range values {
			result[key] = value
		}
	case map[string]any:
		for key, value := range values {
			text, ok := value.(string)
			if !ok {
				return nil, fmt.Errorf("runner_env %q must be a string", key)
			}
			result[key] = text
		}
	default:
		return nil, fmt.Errorf("runner_env must be an object of strings")
	}
	for key, value := range result {
		if len(value) > 2048 || strings.ContainsAny(value, "\x00\r\n") {
			return nil, fmt.Errorf("invalid runner_env value for %q", key)
		}
		var choices string
		switch key {
		case "WILDLLAMA_QWEN4_LOOP":
			choices = "|t3"
		case "WILDLLAMA_MOE_ROUTE_LAYERS":
			// The native planner checks layer membership and available
			// mappings once the GGUF and its expert layout are known.
			if value != "" {
				seen := make(map[uint64]bool)
				for _, part := range strings.Split(value, ",") {
					id, err := strconv.ParseUint(part, 10, 31)
					if err != nil || seen[id] {
						return nil, fmt.Errorf("runner_env %s requires distinct nonnegative layer numbers", key)
					}
					seen[id] = true
				}
			}
			continue
		case "WILDLLAMA_MOE_FILE_EXPERTS":
			choices = "|0|1|warm|resident"
		case "LLAMA_ARG_LOAD_MODE":
			choices = "|auto|mmap|none|dio"
		case "LLAMA_ARG_LAZY_MODE", "LLAMA_ARG_FIT", "LLAMA_ARG_FLASH_ATTN":
			choices = "|auto|on|off"
		case "LLAMA_ARG_CPU_MOE", "LLAMA_ARG_NO_WARMUP", "OLLAMA_FLASH_ATTENTION", "LLAMA_ARG_GPU_EXCLUSIVE", "LLAMA_ARG_GPU_DIAGNOSTICS", "WILDLLAMA_MOE_RUNTIME", "GGML_CUDA_DENSE_OPT", "GGML_CUDA_IQ3_INPUT_REUSE", "WILDLLAMA_CUDA_GQA_Q8", "GGML_CUDA_IQ3_ROW_PAIR":
			choices = "|0|1"
		case "WILDLLAMA_MOE_SSD_LOOKAHEAD", "WILDLLAMA_DRY_BACKEND", "WILDLLAMA_DECODE_OVERLAP", "WILDLLAMA_MTP_DEVICE_STATE", "WILDLLAMA_KV_CACHE_PAGING", "WILDLLAMA_PAGED_ATTENTION",
			"WILDLLAMA_QWEN4_VISION_DETAIL", "WILDLLAMA_MOE_PINNED_ROUTE", "WILDLLAMA_MOE_ROUTE_AUTO", "WILDLLAMA_MOE_RESIDENT_QUEUE",
			"WILDLLAMA_FP8_KV", "WILDLLAMA_COMPUTE_GROWTH", "WILDLLAMA_COMPACT_ATTN_MASK", "WILDLLAMA_CUDA_POOL_TRIM",
			"WILDLLAMA_PAGED_DRAFT", "WILDLLAMA_GDN_COMPACT_ROLLBACK",
			"WILDLLAMA_MTP_SELECTIVE_CATCHUP", "WILDLLAMA_GPU_THINKING_SAMPLE", "WILDLLAMA_EXACT_GPU_TOP_K",
			"WILDLLAMA_CUDA_IQ3_COLUMN_REUSE", "WILDLLAMA_MTP_BLOCK_VERIFY",
			"WILDLLAMA_MTP_BLOCK_PREVIEW", "WILDLLAMA_CUDA_Q4_HEAD_SINGLE",
			"WILDLLAMA_MTP_PROPOSAL_TUNE", "WILDLLAMA_MTP_DYNAMIC_VOCAB",
			"WILDLLAMA_SINGLE_PREFILL_TUNE", "WILDLLAMA_MTP_RESPONSE_LOOKUP", "WILDLLAMA_MTP_AUTO_STRATEGY", "WILDLLAMA_MTP_EARLY_STOP",
			"WILDLLAMA_MTP_GPU_DISTRIBUTION", "WILDLLAMA_GDN_COMPACT_EXTENDED",
			"WILDLLAMA_MTP_GPU_VERIFY", "WILDLLAMA_MTP_PACKED_HEAD",
			"WILDLLAMA_CUDA_IQ3_FAST_SIGN", "WILDLLAMA_GDN_REUSE_REPLAY",
			"WILDLLAMA_MTP_EDIT_LOOKUP", "WILDLLAMA_MTP_REUSE_TARGET_FENCE",
			"WILDLLAMA_NGRAM_FEEDBACK", "WILDLLAMA_CUDA_TOKEN_REUSE", "WILDLLAMA_CUDA_L2_REUSE":
			choices = "|0|1"
		case "WILDLLAMA_VERIFY_DEVICE_MIB", "WILDLLAMA_PREFIX_DISK_PAGE_CACHE_MIB":
			if value != "" {
				if strings.Trim(value, "0123456789") != "" {
					return nil, fmt.Errorf("runner_env %s must be an integer between 0 and 64", key)
				}
				if err := runnerInteger(key, value, 0, 64); err != nil {
					return nil, err
				}
			}
			continue
		case "WILDLLAMA_MTP_DEVICE_STATE_MIB":
			if value != "" {
				if err := runnerInteger(key, value, 0, 32); err != nil {
					return nil, err
				}
			}
			continue
		case "WILDLLAMA_GRAPH_VARIANTS_MIB":
			if value != "" {
				if err := runnerInteger(key, value, 0, 1024); err != nil {
					return nil, err
				}
			}
			continue
		case "OLLAMA_KV_CACHE_TYPE", "LLAMA_ARG_CACHE_TYPE_K", "LLAMA_ARG_CACHE_TYPE_V":
			choices = "|f16|bf16|f8_e4m3|q8_0|q4_0|q4_1|q5_0|q5_1|iq4_nl"
		case "LLAMA_ARG_N_GPU_LAYERS":
			if value == "auto" || value == "all" {
				continue
			}
		case "LLAMA_ARG_FIT_TARGET":
			if value == "" {
				continue
			}
			for _, item := range strings.Split(value, ",") {
				if err := runnerInteger(key, item, 0, 2097152); err != nil {
					return nil, err
				}
			}
			continue
		case "LLAMA_ARG_OVERRIDE_TENSOR":
			continue
		case "WILDLLAMA_NEMO_LOOKUP":
			choices = "|host|device"
		case "WILDLLAMA_NEMO_THREADS":
			if value != "" {
				if err := runnerInteger(key, value, 1, 256); err != nil {
					return nil, err
				}
			}
			continue
		case "LLAMA_ARG_MOE_CACHE_CPU_SHARE":
			if value != "" {
				share, err := strconv.ParseFloat(value, 64)
				if err != nil || strings.Trim(value, "0123456789.") != "" || share < 0 || share > 1 {
					return nil, fmt.Errorf("runner_env %s requires a fraction between 0 and 1", key)
				}
			}
			continue
		case "LLAMA_ARG_MOE_CACHE_MIB":
			if value == "auto" {
				continue
			}
		case "WILDLLAMA_KV_HOST_MIB":
			if strings.Trim(value, "0123456789") != "" {
				return nil, fmt.Errorf("runner_env %s must be a nonnegative integer", key)
			}
		case "LLAMA_ARG_N_CPU_MOE", "LLAMA_ARG_CACHE_RAM", "LLAMA_ARG_MOE_RAM_LIMIT_MIB", "LLAMA_ARG_GPU_VRAM_LIMIT_MIB":
		case "LLAMA_ARG_BATCH", "LLAMA_ARG_UBATCH":
			if value != "" {
				if err := runnerInteger(key, value, 1, 2097152); err != nil {
					return nil, err
				}
			}
			continue
		case "OLLAMA_NUM_PARALLEL":
			if value != "" {
				if err := runnerInteger(key, value, 1, 64); err != nil {
					return nil, err
				}
			}
			continue
		default:
			return nil, fmt.Errorf("unsupported runner_env key %q", key)
		}
		if choices != "" {
			valid := false
			for _, choice := range strings.Split(choices, "|") {
				valid = valid || value == choice
			}
			if !valid {
				return nil, fmt.Errorf("invalid runner_env %s: %q", key, value)
			}
		} else if value != "" {
			maximum := int64(2097152)
			if key == "LLAMA_ARG_MOE_RAM_LIMIT_MIB" || key == "LLAMA_ARG_GPU_VRAM_LIMIT_MIB" {
				maximum--
			}
			if err := runnerInteger(key, value, 0, maximum); err != nil {
				return nil, err
			}
		}
	}
	if len(result) == 0 {
		return nil, nil
	}
	return result, nil
}

func runnerInteger(key, value string, minimum, maximum int64) error {
	n, err := strconv.ParseInt(value, 10, 64)
	if err != nil || n < minimum || n > maximum {
		return fmt.Errorf("runner_env %s must be an integer between %d and %d", key, minimum, maximum)
	}
	return nil
}
