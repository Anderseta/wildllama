package llm

const projectorOnDemandEnvironment = "WILDLLAMA_MMPROJ_ON_DEMAND"

// InlineVisionProjectorType mirrors the clip handlers in llama/compat.
// The server estimates media from metadata alone. The native launcher
// additionally requires the actual embedded vision tensors.
func InlineVisionProjectorType(arch string) string {
	switch arch {
	case "gemma3", "deepseekocr", "llama4":
		return arch
	case "gemma4":
		return "gemma4v"
	case "qwen35", "qwen35moe", "qwen3vl", "qwen3vlmoe":
		return "qwen3vl_merger"
	case "qwen25vl":
		return "qwen2.5vl_merger"
	case "mistral3":
		return "pixtral"
	case "glmocr":
		return "glm4v"
	case "nemotron_h_omni":
		return "nemotron_v2_vl"
	}
	return ""
}

func setProjectorLifecycleEnvironment(environment map[string]string, projectors []string, supported bool) {
	// Do not inherit a lifecycle policy for an unproved or projector-free payload.
	environment[projectorOnDemandEnvironment] = ""
	if len(projectors) > 0 && supported {
		environment[projectorOnDemandEnvironment] = "1"
	}
}
