package server

import (
	"cmp"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/mlx/quant"
)

func canonicalQuantType(quantType string) string {
	return strings.ToLower(strings.TrimSpace(quantType))
}

// modelConfig represents the HuggingFace config.json structure
type modelConfig struct {
	Architectures         []string `json:"architectures"`
	ModelType             string   `json:"model_type"`
	HiddenSize            int      `json:"hidden_size"`
	NumHiddenLayers       int      `json:"num_hidden_layers"`
	MaxPositionEmbeddings int      `json:"max_position_embeddings"`
	IntermediateSize      int      `json:"intermediate_size"`
	NumAttentionHeads     int      `json:"num_attention_heads"`
	NumKeyValueHeads      int      `json:"num_key_value_heads"`
	VocabSize             int      `json:"vocab_size"`
	RMSNormEps            float64  `json:"rms_norm_eps"`
	RopeTheta             float64  `json:"rope_theta"`
	TorchDtype            string   `json:"torch_dtype"`
	TextConfig            *struct {
		HiddenSize            int `json:"hidden_size"`
		MaxPositionEmbeddings int `json:"max_position_embeddings"`
		NumHiddenLayers       int `json:"num_hidden_layers"`
	} `json:"text_config"`
}

// readSafetensorsModelInfo uses the already selected manifest. Tensor headers are
// shared by the parameter count, optional dtype fallback, and verbose response.
func readSafetensorsModelInfo(mf *manifest.Manifest, verbose, inferDtype bool) (map[string]any, []api.Tensor, string) {
	data, err := mf.ReadConfig("config.json")
	var config modelConfig
	hasConfig := err == nil && json.Unmarshal(data, &config) == nil
	if !hasConfig && !verbose && !inferDtype {
		return nil, nil, ""
	}
	stats := scanSafetensorsLayers(mf, verbose, !hasConfig && !verbose)
	var info map[string]any
	if hasConfig {
		info = buildModelInfo(config, stats.totalBytes, stats.layerCount)
		if stats.parameters > 0 {
			info["general.parameter_count"] = stats.parameters
		}
	}
	dtype := stats.targetQuant
	if inferDtype && dtype == "" {
		// Dtype fields can still be valid if unrelated model fields are malformed.
		dtype = safetensorsConfigDtype(data)
	}
	return info, stats.tensors, dtype
}

// buildModelInfo constructs the model info map from config and tensor stats.
// This is separated for testability.
func buildModelInfo(config modelConfig, totalTensorBytes, tensorCount int64) map[string]any {
	// Determine architecture
	arch := config.ModelType
	if len(config.Architectures) > 0 {
		hfArch := config.Architectures[0]
		if decisionArch, ok := strings.CutSuffix(hfArch, "ForDecision"); ok {
			// model_type can describe only the backbone, omitting the decision head.
			arch = strings.ToLower(decisionArch)
		} else if arch == "" {
			// Convert HuggingFace architecture names, e.g. "Gemma3ForCausalLM" to "gemma3".
			arch = strings.ToLower(hfArch)
			arch = strings.TrimSuffix(arch, "forcausallm")
			arch = strings.TrimSuffix(arch, "forconditionalgeneration")
		}
	}

	// Use text_config values if they exist (for multimodal models)
	hiddenSize := config.HiddenSize
	maxPosEmbed := config.MaxPositionEmbeddings
	numLayers := config.NumHiddenLayers

	if config.TextConfig != nil {
		if config.TextConfig.HiddenSize > 0 {
			hiddenSize = config.TextConfig.HiddenSize
		}
		if config.TextConfig.MaxPositionEmbeddings > 0 {
			maxPosEmbed = config.TextConfig.MaxPositionEmbeddings
		}
		if config.TextConfig.NumHiddenLayers > 0 {
			numLayers = config.TextConfig.NumHiddenLayers
		}
	}

	// Get dtype to determine bytes per parameter for count calculation
	dtype := config.TorchDtype

	// Determine bytes per parameter based on dtype
	var bytesPerParam int64 = 2 // default to float16/bfloat16
	switch strings.ToLower(dtype) {
	case "float32":
		bytesPerParam = 4
	case "float16", "bfloat16":
		bytesPerParam = 2
	case "int8", "uint8":
		bytesPerParam = 1
	}

	// Subtract safetensors header overhead per tensor blob.
	// Headers include __metadata__ with the tensor name, so overhead is ~150 bytes on average.
	totalBytes := totalTensorBytes - tensorCount*150

	paramCount := totalBytes / bytesPerParam

	info := map[string]any{
		"general.architecture": arch,
	}

	if maxPosEmbed > 0 {
		info[fmt.Sprintf("%s.context_length", arch)] = maxPosEmbed
	}

	if hiddenSize > 0 {
		info[fmt.Sprintf("%s.embedding_length", arch)] = hiddenSize
	}

	if numLayers > 0 {
		info[fmt.Sprintf("%s.block_count", arch)] = numLayers
	}

	if config.NumAttentionHeads > 0 {
		info[fmt.Sprintf("%s.attention.head_count", arch)] = config.NumAttentionHeads
	}

	if config.NumKeyValueHeads > 0 {
		info[fmt.Sprintf("%s.attention.head_count_kv", arch)] = config.NumKeyValueHeads
	}

	if config.IntermediateSize > 0 {
		info[fmt.Sprintf("%s.feed_forward_length", arch)] = config.IntermediateSize
	}

	if config.VocabSize > 0 {
		info[fmt.Sprintf("%s.vocab_size", arch)] = config.VocabSize
	}

	if paramCount > 0 {
		info["general.parameter_count"] = paramCount
	}

	return info
}

type safetensorsStats struct {
	totalBytes, layerCount int64
	parameters             int64 // -1 on overflow; retain the byte-based estimate
	targetQuant            string
	tensors                []api.Tensor
}

func tensorElements(shape []int64) int64 {
	if len(shape) == 0 {
		return 0
	}
	elements := int64(1)
	for _, dim := range shape {
		if dim == 0 {
			return 0
		}
		if dim < 0 || elements > math.MaxInt64/dim {
			return -1
		}
		elements *= dim
	}
	return elements
}

// scanSafetensorsLayers retains a sorted inventory only for verbose responses.
// A dtype-only lookup can skip draft blobs; full parameter counts include them.
func scanSafetensorsLayers(mf *manifest.Manifest, verbose, targetOnly bool) safetensorsStats {
	var stats safetensorsStats
	for _, layer := range mf.Layers {
		if layer.MediaType != manifest.MediaTypeImageTensor {
			continue
		}
		stats.totalBytes += layer.Size
		stats.layerCount++
		draft := strings.HasPrefix(layer.Name, "draft.")
		if targetOnly && draft {
			continue
		}

		path, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			continue
		}
		f, err := os.Open(path)
		if err != nil {
			continue
		}
		infos, err := parseSafetensorsAllHeaders(f)
		f.Close()
		if err != nil {
			continue
		}
		for _, info := range infos {
			quantType := canonicalQuantType(info.QuantType)
			if !draft && quantType != "" {
				bits, best := quant.Bits(quantType), quant.Bits(stats.targetQuant)
				if stats.targetQuant == "" || (bits > 0 && (best == 0 || bits < best)) {
					stats.targetQuant = quantType
				}
			}
			if targetOnly {
				continue
			}
			// Count the logical shape, expanding the packed U32 column.
			pack := int64(quant.PackFactor(info.QuantType))
			if info.QuantType != "" && pack > 0 && len(info.Shape) >= 2 {
				info.Shape[len(info.Shape)-1] *= pack
			}
			if stats.parameters >= 0 {
				n := tensorElements(info.Shape)
				if n < 0 || stats.parameters > math.MaxInt64-n {
					stats.parameters = -1
				} else {
					stats.parameters += n
				}
			}
			if verbose {
				shape := make([]uint64, len(info.Shape))
				for i, dim := range info.Shape {
					shape[i] = uint64(dim)
				}
				name := layer.Name
				if len(infos) > 1 {
					name = info.Name
				}
				tensorType := info.Dtype
				if info.QuantType != "" {
					tensorType = quantType
				}
				stats.tensors = append(stats.tensors, api.Tensor{Name: name, Type: tensorType, Shape: shape})
			}
		}
	}
	if verbose {
		sort.Slice(stats.tensors, func(i, j int) bool { return stats.tensors[i].Name < stats.tensors[j].Name })
	}
	return stats
}

func safetensorsConfigDtype(data []byte) string {
	var cfg struct {
		TorchDtype string `json:"torch_dtype"`
		Dtype      string `json:"dtype"`
		TextConfig struct {
			TorchDtype string `json:"torch_dtype"`
			Dtype      string `json:"dtype"`
		} `json:"text_config"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return ""
	}
	return cmp.Or(cfg.TorchDtype, cfg.Dtype, cfg.TextConfig.TorchDtype, cfg.TextConfig.Dtype)
}

// safetensorsTensorInfo holds metadata about a tensor from a safetensors header
type safetensorsTensorInfo struct {
	Name      string  // tensor name from the header key
	Dtype     string  `json:"dtype"`
	Shape     []int64 `json:"shape"`
	QuantType string  // from __metadata__.quant_type (e.g., "int4", "int8", "nvfp4", "mxfp8")
	GroupSize string  // from __metadata__.group_size (e.g., "32", "64")
}

// parseSafetensorsAllHeaders parses all tensor entries from a safetensors header.
// Returns one safetensorsTensorInfo per main tensor, skipping quantization
// companion entries such as __metadata__, .scale, .bias, and .global_scale.
// For packed blobs this returns multiple entries; for single-tensor blobs, one entry.
// Each tensor's quant type is inferred from its shape and the presence of .scale/.bias entries
// when no global __metadata__ quant_type is present.
func parseSafetensorsAllHeaders(r io.Reader) ([]safetensorsTensorInfo, error) {
	var headerSize uint64
	if err := binary.Read(r, binary.LittleEndian, &headerSize); err != nil {
		return nil, fmt.Errorf("failed to read header size: %w", err)
	}

	if headerSize > 100*1024*1024 { // 100MB limit for packed blob headers
		return nil, fmt.Errorf("header size too large: %d", headerSize)
	}

	headerBytes := make([]byte, headerSize)
	if _, err := io.ReadFull(r, headerBytes); err != nil {
		return nil, fmt.Errorf("failed to read header: %w", err)
	}

	var header map[string]json.RawMessage
	if err := json.Unmarshal(headerBytes, &header); err != nil {
		return nil, fmt.Errorf("failed to parse header: %w", err)
	}

	// Parse global metadata if present
	var globalQuantType, globalGroupSize string
	if metaRaw, ok := header["__metadata__"]; ok {
		var meta map[string]string
		if json.Unmarshal(metaRaw, &meta) == nil {
			globalQuantType = meta["quant_type"]
			globalGroupSize = meta["group_size"]
		}
	}

	// Collect all main tensor entries (sorted for deterministic output)
	var mainNames []string
	for name := range header {
		if isSafetensorsCompanionTensor(name) {
			continue
		}
		mainNames = append(mainNames, name)
	}
	sort.Strings(mainNames)

	results := make([]safetensorsTensorInfo, 0, len(mainNames))
	for _, name := range mainNames {
		var info safetensorsTensorInfo
		if err := json.Unmarshal(header[name], &info); err != nil {
			return nil, fmt.Errorf("failed to parse tensor info for %s: %w", name, err)
		}
		info.Name = name

		if globalQuantType != "" {
			// Use global metadata
			info.QuantType = globalQuantType
			info.GroupSize = globalGroupSize
		} else if scale, ok := header[name+".scale"]; ok {
			// No global metadata, but has .scale - infer quant type from shape
			info.QuantType = inferQuantType(info.Shape, scale)
		}

		results = append(results, info)
	}

	if len(results) == 0 {
		return nil, fmt.Errorf("no tensor found in header")
	}

	return results, nil
}

func isSafetensorsCompanionTensor(name string) bool {
	return name == "__metadata__" ||
		strings.HasSuffix(name, ".scale") ||
		strings.HasSuffix(name, ".bias") ||
		strings.HasSuffix(name, ".global_scale")
}

// inferQuantType infers the quantization type for a tensor from its shape and scale shape.
// Returns "int4", "int8", etc. or "" if not quantized.
func inferQuantType(shape []int64, scaleRaw json.RawMessage) string {
	if len(shape) < 2 {
		return ""
	}

	// Parse scale shape to determine group size
	var scaleInfo struct {
		Shape []int64 `json:"shape"`
	}
	if json.Unmarshal(scaleRaw, &scaleInfo) != nil || len(scaleInfo.Shape) < 2 {
		return ""
	}

	// Calculate group size: main_cols * pack_factor / scale_cols
	// Main dtype is U32, so we need to figure out the pack factor
	// For int4: pack=8, group=32. scale_cols = original_cols / 32 = main_cols * 8 / 32 = main_cols / 4
	// For int8: pack=4, group=64. scale_cols = original_cols / 64 = main_cols * 4 / 64 = main_cols / 16
	mainCols := shape[len(shape)-1]
	scaleCols := scaleInfo.Shape[len(scaleInfo.Shape)-1]
	if scaleCols == 0 {
		return ""
	}

	ratio := mainCols / scaleCols // main_packed_cols / scale_cols
	// int4: ratio = (orig/8) / (orig/32) = 32/8 = 4
	// int8: ratio = (orig/4) / (orig/64) = 64/4 = 16
	switch ratio {
	case 4:
		return "int4"
	case 16:
		return "int8"
	default:
		return ""
	}
}
