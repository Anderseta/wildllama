package llm

import (
	"math"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
)

// ServerVRAMEstimate is a conservative full-offload plan, not a measurement of
// the CUDA allocator. Graph/allocator uncertainty is explicit; larger physical
// batches retain their separate LlamaServerBatchMemory allowance.
type ServerVRAMEstimate struct {
	Weights     uint64
	KV          uint64
	WorstCaseKV uint64
	InitialKV   uint64
	Recurrent   uint64
	Auxiliary   uint64
	Valid       bool
}

func (e ServerVRAMEstimate) Total() uint64 {
	if !e.Valid {
		return math.MaxUint64
	}
	return vramAdd(e.Weights, e.KV, e.Recurrent, e.Auxiliary)
}

// PredictServerVRAM retains the legacy entry point. Scheduling should pass the
// real runner options and parallel count to EstimateServerVRAM instead.
func PredictServerVRAM(modelPath string, f *gguf.Model, numCtx int) uint64 {
	opts := api.DefaultOptions()
	opts.NumCtx = numCtx
	return EstimateServerVRAM(modelPath, f, opts, 1).Total()
}

// EstimateServerVRAM respects per-layer GQA, explicit K/V head dimensions and
// the native launch precedence of common versus separate K/V cache formats.
// It never reduces the requested context. A zero context means the model's
// training context, as with native -c 0; invalid/unknown sizes cannot fit.
func EstimateServerVRAM(modelPath string, f *gguf.Model, opts api.Options, parallel int) ServerVRAMEstimate {
	e := ServerVRAMEstimate{Weights: modelFileSize(modelPath, f)}
	if f == nil || opts.NumCtx < 0 || parallel < 1 {
		return e
	}
	kv := f.KV()
	context := uint64(opts.NumCtx)
	if trained := kv.ContextLength(); context == 0 || (trained > 0 && context > trained) {
		context = trained
	}
	layers := kv.BlockCount()
	// The native model has bounded layer tables. Do not loop over malicious or
	// unsupported metadata, and never turn an arithmetic overflow into a fit.
	if context == 0 || layers == 0 || layers > 4096 {
		return e
	}
	trunkLayers, mtpLayers, ok := estimateMemoryLayers(kv, layers, opts)
	if !ok {
		return e
	}
	initial, err := api.ResolveKVCacheInitialTokens(opts)
	if err != nil {
		return e
	}
	initialContext := context
	if initial > 0 {
		initialContext = min(initialContext, uint64(initial))
	}
	initialContext = vramMul(vramRoundUp(initialContext, 256), uint64(parallel))
	context = vramMul(vramRoundUp(context, 256), uint64(parallel))
	if context == math.MaxUint64 {
		return e
	}
	kindK, kindV := resolvedKVCacheTypes(opts, kv.Architecture())
	swaPattern, swaContext, ok := estimatedSwaContext(kv, layers, context, parallel, opts)
	if !ok {
		return e
	}
	// A single GGUF key can describe all layers or an entire vector. Look
	// them up once per plan, including when the layer is repeated by Looped.
	arch := kv.Architecture()
	qwen4 := arch == "qwen4exp"
	looped := qwen4 && opts.RunnerEnv["WILDLLAMA_QWEN4_LOOP"] == "t3"
	if looped && (trunkLayers != 40 || kv.Uint("hyper_connection.count") != 4) {
		return e
	}
	var indexWidth, indexRows uint64
	if qwen4 {
		indexWidth, indexRows, ok = qwen4IndexLayout(kv, layers)
		if !ok {
			return e
		}
	}
	recurrence := kv.KeyValue("attention.recurrent_layers")
	interval := kv.Uint("full_attention_interval", 4)
	headCount := kv.KeyValue("attention.head_count")
	kvCount := kv.KeyValue("attention.head_count_kv")
	keyLength := kv.KeyValue("attention.key_length")
	valueLength := kv.KeyValue("attention.value_length")
	embedding := kv.EmbeddingLength()
	pooling := kv.Has("pooling_type") && !kv.Bool("attention.causal", true)
	var recurrent uint64
	for layer := uint64(0); layer < trunkLayers+mtpLayers; layer++ {
		copies := layerStateCopies(layer, looped)
		isMTP := layer >= trunkLayers
		recr, ok := false, true
		if !isMTP {
			recr, ok = estimatedRecurrentLayer(arch, recurrence, interval, layer, layers)
		}
		if !ok {
			return e
		}
		if recr {
			recurrent += copies
			continue
		}
		// Noncausal pooling reads the complete input rather than retaining KV.
		if pooling {
			continue
		}
		heads, ok := estimateLayerUint(headCount, layer, layers, 0)
		if !ok {
			return e
		}
		if heads == 0 && !headCount.Valid() {
			return e
		}
		kvHeads, ok := estimateLayerUint(kvCount, layer, layers, heads)
		if !ok {
			return e
		}
		if kvHeads == 0 {
			continue
		}
		if heads == 0 {
			return e
		}
		dim := embedding / heads
		keyDim, okK := estimateLayerUint(keyLength, layer, layers, dim)
		valueDim, okV := estimateLayerUint(valueLength, layer, layers, dim)
		if !okK || !okV || keyDim == 0 || valueDim == 0 ||
			((!keyLength.Valid() || !valueLength.Valid()) && embedding%heads != 0) {
			return e
		}
		layerK, layerV, committedContext := kindK, kindV, initialContext
		if isMTP {
			// A Qwen MTP head has its own full-attention cache. The draft's
			// default is F16, and shared-other contexts do not use KV growth.
			layerK = gpuNativeEnvironment(opts, "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K")
			layerV = gpuNativeEnvironment(opts, "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V")
			if layerK == "" {
				layerK = "f16"
			}
			if layerV == "" {
				layerV = "f16"
			}
			committedContext = context
		}
		row := vramAdd(kvRowBytes(vramMul(kvHeads, keyDim), strings.ToLower(layerK)), kvRowBytes(vramMul(kvHeads, valueDim), strings.ToLower(layerV)))
		if qwen4 {
			// One indexer head, K only, on every full attention layer. As
			// in llama-memory-hybrid-idx, unaligned subrows fall back to F16.
			indexKind := strings.ToLower(layerK)
			if block, _ := kvBlockLayout(indexKind); indexRows > 1 && block > 1 && indexWidth%block != 0 {
				indexKind = "f16"
			}
			row = vramMul(copies, vramAdd(row, vramMul(indexRows, kvRowBytes(indexWidth, indexKind))))
		}
		// FP8 preference can only shrink a configured bank. Its original size
		// covers both the preferred storage and a backend capability fallback.
		layerContext := context
		if swaPattern != nil && swaPattern[layer] {
			layerContext, committedContext = swaContext, swaContext
		}
		e.WorstCaseKV = vramAdd(e.WorstCaseKV, vramMul(row, layerContext))
		e.InitialKV = vramAdd(e.InitialKV, vramMul(row, committedContext))
	}
	if recurrent > 0 {
		var ok bool
		e.Recurrent, ok = estimateRecurrentBytes(kv, recurrent, uint64(parallel), opts)
		if !ok {
			return e
		}
	}
	// InitialKV is only a candidate commitment for eligible native CUDA VMM
	// buffers. Discovery does not prove all eligibility conditions (VMM, SWA,
	// transposed V, offload and stream count), so Go admission stays nominal.
	e.KV = e.WorstCaseKV
	// This covers unmodeled output, graph and allocator buffers. It is not KV
	// precision or a reduction in the requested context. Native fit remains the
	// authority; exact observed placements can replace this conservative plan.
	e.Auxiliary = max(uint64(256<<20), e.Weights/20)
	e.Valid = vramAdd(e.Weights, e.KV, e.Recurrent, e.Auxiliary) != math.MaxUint64
	return e
}

// Matches llama_kv_cache_iswa: only the full-attention layers retain the entire
// context. Window caches include a physical batch and 256-cell padding per stream.
func estimatedSwaContext(kv *gguf.Metadata, layers, context uint64, parallel int, opts api.Options) ([]bool, uint64, bool) {
	if kv.Architecture() != "spark2_5" {
		return nil, context, true
	}
	window, ok := kv.UintOK("attention.sliding_window")
	pattern := kv.KeyValue("attention.sliding_window_pattern").Bools()
	if !ok || window == 0 || uint64(len(pattern)) != layers {
		return nil, 0, false
	}
	flag := func(key string) (bool, bool) {
		switch strings.ToLower(gpuNativeEnvironment(opts, key)) {
		case "", "0", "false", "off":
			return false, true
		case "1", "true", "on":
			return true, true
		default:
			return false, false
		}
	}
	full, ok := flag("LLAMA_ARG_SWA_FULL")
	if !ok {
		return nil, 0, false
	}
	if full {
		return pattern, context, true
	}
	unified, ok := flag("LLAMA_ARG_KV_UNIFIED")
	if !ok {
		return nil, 0, false
	}
	batch := physicalGenerationBatch(opts)
	if batch <= 0 {
		return nil, 0, false
	}
	physical := min(context, uint64(batch))
	streams, sequences := uint64(parallel), uint64(1)
	if unified {
		streams, sequences = 1, uint64(parallel)
	}
	cells := vramMul(vramRoundUp(min(context/streams, vramAdd(vramMul(window, sequences), physical)), 256), streams)
	return pattern, cells, cells != math.MaxUint64
}

// Match appendBatchArgs without changing the flags sent to the child. An
// explicit logical batch also supplies -ub. Otherwise the native environment
// and defaults supply each missing value independently.
func physicalGenerationBatch(opts api.Options) int {
	envSize := func(key string, fallback int) int {
		raw := gpuNativeEnvironment(opts, key)
		if raw == "" {
			return fallback
		}
		n, err := strconv.ParseUint(raw, 10, 31)
		if err != nil {
			return 0
		}
		return int(n)
	}
	logical, physical := opts.NumBatch, opts.NumUbatch
	if logical > 0 {
		if physical <= 0 {
			physical = logical
		}
	} else {
		logical = envSize("LLAMA_ARG_BATCH", 2048)
		if physical <= 0 {
			physical = envSize("LLAMA_ARG_UBATCH", 512)
		}
	}
	return min(logical, physical)
}

func estimateMemoryLayers(kv *gguf.Metadata, layers uint64, opts api.Options) (uint64, uint64, bool) {
	switch kv.Architecture() {
	case "qwen35", "qwen35moe", "qwen3next", "qwen4exp":
		mtp := kv.Uint("nextn_predict_layers")
		if mtp >= layers {
			return 0, 0, false
		}
		trunk := layers - mtp
		if opts.DraftNumPredict > 0 && (opts.SpeculativeType == "" || opts.SpeculativeType == "auto" || opts.SpeculativeType == "draft-mtp") {
			return trunk, mtp, true
		}
		return trunk, 0, true
	default:
		return layers, 0, true
	}
}

func separateKVCacheTypes(opts api.Options, fallback string) (string, string) {
	k, v := gpuNativeEnvironment(opts, "LLAMA_ARG_CACHE_TYPE_K"), gpuNativeEnvironment(opts, "LLAMA_ARG_CACHE_TYPE_V")
	if k == "" {
		k = fallback
	}
	if v == "" {
		v = fallback
	}
	return k, v
}

func resolvedKVCacheTypes(opts api.Options, architecture string) (string, string) {
	// The primary runner's common CLI flags override separate native types.
	// Inkling resolves each bank first, before any optional FP8 preference.
	common := gpuNativeEnvironment(opts, "OLLAMA_KV_CACHE_TYPE")
	if common != "" && architecture != inkling2Architecture {
		common = strings.ToLower(common)
		return common, common
	}
	if common == "" {
		common = "f16"
	}
	k, v := separateKVCacheTypes(opts, common)
	return strings.ToLower(k), strings.ToLower(v)
}

func kvBlockLayout(kind string) (block, size uint64) {
	switch kind {
	case "f16", "bf16", "":
		return 1, 2
	case "f8_e4m3":
		return 1, 1
	case "f32":
		return 1, 4
	case "q8_0":
		return 32, 34
	case "q4_0", "iq4_nl":
		return 32, 18
	case "q4_1":
		return 32, 20
	case "q5_0":
		return 32, 22
	case "q5_1":
		return 32, 24
	default:
		return 0, 0
	}
}

func kvRowBytes(values uint64, kind string) uint64 {
	block, size := kvBlockLayout(kind)
	if block == 0 || values == math.MaxUint64 {
		return math.MaxUint64
	}
	values = vramRoundUp(values, block)
	if values == math.MaxUint64 {
		return math.MaxUint64
	}
	return vramMul(values/block, size)
}

// llama/compat/wildllama-qwen4-loop.h shares weights across three
// passes of [12,28), but creates independent KV and recurrent states.
func layerStateCopies(layer uint64, looped bool) uint64 {
	if looped && layer >= 12 && layer < 28 {
		return 3
	}
	return 1
}

// Qwen4 uses one raw index row per token. Enabling QSA pooling anywhere
// in the model adds a second row to every indexer (including MTP).
func qwen4IndexLayout(kv *gguf.Metadata, layers uint64) (uint64, uint64, bool) {
	width := kv.Uint("attention.indexer.key_length")
	if width == 0 {
		return 0, 0, false
	}
	ratios := kv.KeyValue("attention.compress_ratios")
	if !ratios.Valid() {
		return width, 1, true
	}
	var pool uint64
	for layer := range layers {
		r, ok := ratios.LayerUint(layer, layers)
		if !ok || r == 1 || (r > 0 && pool > 0 && pool != r) {
			return 0, 0, false
		}
		if r > 0 {
			pool = r
		}
	}
	if pool == 0 {
		return width, 1, true
	}
	topK := kv.Uint("attention.indexer.top_k")
	return width, 2, topK > 0 && topK%pool == 0
}

func estimateLayerUint(v gguf.KeyValue, layer, layers, fallback uint64) (uint64, bool) {
	if !v.Valid() {
		return fallback, true
	}
	return v.LayerUint(layer, layers)
}

func estimatedRecurrentLayer(arch string, v gguf.KeyValue, interval, layer, layers uint64) (bool, bool) {
	if v.Valid() {
		if scalar, ok := v.Any().(bool); ok {
			return scalar, true
		}
		if values, ok := v.Any().([]bool); ok && uint64(len(values)) == layers {
			return values[layer], true
		}
		if value, ok := v.LayerUint(layer, layers); ok && value <= 1 {
			return value != 0, true
		}
		return false, false
	}
	switch arch {
	case "qwen35", "qwen35moe", "qwen3next", "qwen4exp":
		if interval == 0 {
			return false, false
		}
		return (layer+1)%interval != 0, true
	case "mamba", "mamba2":
		return true, true
	default:
		return false, true
	}
}

func estimateRecurrentBytes(kv *gguf.Metadata, layers, parallel uint64, opts api.Options) (uint64, bool) {
	inner, state := kv.Uint("ssm.inner_size"), kv.Uint("ssm.state_size")
	if inner == 0 || state == 0 {
		return 0, false
	}
	conv := kv.Uint("ssm.conv_kernel")
	if conv > 0 {
		conv--
	}
	r := vramMul(conv, vramAdd(inner, vramMul(2, kv.Uint("ssm.group_count"), state)))
	s := vramMul(state, inner)
	rows := parallel
	// Enabled target-model speculation can keep recurrent rollback rows. The
	// native implementation decides the exact span; reserve the requested bound.
	if opts.DraftNumPredict > 0 && needsRecurrentRollback(kv, opts.SpeculativeType) {
		rows = vramMul(rows, vramAdd(1, uint64(opts.DraftNumPredict)))
	}
	bytes := vramMul(vramAdd(r, s), 4, rows, layers)
	// Qwen4 stores the PLE convolution history separately, with one
	// F32 row per sequence and rollback slot, only on the PLE layer.
	if ple := kv.KeyValue("ple.layers"); kv.Architecture() == "qwen4exp" && ple.Valid() {
		layer, ok := ple.LayerUint(0, 1)
		kernel, ngram, hc := kv.Uint("ple.conv_kernel"), kv.Uint("ple.ngram_size"), kv.Uint("hyper_connection.count")
		if !ok || layer >= kv.BlockCount() || kernel == 0 || ngram == 0 || hc == 0 {
			return 0, false
		}
		copies := layerStateCopies(layer, opts.RunnerEnv["WILDLLAMA_QWEN4_LOOP"] == "t3")
		bytes = vramAdd(bytes, vramMul(kernel-1, ngram, hc, kv.EmbeddingLength(), 4, rows, copies))
	}
	return bytes, bytes != math.MaxUint64
}

func needsRecurrentRollback(kv *gguf.Metadata, kind string) bool {
	switch kind {
	case "", "auto":
		return hasMTPDraftMetadata(kv)
	case "draft-mtp", "draft-eagle3", "draft-dflash", "draft-dspark":
		return true
	default:
		return false
	}
}

func hasMTPDraftMetadata(kv *gguf.Metadata) bool { return kv.Uint("nextn_predict_layers") > 0 }

func vramAdd(values ...uint64) uint64 {
	var result uint64
	for _, value := range values {
		if value > math.MaxUint64-result {
			return math.MaxUint64
		}
		result += value
	}
	return result
}

func vramMul(values ...uint64) uint64 {
	result := uint64(1)
	for _, value := range values {
		if value == 0 {
			return 0
		}
		if result > math.MaxUint64/value {
			return math.MaxUint64
		}
		result *= value
	}
	return result
}

func vramRoundUp(value, alignment uint64) uint64 {
	if rem := value % alignment; rem != 0 {
		return vramAdd(value, alignment-rem)
	}
	return value
}
