package llm

import (
	"math"
	"math/bits"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
)

// ServerVRAMEstimate is a conservative full-offload plan, not a measurement of
// the CUDA allocator. Graph/allocator uncertainty is explicit; larger physical
// batches retain their separate LlamaServerBatchMemory allowance.
type ServerVRAMEstimate struct {
	Weights        uint64
	KV             uint64
	WorstCaseKV    uint64
	InitialKV      uint64
	Recurrent      uint64
	Auxiliary      uint64
	BatchDependent bool // sliding-window cells depend on the final physical batch
	Valid          bool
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
	return (DraftPlan{}).EstimateServerVRAM(modelPath, f, opts, parallel)
}

// EstimateServerVRAM plans target and selected auxiliary together. An auto
// draft resolved from a sidecar also requires target recurrent rollback.
func (d DraftPlan) EstimateServerVRAM(modelPath string, f *gguf.Model, opts api.Options, parallel int) ServerVRAMEstimate {
	e := ServerVRAMEstimate{Weights: modelFileSize(modelPath, f)}
	if f == nil || opts.NumCtx < 0 || parallel < 1 {
		return e
	}
	kv := f.KV()
	context := uint64(opts.NumCtx)
	if trained := kv.ContextLength(); context == 0 || (trained > 0 && context > trained) {
		context = trained
	}
	if context == 0 {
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
	if context > math.MaxUint32 {
		return e
	}
	role := targetOnly
	if d.model != nil {
		role = targetWithSidecar
		e.Weights = vramAdd(e.Weights, d.model.FileSize())
		if d.kind == "" && (opts.SpeculativeType == "" || opts.SpeculativeType == "auto") &&
			d.model.KV().Has("block_count") && d.model.KV().Has("attention.head_count") {
			// A plain sidecar replaces embedded MTP before sizing target
			// rollback. Resolve only this estimate's copy of the plan.
			d.kind = draftTypeSimple
		}
	}
	if d.kind != "" && (opts.SpeculativeType == "" || opts.SpeculativeType == "auto") {
		opts.SpeculativeType = d.kind
	}
	if !e.addModelCache(kv, opts, parallel, context, initialContext, role) {
		return e
	}
	if d.model != nil {
		// Unknown auxiliary layouts still contribute their file size.
		// Native fit measures shared weights and the final allocation.
		kv := d.model.KV()
		switch d.kind {
		case draftTypeMTP:
			if (embeddedMTPLayout(kv.Architecture()) || kv.Architecture() == NemoChonkArchitecture) &&
				!e.addModelCache(kv, opts, parallel, context, context, externalMTP) {
				return e
			}
		case draftTypeDFlash, draftTypeDFlash2, draftTypeDSpark, draftTypeEagle3, draftTypeSimple:
			draftOpts := opts
			if d.kind == draftTypeDFlash2 {
				// Mirror the separate physical batch selected for the assistant.
				// The logical upper bound still comes from the target context.
				draftOpts.NumUbatch = 256
				if raw := gpuNativeEnvironment(opts, "LLAMA_ARG_SPEC_DRAFT_N_UBATCH"); raw != "" {
					n, err := strconv.ParseUint(raw, 10, 31)
					if err != nil {
						return e
					}
					draftOpts.NumUbatch = int(n)
					if n == 0 {
						draftOpts.NumUbatch = opts.NumUbatch
					}
				}
			}
			if !e.addModelCache(kv, draftOpts, parallel, context, context, externalDraft) {
				return e
			}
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

type cacheRole uint8

const (
	targetOnly cacheRole = iota
	targetWithSidecar
	externalMTP
	externalDraft
)

func (e *ServerVRAMEstimate) addModelCache(kv *gguf.Metadata, opts api.Options, parallel int, context, initialContext uint64, role cacheRole) bool {
	arch := kv.Architecture()
	if role == externalMTP {
		opts.SpeculativeType = draftTypeMTP
	}
	layers, mtpLayers, headOverride, ok := estimateMemoryLayers(kv)
	if !ok {
		return false
	}
	trunkLayers := layers - mtpLayers
	if opts.DraftNumPredict <= 0 || (opts.SpeculativeType != "" && opts.SpeculativeType != "auto" && opts.SpeculativeType != draftTypeMTP) {
		mtpLayers = 0
	}
	var firstLayer uint64
	switch role {
	case targetOnly:
		if mtpLayers > 0 {
			opts.SpeculativeType = draftTypeMTP // reserve rollback even for tensor-only legacy heads
		}
	case targetWithSidecar:
		mtpLayers = 0 // a selected external draft replaces the embedded head
	case externalMTP:
		// Count the prediction layers only. NemoChonk can describe either
		// just the paired head or the full layout including its trunk.
		if kv.Architecture() == NemoChonkArchitecture {
			mtpLayers = kv.Uint("nextn_predict_layers")
			if mtpLayers > layers {
				return false
			}
			trunkLayers = layers - mtpLayers
		}
		if mtpLayers == 0 {
			return false
		}
		firstLayer = trunkLayers
	}
	swaPattern, swaContext, ok := estimatedSwaContext(kv, layers, context, parallel, opts)
	if !ok {
		return false
	}
	e.BatchDependent = e.BatchDependent || swaPattern != nil
	// A single GGUF key can describe all layers or an entire vector. Look
	// them up once per plan, including when the layer is repeated by Looped.
	qwen4 := arch == "qwen4exp"
	looped := role != externalMTP && qwen4 && opts.RunnerEnv["WILDLLAMA_QWEN4_LOOP"] == "t3"
	if looped && (trunkLayers != 40 || kv.Uint("hyper_connection.count") != 4) {
		return false
	}
	if arch == MuseGlimmerArchitecture {
		// The companion runtime allocates the global cache in full at startup.
		initialContext = context
	}
	nemo := arch == NemoChonkArchitecture
	var indexWidth, indexRows uint64
	if nemo {
		// This runner reserves all rows on load, including one extra key
		// per token for sparse attention, regardless of KV growth settings.
		initialContext = context
		indexWidth, indexRows = kv.Uint("attention.indexer.key_length"), 1
		if indexWidth == 0 {
			return false
		}
	} else if qwen4 {
		indexWidth, indexRows, ok = qwen4IndexLayout(kv, layers)
		if !ok {
			return false
		}
	}
	recurrence := kv.KeyValue("attention.recurrent_layers")
	// A legacy file's recurrence mask describes its original trunk. The
	// translated prediction layers are always attention layers.
	recurrenceLayers := layers
	if trunkLayers == kv.BlockCount() {
		recurrenceLayers = trunkLayers
	}
	interval, ok := optionalMemoryDimension(kv, "full_attention_interval", 4)
	if !ok && !recurrence.Valid() && qwenMTPLayout(arch) {
		return false
	}
	dims := attentionDimensions{
		heads: kv.KeyValue("attention.head_count").Value, kvHeads: kv.KeyValue("attention.head_count_kv").Value,
		key: kv.KeyValue("attention.key_length").Value, value: kv.KeyValue("attention.value_length").Value,
		embedding: kv.EmbeddingLength(), kvHeadOverride: headOverride,
	}
	switch arch {
	case "glm4moelite":
		// handle_glm4moelite translates the published per-head layout to
		// DeepSeek2 MLA, folding every head into a single latent and RoPE row.
		rank, rope := kv.Uint("attention.kv_lora_rank"), kv.Uint("rope.dimension_count")
		if kv.Uint("attention.key_length") == 0 || rank == 0 || rope == 0 || vramAdd(rank, rope) > math.MaxUint32 {
			return false
		}
		dims.kvHeadOverride, dims.mlaKeyLength = 1, rank+rope
	case "deepseek2":
		// llama_hparams::is_mla requires both nonzero decompressed dimensions.
		// Legacy files without these fields retain separate K and V banks.
		k, kOK := optionalMemoryDimension(kv, "attention.key_length_mla", 0)
		v, vOK := optionalMemoryDimension(kv, "attention.value_length_mla", 0)
		if !kOK || !vOK || (k == 0) != (v == 0) {
			return false
		}
		if k != 0 {
			dims.mlaKeyLength = kv.Uint("attention.key_length")
			if dims.mlaKeyLength == 0 || dims.mlaKeyLength > math.MaxUint32 {
				return false
			}
		}
	}
	uniform := dims.uniform()
	var cachedRow uint64
	pooling := kv.Has("pooling_type") && !kv.Bool("attention.causal", true)
	var recurrent uint64
	var layout cacheRowLayout
	if role != externalMTP && role != externalDraft {
		k, v := resolvedKVCacheTypes(opts, arch)
		layout = newCacheRowLayout(k, v, indexWidth, indexRows)
	}
	for layer := firstLayer; layer < trunkLayers+mtpLayers; layer++ {
		if layer == trunkLayers || (role == externalDraft && layer == 0) {
			// Native draft caches have independent types (F16 by default),
			// share the target context length, and do not support KV growth.
			k := strings.ToLower(gpuNativeEnvironment(opts, "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K"))
			v := strings.ToLower(gpuNativeEnvironment(opts, "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V"))
			layout = newCacheRowLayout(k, v, indexWidth, indexRows)
			cachedRow = 0 // draft and target may use different storage formats
			initialContext = context
		}
		copies := layerStateCopies(layer, looped)
		isMTP := layer >= trunkLayers
		recr, ok := false, true
		if nemo {
			heads, present := dims.kvHeads.LayerUint(layer, layers)
			recr, ok = heads == 0, present && heads <= 1 && (!isMTP || heads == 1)
		} else if !isMTP {
			recr, ok = estimatedRecurrentLayer(arch, recurrence, interval, layer, recurrenceLayers)
		}
		if !ok {
			return false
		}
		if recr {
			recurrent += copies
			continue
		}
		// Noncausal pooling reads the complete input rather than retaining KV.
		if pooling {
			continue
		}
		row := cachedRow
		if row == 0 {
			row, ok = dims.row(layout, layer, layers)
			if !ok {
				return false
			}
			if uniform {
				cachedRow = row
			}
		}
		if copies != 1 {
			row = vramMul(row, copies)
		}
		committedContext := initialContext
		// FP8 preference can only shrink a configured bank. Its original size
		// covers both the preferred storage and a backend capability fallback.
		layerContext := context
		if swaPattern != nil && swaPattern[layer] {
			layerContext, committedContext = swaContext, swaContext
		}
		full := vramMul(row, layerContext)
		committed := full
		if committedContext != layerContext {
			committed = vramMul(row, committedContext)
		}
		e.WorstCaseKV = vramAdd(e.WorstCaseKV, full)
		e.InitialKV = vramAdd(e.InitialKV, committed)
	}
	if recurrent > 0 {
		bytes, ok := estimateRecurrentBytes(kv, recurrent, uint64(parallel), opts)
		if !ok {
			return false
		}
		e.Recurrent = vramAdd(e.Recurrent, bytes)
	}
	return true
}

// Matches llama_kv_cache_iswa: only the full-attention layers retain the entire
// context. Window caches include a physical batch and 256-cell padding per stream.
func estimatedSwaContext(kv *gguf.Metadata, layers, context uint64, parallel int, opts api.Options) ([]bool, uint64, bool) {
	if arch := kv.Architecture(); arch != "spark2_5" && arch != MuseGlimmerArchitecture && (arch != "dflash" || kv.Uint("attention.sliding_window") == 0) {
		return nil, context, true
	}
	window, ok := kv.UintOK("attention.sliding_window")
	pattern, _ := kv.KeyValue("attention.sliding_window_pattern").Any().([]bool)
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

func embeddedMTPLayout(arch string) bool {
	return qwenMTPLayout(arch) || arch == "deepseek2" || arch == "glm4moelite"
}

func qwenMTPLayout(arch string) bool {
	switch arch {
	case "qwen35", "qwen35moe", "qwen3next", "qwen4exp":
		return true
	}
	return false
}

// Defaults are only for absent fields. Treating malformed GGUF dimensions
// as zero can make a partial cache allocation look like a valid fit.
func optionalMemoryDimension(kv *gguf.Metadata, key string, fallback uint64) (uint64, bool) {
	if n, ok := kv.UintOK(key); ok {
		return n, true
	}
	return fallback, !kv.Has(key)
}

func estimateMemoryLayers(kv *gguf.Metadata) (layers, mtp, headOverride uint64, ok bool) {
	layers = kv.BlockCount()
	if layers == 0 || layers > 4096 {
		return 0, 0, 0, false
	}
	arch := kv.Architecture()
	if !embeddedMTPLayout(arch) {
		return layers, 0, 0, true
	}
	mtp, ok = optionalMemoryDimension(kv, "nextn_predict_layers", 0)
	if !ok {
		return 0, 0, 0, false
	}
	switch arch {
	case "qwen35", "qwen35moe":
		layers, mtp, headOverride = qwen35CacheLayout(kv, layers, mtp)
	case "qwen3next":
		if table, ok := kv.KeyValue("attention.head_count_kv").Any().([]uint32); ok {
			for name := range kv.TensorTypes() {
				if strings.HasSuffix(name, ".ssm_dt") {
					headOverride = collapsedKVHeads(table, 0)
					break
				}
			}
		}
	}
	return layers, mtp, headOverride, layers <= 4096 && mtp < layers
}

// Mirror collapse_u32_array_to_max in llama-ollama-compat.cpp. Only a
// recognized legacy layout replaces the per-layer table with a scalar.
func collapsedKVHeads(table []uint32, fallback uint64) uint64 {
	var heads uint64
	for _, n := range table {
		heads = max(heads, uint64(n))
	}
	if heads == 0 {
		return fallback
	}
	return heads
}

// Mirror apply_qwen35_text_fixes in llama-ollama-compat.cpp. Published files
// can store MTP outside the block table and a KV head count per trunk layer.
// The loader appends the prediction layers and uses one KV width throughout.
func qwen35CacheLayout(kv *gguf.Metadata, layers, mtp uint64) (uint64, uint64, uint64) {
	compat := kv.Has("vision.block_count") || kv.Has("image_token_id") ||
		kv.Has("ssm.v_head_reordered") || kv.Has("rope.mrope_interleaved")
	var legacy uint64
	for name := range kv.TensorTypes() {
		if strings.HasPrefix(name, "v.") {
			compat = true
		}
		if !strings.HasPrefix(name, "mtp.") {
			continue
		}
		legacy = max(legacy, 1)
		if rest, ok := strings.CutPrefix(name, "mtp.layers."); ok {
			index, suffix, _ := strings.Cut(rest, ".")
			if n, err := strconv.ParseUint(index, 10, 32); err == nil && suffix != "" {
				legacy = max(legacy, n+1)
			}
		}
	}
	var heads uint64
	if compat || legacy > 0 {
		if table, ok := kv.KeyValue("attention.head_count_kv").Any().([]uint32); ok {
			heads = collapsedKVHeads(table, 2)
		}
	}
	if legacy == 0 {
		return layers, mtp, heads
	}
	var trunk uint64
	for name := range kv.TensorTypes() {
		rest, ok := strings.CutPrefix(name, "blk.")
		if !ok {
			continue
		}
		if strings.Contains(name, ".nextn.") {
			return layers, mtp, heads // native heads take precedence
		}
		index, _, ok := strings.Cut(rest, ".")
		if n, err := strconv.ParseUint(index, 10, 32); ok && err == nil {
			trunk = max(trunk, n+1)
		}
	}
	if trunk == 0 {
		trunk = layers
	}
	return vramAdd(trunk, legacy), legacy, heads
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
	// Companion engines resolve each bank first, before the optional FP8 preference.
	common := gpuNativeEnvironment(opts, "OLLAMA_KV_CACHE_TYPE")
	if common != "" && nativeEngineDirectory(architecture) == "" {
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

// Resolve formats and Qwen4 index padding once per bank, even when
// the per-layer head widths differ. Unknown formats remain invalid.
type cacheRowLayout struct {
	kBlock, kSize, vBlock, vSize, indexBytes uint64
}

func newCacheRowLayout(k, v string, indexWidth, indexRows uint64) cacheRowLayout {
	var l cacheRowLayout
	l.kBlock, l.kSize = kvBlockLayout(k)
	l.vBlock, l.vSize = kvBlockLayout(v)
	if indexRows > 0 {
		block, size := l.kBlock, l.kSize
		if indexRows > 1 && block > 1 && indexWidth%block != 0 {
			block, size = kvBlockLayout("f16")
		}
		l.indexBytes = vramMul(indexRows, kvRowBytes(indexWidth, block, size))
	}
	return l
}

func (l cacheRowLayout) bytes(heads, k, v uint64) uint64 {
	key := kvRowBytes(vramMul(heads, k), l.kBlock, l.kSize)
	value := key
	if k != v || l.kBlock != l.vBlock || l.kSize != l.vSize {
		value = kvRowBytes(vramMul(heads, v), l.vBlock, l.vSize)
	}
	return vramAdd(key, value, l.indexBytes)
}

func kvRowBytes(values, block, size uint64) uint64 {
	if block == 0 || values == math.MaxUint64 {
		return math.MaxUint64
	}
	switch block {
	case 1:
		return vramMul(values, size)
	case 32:
		if values > math.MaxUint64-31 {
			return math.MaxUint64
		}
		return vramMul((values+31)/32, size)
	default:
		rounded := vramRoundUp(values, block)
		if rounded == math.MaxUint64 {
			return math.MaxUint64
		}
		return vramMul(rounded/block, size)
	}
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

type attentionDimensions struct {
	heads, kvHeads, key, value gguf.Value
	embedding                  uint64
	kvHeadOverride             uint64
	mlaKeyLength               uint64
}

// Only reuse the unscaled row. Recurrence, SWA and Looped multiplicity
// still apply per layer, even for a model with identical head dimensions.
func (d *attentionDimensions) uniform() bool {
	for _, field := range [...]gguf.Value{d.heads, d.kvHeads, d.key, d.value} {
		switch field.Any().(type) {
		case nil, uint32, int32, uint64, int64, uint16, int16, uint8, int8:
		default:
			return false
		}
	}
	return true
}

func (d *attentionDimensions) row(layout cacheRowLayout, layer, layers uint64) (uint64, bool) {
	heads, ok := d.heads.LayerUint(layer, layers)
	if !ok {
		return 0, false
	}
	kvHeads := heads
	if d.kvHeadOverride != 0 {
		kvHeads = d.kvHeadOverride
	} else if d.kvHeads.Any() != nil {
		kvHeads, ok = d.kvHeads.LayerUint(layer, layers)
	}
	if !ok || kvHeads == 0 {
		return 0, ok
	}
	if heads == 0 {
		return 0, false
	}
	if d.mlaKeyLength != 0 {
		// llama_kv_cache allocates only K for absorbed MLA.
		return kvRowBytes(vramMul(kvHeads, d.mlaKeyLength), layout.kBlock, layout.kSize), true
	}
	var key, value uint64
	if d.key.Any() == nil || d.value.Any() == nil {
		if d.embedding%heads != 0 {
			return 0, false
		}
		key, value = d.embedding/heads, d.embedding/heads
	}
	if d.key.Any() != nil {
		if key, ok = d.key.LayerUint(layer, layers); !ok {
			return 0, false
		}
	}
	if d.value.Any() != nil {
		if value, ok = d.value.LayerUint(layer, layers); !ok {
			return 0, false
		}
	}
	if key == 0 || value == 0 {
		return 0, false
	}
	return layout.bytes(kvHeads, key, value), true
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
	conv, convOK := optionalMemoryDimension(kv, "ssm.conv_kernel", 0)
	groups, groupsOK := optionalMemoryDimension(kv, "ssm.group_count", 0)
	if !convOK || !groupsOK {
		return 0, false
	}
	if conv > 0 {
		conv--
	}
	r := vramMul(conv, vramAdd(inner, vramMul(2, groups, state)))
	s := vramMul(state, inner)
	if kv.Architecture() == NemoChonkArchitecture {
		// llama_hparams::n_embd_r/s with three Householder updates.
		q := vramMul(groups, state)
		if q == 0 || conv == 0 {
			return 0, false
		}
		r = vramMul(conv, vramAdd(q, vramMul(3, vramAdd(q, inner))))
		s = vramMul(state, q)
	}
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
	case draftTypeMTP, draftTypeEagle3, draftTypeDFlash, draftTypeDFlash2, draftTypeDSpark:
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
		high, low := bits.Mul64(result, value)
		if high != 0 {
			return math.MaxUint64
		}
		result = low
	}
	return result
}

func vramRoundUp(value, alignment uint64) uint64 {
	if rem := value % alignment; rem != 0 {
		return vramAdd(value, alignment-rem)
	}
	return value
}
