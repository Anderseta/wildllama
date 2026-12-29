package llm

import (
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/ml"
)

// The file name and the model family don't identify the packed tensor layout.
// A mixed file can contain regular F16 projections alongside TQ1_G matrices.
func hasTernaryGains(md *gguf.Metadata) bool {
	for _, kind := range md.TensorTypes() {
		if kind == gguf.TensorTypeTQ1_G {
			return true
		}
	}
	return false
}

// Both the per-runner allocation limit and device headroom must fit.
// Subtracting the system reserve from the profile limit would count it twice.
func ternaryVRAMBudget(opts api.Options, gpu ml.DeviceInfo) uint64 {
	free := unreservedVRAM(gpu)
	if limit := opts.GPUVRAMLimitMiB; limit != nil && *limit > 0 {
		free = min(free, vramMul(uint64(*limit), bytesPerMiB))
	}
	return free
}

// On a crowded discrete GPU, shrink only the scratch batch. Native fit still
// owns layer placement. User-selected physical batches and context are retained.
// The GGUF byte count is a conservative proxy for the packed weights: the
// host embedding frees space for KV, the adapter and temporary compute buffers.
func ternaryLaunchOptions(opts api.Options, devices []ml.DeviceInfo, bytes uint64) api.Options {
	if len(devices) != 1 || devices[0].Integrated || !strings.EqualFold(devices[0].Library, "cuda") ||
		opts.NumGPU == 0 || opts.NumBatch < 0 || opts.NumUbatch > 0 ||
		gpuNativeEnvironment(opts, "LLAMA_ARG_UBATCH") != "" || bytes == 0 {
		return opts
	}
	free := ternaryVRAMBudget(opts, devices[0])
	limit := 0
	switch {
	case free < vramAdd(bytes, 96<<20):
		limit = 256
	case free < vramAdd(bytes, 512<<20):
		limit = 384
	}
	if limit > 0 {
		opts.NumUbatch = min(physicalGenerationBatch(opts), limit)
	}
	return opts
}

// PrepareDraftForDevices resolves the optional assistant for both placement and
// launch. For packed Muse targets, avoid evicting fast target layers merely to
// speculate. An explicit draft-dflash2 profile may still choose host offload.
func (config *LlamaServerConfig) PrepareDraftForDevices(f *gguf.Model, opts api.Options, devices []ml.DeviceInfo, parallel int) (DraftPlan, error) {
	plan, err := config.PrepareDraft(f, opts)
	if err != nil || plan.kind != draftTypeDFlash2 || (opts.SpeculativeType != "auto" && opts.SpeculativeType != "") ||
		f == nil || !hasTernaryGains(f.KV()) {
		return plan, err
	}
	estimate := plan.EstimateServerVRAM("", f, opts, parallel)
	if !ternaryAssistantFits(estimate, devices, opts, parallel, f.KV().BlockCount()+1) {
		config.DraftModelPath, config.DraftModelShardPaths, config.DraftRevision = "", nil, ""
		config.EnableMTP = false
		return DraftPlan{}, nil
	}
	return plan, nil
}

func ternaryAssistantFits(estimate ServerVRAMEstimate, devices []ml.DeviceInfo, opts api.Options, parallel int, layers uint64) bool {
	if !estimate.Valid || len(devices) != 1 || parallel != 1 || devices[0].Integrated ||
		!strings.EqualFold(devices[0].Library, "cuda") || (opts.NumGPU >= 0 && uint64(opts.NumGPU) < layers) {
		return false
	}
	// The estimate includes both sets of weights and caches. Leave room for
	// draft features, verification buffers, adapters and the desktop.
	required := vramAdd(estimate.Total(), LlamaServerBatchMemory(physicalGenerationBatch(opts)), 512<<20)
	return ternaryVRAMBudget(opts, devices[0]) >= required
}

// Older Muse checkpoints have different controls. Only advertise named efforts
// when the installed chat template can actually consume them.
func MuseGlimmerEffort(arch, template string) bool {
	return arch == MuseGlimmerArchitecture && strings.Contains(template, "reasoning_effort") && strings.Contains(template, "xhigh")
}

// The primary engine accepts Qwen's selector head as draft-dflash. Do not
// change that contract just because both files have architecture "dflash".
func isMuseDFlash2(f *gguf.Model) bool {
	if f.KV().Architecture() != "dflash" || !f.Tensors().Has("selector_hidden.weight") || f.Tensors().Has("markov_w1.weight") {
		return false
	}
	for _, key := range []string{"general.base_model.0.name", "general.name", "general.base_model.0.repo_url"} {
		name := strings.ToLower(f.KV().String(key))
		if strings.Contains(strings.NewReplacer("-", "", "_", "", " ", "").Replace(name), "museglimmer") {
			return true
		}
	}
	return false
}

var museRevision = regexp.MustCompile(`(?i)muse[ _-]*glimmer[ _-]*v?([0-9]+[.][0-9]+)(?:\b|_)`)

func museVersion(m *gguf.Metadata) string {
	for _, key := range []string{"general.name", "general.base_model.0.name", "general.base_model.0.repo_url"} {
		if groups := museRevision.FindStringSubmatch(m.String(key)); len(groups) == 2 {
			return groups[1]
		}
	}
	return ""
}

// ValidateMuseAssistant checks the same metadata during import and before inference.
func ValidateMuseAssistant(target *gguf.Metadata, draft *gguf.Model, n int) error {
	if target == nil || draft == nil || target.Architecture() != MuseGlimmerArchitecture || !isMuseDFlash2(draft) {
		return fmt.Errorf("Muse Glimmer DFlash-2 requires the corresponding Muse Glimmer target and assistant")
	}
	t, d := target, draft.KV()
	if a, b := museVersion(t), museVersion(d); a != "" && b != "" && a != b {
		return fmt.Errorf("Muse Glimmer %s cannot use a DFlash-2 assistant for Muse Glimmer %s", a, b)
	}
	rank := d.Uint("selector_rank")
	if rank == 0 || d.EmbeddingLength() == 0 || d.EmbeddingLength() != t.EmbeddingLength() || d.Uint("selector_top_k") == 0 ||
		d.Uint("block_size") < 2 || d.BlockCount() == 0 || d.BlockCount() > t.BlockCount() {
		return fmt.Errorf("incompatible Muse Glimmer DFlash-2 assistant dimensions")
	}
	// Compare only GGUF headers, even for very large target vocabularies.
	// The assistant borrows the target token embedding and output layer.
	width := d.EmbeddingLength()
	matrix := func(shape []uint64, rows, cols uint64) bool {
		if len(shape) < 2 || shape[0] != rows || shape[1] != cols {
			return false
		}
		// GGUF writers may retain trailing unit dimensions.
		for _, dim := range shape[2:] {
			if dim != 1 {
				return false
			}
		}
		return true
	}
	shape := func(name string) []uint64 {
		for _, tensor := range draft.Tensors().Items(name) {
			if tensor.Name == name {
				return tensor.Shape
			}
		}
		return nil
	}
	if d.BlockCount() > math.MaxUint64/width || !matrix(shape("selector_hidden.weight"), width, rank) ||
		!matrix(shape("fc.weight"), d.BlockCount()*width, width) {
		return fmt.Errorf("incompatible Muse Glimmer DFlash-2 feature projection")
	}
	// Metadata-only targets may omit the embedding tensor. Both selector
	// tables still have to address the same vocabulary.
	pre := shape("selector_predecessor.weight")
	if len(pre) < 2 || !matrix(pre, rank, pre[1]) || d.Uint("selector_top_k") > pre[1] ||
		!matrix(shape("selector_successor.weight"), rank, pre[1]) {
		return fmt.Errorf("incompatible Muse Glimmer DFlash-2 vocabulary")
	}
	// A tied target has no output.weight. An independent output head must
	// accept exactly the same token IDs as the embedding and both tables.
	for _, name := range []string{"token_embd.weight", "output.weight"} {
		for _, tensor := range t.TensorInfos(name) {
			if tensor.Name == name && !matrix(tensor.Shape, width, pre[1]) {
				return fmt.Errorf("incompatible Muse Glimmer DFlash-2 target tensor %s", name)
			}
		}
	}
	indices := d.KeyValue("target_layers")
	var previous uint64
	for i := uint64(0); i < d.BlockCount(); i++ {
		layer, ok := indices.LayerUint(i, d.BlockCount())
		if !ok || layer >= t.BlockCount() || (i > 0 && layer <= previous) {
			return fmt.Errorf("invalid DFlash-2 target layer at index %d", i)
		}
		previous = layer
	}
	if n > 0 && uint64(n) >= d.Uint("block_size") {
		return fmt.Errorf("this DFlash-2 assistant accepts at most %d draft tokens", d.Uint("block_size")-1)
	}
	return nil
}

func (launch llamaServerLaunchConfig) validateMuseOptions(moeArgs []string) error {
	cfg, err := api.ResolveGPUExecution(launch.opts)
	if err != nil {
		return err
	}
	if cfg.Exclusive || cfg.VRAMLimitMiB > 0 || cfg.Diagnostics {
		return fmt.Errorf("Muse Glimmer uses the native fit target; gpu_exclusive, gpu_vram_limit_mib and gpu_diagnostics require the primary engine")
	}
	if len(moeArgs) > 1 && moeArgs[1] != "0" {
		return fmt.Errorf("Muse Glimmer is dense and cannot enforce a MoE weight limit")
	}
	return nil
}

func (launch llamaServerLaunchConfig) setMuseEnvironment(env map[string]string) {
	// The companion reads its environment before the CLI and appends spec
	// types and shards. Only the files selected and checked for this launch
	// may participate, including a profile with no draft or no projector.
	for _, key := range []string{
		"LLAMA_ARG_MODEL", "LLAMA_ARG_MODEL_URL", "LLAMA_ARG_SHARD", "LLAMA_ARG_HF_REPO", "LLAMA_ARG_HF_FILE",
		"LLAMA_ARG_MMPROJ", "LLAMA_ARG_MMPROJ_URL",
		"LLAMA_ARG_SPEC_DRAFT_MODEL", "LLAMA_ARG_SPEC_DRAFT_HF_REPO", "LLAMA_ARG_SPEC_TYPE",
		"LLAMA_ARG_DRAFT_MIN", "LLAMA_ARG_DRAFT_MAX", // removed by the companion
		"WILDLLAMA_MUSE_DRAFT_RESERVED", // set only after accounting for the assistant below
	} {
		env[key] = ""
	}
	// Muse is dense. The companion parses the numeric cache size even for
	// a dense target, where an inherited "auto" would abort startup.
	for _, key := range []string{
		"LLAMA_ARG_CPU_MOE", "LLAMA_ARG_N_CPU_MOE", "LLAMA_ARG_MOE_CACHE_MIB",
		"LLAMA_ARG_MOE_CACHE_FIT", "LLAMA_ARG_MOE_CACHE_CPU_SHARE",
	} {
		env[key] = ""
	}
	value := func(name string) string {
		if env[name] != "" {
			return env[name]
		}
		return gpuNativeEnvironment(launch.opts, name)
	}
	setDefault := func(name, fallback string) {
		if value(name) == "" {
			env[name] = fallback
		}
	}
	// appendBatchArgs already resolved these profile values. Duplicating
	// them in the environment triggers ambiguous override warnings.
	if !launch.embedding {
		if launch.opts.NumBatch > 0 {
			env["LLAMA_ARG_BATCH"] = ""
		}
		if launch.opts.NumBatch > 0 || launch.opts.NumUbatch > 0 {
			env["LLAMA_ARG_UBATCH"] = ""
		}
	}
	setDefault("LLAMA_ARG_IMAGE_MAX_TOKENS", "4096")
	setDefault("WILDLLAMA_MUSE_TOPK", "1")
	setDefault("WILDLLAMA_MUSE_GRID", "1")
	// The partial SWA state costs ~79 MiB per snapshot at batch 256.
	// Keep several recent prompt boundaries without growing to 2.5 GiB.
	setDefault("LLAMA_ARG_CTX_CHECKPOINTS", "8")
	// Only the validated TQ1_G path opts in to CUDA graph capture on SM 6.1.
	// Modern devices retain the upstream policy. CPU and other quants never
	// inherit this internal launch flag.
	env["WILDLLAMA_TQ1G_GRAPHS"] = ""
	if launch.ternaryGains {
		if len(launch.gpus) == 1 && launch.opts.NumGPU != 0 {
			gpu := launch.gpus[0]
			if strings.EqualFold(gpu.Library, "cuda") && gpu.ComputeMajor == 6 && gpu.ComputeMinor == 1 {
				env["WILDLLAMA_TQ1G_GRAPHS"] = "1"
			}
		}
		setDefault("LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT", "4096")
	}
	if launch.opts.DraftNumPredict <= 0 || launch.config.DraftModelPath == "" {
		return
	}
	// Native draft placement is independent of the target's -ngl flag.
	if launch.opts.NumGPU == 0 {
		env["LLAMA_ARG_N_GPU_LAYERS_DRAFT"] = "0"
		return
	}
	if launch.draftType != draftTypeDFlash2 || len(launch.gpus) != 1 || !strings.EqualFold(launch.gpus[0].Library, "cuda") {
		return
	}
	// The selector supplies q to the target verifier. Keep its own small
	// sliding cache in F16: the native DFlash context cannot use target FP8.
	setDefault("LLAMA_ARG_SPEC_DRAFT_SAMPLING", "probabilistic")
	setDefault("LLAMA_ARG_SPEC_DRAFT_N_UBATCH", "256")
	// Only this GPU runner should give up idle host cycles during CUDA
	// work. Do not change global thread policy or CPU-only inference.
	if launch.numParallel <= 1 {
		setDefault("OMP_WAIT_POLICY", "PASSIVE")
		setDefault("WILDLLAMA_MUSE_BLOCKING", "1")
		if launch.opts.DraftNumPredict == 15 {
			setDefault("WILDLLAMA_MUSE_TREE", "1")
		}
	}
	if launch.opts.NumGPU >= 0 || launch.museDraftBytes == 0 {
		return
	}
	// Native fit probes an isolated assistant without ctx_other and omits
	// its entire footprint. Reserve the GGUF plus its SWA, layer features
	// and compute graph before fitting the target, retaining user headroom.
	raw := value(llamaArgFitTargetEnv)
	if raw == "" {
		raw = "1024" // companion engine default in MiB
	}
	headroom, err := strconv.ParseUint(raw, 10, 32)
	if err != nil {
		return // preserve multi-device lists and native validation
	}
	reserve := vramRoundUp(launch.museDraftBytes, 1<<20) >> 20
	reserve = vramAdd(reserve, 384, uint64(max(1, launch.numParallel))*64)
	if launch.numParallel <= 1 && launch.opts.DraftNumPredict == 15 {
		// Keep exact F32 logits on CUDA for ties and raw output readers.
		// 16 rows of up to 256K tokens, accounted before layer placement.
		if value("WILDLLAMA_MUSE_TOPK") == "1" {
			setDefault("WILDLLAMA_MUSE_PACK", "1")
			if value("WILDLLAMA_MUSE_PACK") == "1" {
				reserve = vramAdd(reserve, 16)
			}
		}
	}
	env[llamaArgFitTargetEnv] = strconv.FormatUint(vramAdd(headroom, reserve), 10)
	env["WILDLLAMA_MUSE_DRAFT_RESERVED"] = "1"
	setDefault("LLAMA_ARG_N_GPU_LAYERS_DRAFT", "all")
}
