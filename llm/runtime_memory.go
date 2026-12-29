package llm

import "github.com/ollama/ollama/api"

// RuntimeMemoryReporter is optional; other backends must not invent placement
// from size == size_vram, which can also be an unobserved estimate.
type RuntimeMemoryReporter interface {
	RuntimeMemory() api.RuntimeMemory
}

// PrefillState describes the loaded runner. A follow-up request can use a
// recovered runner even though its profile still has the original settings.
type PrefillState struct {
	Batch      int
	Microbatch int
	HostKV     bool
	Reduced    bool
}

func (s *llamaServerRunner) PrefillState() PrefillState {
	opts := s.launch.opts
	state := PrefillState{HostKV: opts.HostKVRecovery, Reduced: opts.OriginalUbatch != nil}
	// Only causal generation can shrink its physical batch independently.
	if !s.launch.decision && !s.launch.embedding {
		state.Batch = opts.NumBatch
		state.Microbatch = physicalGenerationBatch(opts)
	}
	return state
}

// Rebuild this summary only when native buffers change. Reading the live
// target KV commitment must never overwrite the startup or draft banks.
type bufferTotals struct {
	gpu, host                            api.RuntimeMemoryBuffers
	targetGPUKV, draftHostKV, kvCapacity uint64
	growing, streaming                   bool
}

func (t *bufferTotals) add(key memoryBufferKey, value memoryBuffer, gpu bool) {
	b := &t.host
	if gpu {
		b = &t.gpu
	}
	switch key.kind {
	case "model", "experts":
		b.WeightsBytes = vramAdd(b.WeightsBytes, value.bytes)
		t.streaming = t.streaming || key.kind == "experts"
	case "KV":
		b.KVBytes = vramAdd(b.KVBytes, value.bytes)
		if gpu && !key.draft {
			t.targetGPUKV = vramAdd(t.targetGPUKV, value.bytes)
		} else if !gpu && key.draft {
			t.draftHostKV = vramAdd(t.draftHostKV, value.bytes)
		}
		t.kvCapacity = vramAdd(t.kvCapacity, max(value.bytes, value.capacityBytes))
		t.growing = t.growing || value.growing
	case "RS":
		b.RecurrentBytes = vramAdd(b.RecurrentBytes, value.bytes)
	case "compute", "h_nextn":
		b.ComputeBytes = vramAdd(b.ComputeBytes, value.bytes)
	case "output":
		b.OutputBytes = vramAdd(b.OutputBytes, value.bytes)
	}
}

func (s *llamaServerRunner) RuntimeMemory() api.RuntimeMemory {
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()
	// Use the same order as resetLoadAccounting so a restart cannot mix
	// the previous child's allocation with this child's layer placement.
	managed, observed := s.status.managedVRAM()
	initial, _ := api.ResolveKVCacheInitialTokens(s.options)
	projectorCPU := false
	if len(s.launch.projectors) > 0 {
		projectorCPU, _ = s.launch.mmprojOffloadDisabled()
	}
	result := api.RuntimeMemory{
		Placement: "unknown", LayersObserved: s.layerPlacementObserved,
		GPULayers: s.gpuLayers, TotalLayers: s.totalLayers, OverflowLayers: s.gpuLayerOverflow,
		WeightStreaming:    s.moeRAMWeightLimit > 0,
		AllocatedVRAMBytes: s.memGPU, AllocationSource: "native_logs",
		ContextLength: s.options.NumCtx, KVInitialTokens: min(initial, max(0, s.options.NumCtx)),
		ProjectorOffloadCPU: projectorCPU,
	}
	if observed {
		result.AllocatedVRAMBytes, result.AllocationSource = managed, "cuda_allocator"
	} else {
		result.AllocatedVRAMBytes = s.currentGPUBytesLocked(s.memGPU)
	}
	var draftHostKV uint64
	if s.output != nil {
		result.ProjectorState = s.output.projectorState
		if s.output.projectorProgress != nil {
			progress := *s.output.projectorProgress
			result.ProjectorProgress = &progress
		}
		if result.ProjectorState == "metadata" || result.ProjectorState == "unloaded" || result.ProjectorState == "error" {
			result.ProjectorOffloadCPU = false
		}
		if s.output.kvCommitted != nil {
			committed := *s.output.kvCommitted
			result.KVCommitted = &committed
		}
		totals := &s.output.totals
		result.GPU, result.Host = totals.gpu, totals.host
		result.WeightStreaming = result.WeightStreaming || totals.streaming
		result.KVCapacityBytes, result.KVGrowthObserved = totals.kvCapacity, totals.growing
		draftHostKV = totals.draftHostKV
	}
	// Host mappings for embeddings and pinned I/O exist with full GPU execution.
	// They are not evidence of layer offload, nor are they resident process RAM.
	hostKV := result.Host.KVBytes
	if result.KVCommitted != nil {
		hostKV = vramAdd(result.KVCommitted.HostBytes, draftHostKV)
	}
	if result.LayersObserved && result.TotalLayers > 0 && result.GPULayers == 0 {
		result.Placement = "cpu"
	} else if result.WeightStreaming || s.memHostExperts || result.OverflowLayers > 0 || hostKV > 0 || result.Host.RecurrentBytes > 0 || result.ProjectorOffloadCPU {
		result.Placement = "offload"
	} else if result.LayersObserved && result.TotalLayers > 0 {
		switch {
		case result.GPULayers < result.TotalLayers:
			result.Placement = "offload"
		default:
			result.Placement = "gpu"
		}
	}
	return result
}
