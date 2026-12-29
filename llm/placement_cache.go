package llm

import (
	"crypto/sha256"
	"encoding/json"
	"os"
	"slices"
	"strings"
	"sync"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/ml"
)

type placementObservation struct {
	bytes   uint64
	used    uint64
	sources gguf.SourceSnapshot
}

var placements = struct {
	sync.Mutex
	clock   uint64
	entries map[[32]byte]placementObservation
}{entries: make(map[[32]byte]placementObservation)}

func placementKey(path string, model *gguf.Model, opts api.Options, devices []ml.DeviceInfo, parallel int, config LlamaServerConfig) [32]byte {
	if trained := int(model.KV().ContextLength()); trained > 0 && opts.NumCtx > trained {
		opts.NumCtx = trained
	}
	var gpu []any
	for _, device := range devices {
		// The same device can use different backend builds (e.g. CUDA 12
		// and 13). Keep the ordered search path, as ml.ByLibrary does.
		gpu = append(gpu, []any{device.DeviceID, device.LibraryPath, device.TotalMemory, device.Driver(), device.Compute()})
	}
	var environment []string
	for _, entry := range os.Environ() {
		key, _, _ := strings.Cut(entry, "=")
		if strings.HasPrefix(key, "LLAMA_ARG_") || strings.HasPrefix(key, "GGML_") || key == "OLLAMA_FLASH_ATTENTION" || key == "OLLAMA_KV_CACHE_TYPE" || key == "WILDLLAMA_FP8_KV" {
			environment = append(environment, entry)
		}
	}
	slices.Sort(environment)
	var modified int64
	if info, err := os.Stat(path); err == nil {
		modified = info.ModTime().UnixNano()
	}
	encoded, _ := json.Marshal([]any{path, modified, opts.Runner, opts.HostKVRecovery, gpu, parallel, config, environment})
	return sha256.Sum256(encoded)
}

func ObservedServerVRAM(path string, model *gguf.Model, opts api.Options, devices []ml.DeviceInfo, parallel int, config LlamaServerConfig) (uint64, bool) {
	// Mirror rememberPlacement before enumerating the process environment,
	// statting the file and serializing a key that can never be a hit.
	if parallel != 1 || opts.HostKVRecovery || len(devices) == 0 || config.DraftModelPath != "" || config.EnableMTP || model.KV().ExpertCount() != 0 {
		return 0, false
	}
	if initial, err := api.ResolveKVCacheInitialTokens(opts); err != nil || initial > 0 {
		// A load-time observation of growing KV is not an upper bound on its
		// later commitment. Keep admission nominal until native eligibility and
		// a lifetime resource reservation can be proven by the scheduler.
		return 0, false
	}
	key := placementKey(path, model, opts, devices, parallel, config)
	placements.Lock()
	defer placements.Unlock()
	entry, ok := placements.entries[key]
	// A reloaded GGUF may have replaced any part, including a same-size
	// replacement with the original timestamp. Match the validated handles.
	if !ok || !entry.sources.Equal(model.Sources()) {
		return 0, false
	}
	placements.clock++
	entry.used = placements.clock
	placements.entries[key] = entry
	return entry.bytes, true
}

func (s *llamaServerRunner) rememberPlacement() {
	if initial, err := api.ResolveKVCacheInitialTokens(s.launch.opts); err != nil || initial > 0 {
		return
	}
	if s.launch.numParallel != 1 || s.launch.modelExperts != 0 || len(s.launch.projectors) != 0 || s.launch.draftType != "" ||
		s.launch.config.DraftModelPath != "" || s.launch.config.EnableMTP || s.launch.forceNoMMProjOffload || s.launch.opts.HostKVRecovery {
		return
	}
	s.memoryMu.RLock()
	managed, _ := s.status.managedVRAM()
	bytes := max(s.memGPU, managed)
	_, host := s.hostContextMemoryLocked()
	full := s.totalLayers > 0 && s.gpuLayers >= s.totalLayers && s.gpuLayerOverflow == 0 && s.moeRAMWeightLimit == 0 && !s.memHostExperts && host == 0
	s.memoryMu.RUnlock()
	if !full || bytes == 0 || len(s.launch.gpus) == 0 {
		return
	}
	// Keep allocator headroom; uncertain and partial placements use the old estimate.
	bytes = vramAdd(bytes, max(uint64(64<<20), bytes/10))
	key := placementKey(s.modelPath, s.metadata, s.launch.opts, s.launch.gpus, s.launch.numParallel, s.launch.config)
	placements.Lock()
	defer placements.Unlock()
	placements.clock++
	placements.entries[key] = placementObservation{bytes: bytes, used: placements.clock, sources: s.metadata.Sources()}
	if len(placements.entries) > 64 {
		var oldest [32]byte
		age := ^uint64(0)
		for key, entry := range placements.entries {
			if entry.used < age {
				oldest, age = key, entry.used
			}
		}
		delete(placements.entries, oldest)
	}
}
