package llm

import (
	"bytes"
	"encoding/json"
	"time"

	"github.com/ollama/ollama/api"
)

// currentGPUBytesLocked updates a buffer-log estimate when the native allocator
// total is unavailable. The target counter replaces all its KV banks together,
// including the indexer. Recurrent state, weights and expert caches stay live.
func (s *llamaServerRunner) currentGPUBytesLocked(initial uint64) uint64 {
	if s.output == nil || s.output.kvCommitted == nil {
		return initial
	}
	initial -= min(initial, s.output.totals.targetGPUKV)
	return vramAdd(initial, s.output.kvCommitted.GPUBytes)
}

// Both native counters are aggregates. Only a single GPU can be assigned
// the entire observation without guessing how its pages are distributed.
func (s *llamaServerRunner) deviceBytesLocked(name string, managed uint64, observed bool) uint64 {
	if len(s.gpus) != 1 {
		return s.vramByDevice[name]
	}
	if observed {
		return managed
	}
	// A single selected GPU can be renumbered as CUDA0 in the child.
	return s.currentGPUBytesLocked(max(s.memGPU, s.vramByDevice[name]))
}

// Caller holds memoryMu. A measured target commitment replaces the startup
// KV buffer size, including when all of its host pages have been reclaimed.
func (s *llamaServerRunner) hostContextMemoryLocked() (initial, current uint64) {
	if s.output == nil {
		return 0, 0
	}
	totals := &s.output.totals
	initial = vramAdd(totals.host.KVBytes, totals.host.RecurrentBytes)
	if committed := s.output.kvCommitted; committed != nil {
		return initial, vramAdd(committed.HostBytes, totals.draftHostKV, totals.host.RecurrentBytes)
	}
	return initial, initial
}

// observeKVCommitmentLocked accepts only the framed native target-context
// event. Explicit zero counters are valid; absent counters are not observations.
// The caller holds runner.memoryMu, including during reset and snapshot reads.
func (w *memoryParsingWriter) observeKVCommitmentLocked(line []byte) bool {
	const marker = "wildllama_activity "
	if !bytes.HasPrefix(line, []byte(marker)) {
		return false
	}
	var event struct {
		Kind          string  `json:"kind"`
		Scope         string  `json:"scope"`
		GPUBytes      *uint64 `json:"gpu_bytes"`
		HostBytes     *uint64 `json:"host_bytes"`
		CapacityBytes *uint64 `json:"capacity_bytes"`
	}
	if json.Unmarshal(line[len(marker):], &event) != nil || event.Kind != "kv_memory" {
		return false
	}
	if event.Scope != "target" || event.GPUBytes == nil || event.HostBytes == nil || event.CapacityBytes == nil {
		return true
	}
	gpu, host, capacity := *event.GPUBytes, *event.HostBytes, *event.CapacityBytes
	if gpu > ^uint64(0)-host {
		return true
	}
	w.kvCommitted = &api.RuntimeKVCommitment{
		GPUBytes: gpu, HostBytes: host, CapacityBytes: capacity,
		ObservedAt: time.Now().UnixMilli(), Source: "native_context",
	}
	return true
}
