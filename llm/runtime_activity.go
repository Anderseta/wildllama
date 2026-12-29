package llm

import (
	"bytes"
	"encoding/json"
	"math"
	"strings"
	"sync"
	"time"
)

// RuntimeActivity is an observed runner snapshot, shared by its active slots.
// It intentionally contains no prompts, responses, file paths or raw log lines.
type RuntimeActivity struct {
	RequestID                 string `json:"request_id,omitempty"`
	SpeculativeDraftTokens    *int   `json:"speculative_draft_tokens,omitempty"`
	SpeculativeAcceptedTokens *int   `json:"speculative_accepted_tokens,omitempty"`
	SpeculativeObservedAt     int64  `json:"speculative_observed_at,omitempty"`
	speculativeGeneration     uint64
	Phase                     string            `json:"phase"`
	PhaseStartedAt            int64             `json:"phase_started_at"`
	UpdatedAt                 int64             `json:"updated_at"`
	Detailed                  bool              `json:"detailed"`
	Stage                     string            `json:"stage,omitempty"`
	Progress                  *float64          `json:"progress,omitempty"`
	PromptProcessed           *uint64           `json:"prompt_processed,omitempty"`
	PromptTotal               *uint64           `json:"prompt_total,omitempty"`
	GeneratedTokens           *uint64           `json:"generated_tokens,omitempty"`
	TokensPerSecond           *float64          `json:"tokens_per_second,omitempty"`
	Operation                 *RuntimeOperation `json:"operation,omitempty"`
	Memory                    *RuntimeMemory    `json:"memory,omitempty"`
	History                   []RuntimePhase    `json:"history"`
}

// A runner's native log is shared by slots. Attribute it only while one request
// owns the entire observation interval; overlap stays unattributed until idle.
func (w *StatusWriter) beginRuntimeRequest(id string) func() {
	if w == nil {
		return func() {}
	}
	w.activityMu.Lock()
	if w.activeRuntimeRequests == 0 {
		w.activeRuntimeRequestID = id
		w.priorDiagnosticLine = len(w.activityTail) != 0
		w.lastCUDAReservation, w.kvReserveDiagnostic = "", ""
		// A cancelled request can leave the runner in prefill. Start a new
		// interval even when there is no transition in the native phase.
		now := time.Now().UnixMilli()
		a := &w.activity
		a.setPhase("prefill", now)
		a.PhaseStartedAt, a.Stage, a.Progress, a.Operation = now, "", nil, nil
		a.PromptProcessed, a.PromptTotal, a.GeneratedTokens, a.TokensPerSecond = nil, nil, nil, nil
		a.SpeculativeDraftTokens, a.SpeculativeAcceptedTokens, a.SpeculativeObservedAt = nil, nil, 0
	} else {
		w.activeRuntimeRequestID = ""
		w.runtimeRequestsOverlap = true
	}
	w.activeRuntimeRequests++
	w.activityMu.Unlock()
	var once sync.Once
	return func() {
		once.Do(func() {
			w.activityMu.Lock()
			w.activeRuntimeRequests--
			if w.activeRuntimeRequests == 0 {
				w.activeRuntimeRequestID = ""
				w.runtimeRequestsOverlap = false
			}
			w.activityMu.Unlock()
		})
	}
}

type RuntimePhase struct {
	Phase string `json:"phase"`
	At    int64  `json:"at"`
}
type RuntimeOperation struct {
	Name      string `json:"name"`
	Layer     *int32 `json:"layer,omitempty"`
	UpdatedAt int64  `json:"updated_at"`
}
type RuntimeMemory struct {
	RAMBytes       uint64 `json:"ram_bytes"`
	RAMLimitBytes  uint64 `json:"ram_limit_bytes"`
	VRAMBytes      uint64 `json:"vram_bytes"`
	VRAMLimitBytes uint64 `json:"vram_limit_bytes"`
	SSDBytes       uint64 `json:"ssd_bytes"`
	H2DBytes       uint64 `json:"h2d_bytes"`
	UpdatedAt      int64  `json:"updated_at"`
	cudaObserved   bool
}

type weightSample struct{ ram, limit, ssd, h2d uint64 }

type runtimeMemoryEvent struct {
	CacheID        uint64  `json:"cache_id"`
	RAMBytes       *uint64 `json:"ram_bytes"`
	RAMLimitBytes  uint64  `json:"ram_limit_bytes"`
	VRAMBytes      *uint64 `json:"vram_bytes"`
	VRAMLimitBytes uint64  `json:"vram_limit_bytes"`
	SSDBytes       uint64  `json:"ssd_bytes"`
	H2DBytes       uint64  `json:"h2d_bytes"`
}

type runtimeEvent struct {
	Kind            string              `json:"kind"`
	Phase           string              `json:"phase"`
	Stage           string              `json:"stage"`
	Progress        *float64            `json:"progress"`
	PromptProcessed *uint64             `json:"prompt_processed"`
	PromptTotal     *uint64             `json:"prompt_total"`
	GeneratedTokens *uint64             `json:"generated_tokens"`
	TokensPerSecond *float64            `json:"tokens_per_second"`
	Name            string              `json:"name"`
	Layer           *int32              `json:"layer"`
	Memory          *runtimeMemoryEvent `json:"memory"`
}

func runtimePhaseAllowed(phase string) bool {
	switch phase {
	case "starting", "loading", "context", "warming", "ready", "prefill", "generating", "sleeping", "failed":
		return true
	}
	return false
}

func (a *RuntimeActivity) setPhase(phase string, now int64) {
	if !runtimePhaseAllowed(phase) {
		return
	}
	if a.Phase != phase {
		a.Phase, a.PhaseStartedAt = phase, now
		a.Progress, a.TokensPerSecond = nil, nil
		a.Stage = ""
		if phase == "prefill" || phase == "loading" {
			a.PromptProcessed, a.PromptTotal, a.GeneratedTokens = nil, nil, nil
			a.SpeculativeDraftTokens, a.SpeculativeAcceptedTokens, a.SpeculativeObservedAt = nil, nil, 0
		}
		a.History = append(a.History, RuntimePhase{Phase: phase, At: now})
		if len(a.History) > 24 {
			a.History = a.History[len(a.History)-24:]
		}
	}
	if phase == "ready" || phase == "failed" || phase == "sleeping" {
		a.Operation = nil
	}
	a.UpdatedAt = now
}

func (w *StatusWriter) beginSpeculativeGeneration() uint64 {
	if w == nil {
		return 0
	}
	w.activityMu.Lock()
	defer w.activityMu.Unlock()
	a := &w.activity
	a.speculativeGeneration++
	a.SpeculativeDraftTokens, a.SpeculativeAcceptedTokens, a.SpeculativeObservedAt = nil, nil, 0
	return a.speculativeGeneration
}

func (w *StatusWriter) observeSpeculativeGeneration(generation uint64, draft, accepted *int) {
	if w == nil || draft == nil || accepted == nil {
		return
	}
	w.activityMu.Lock()
	defer w.activityMu.Unlock()
	a := &w.activity
	if a.speculativeGeneration != generation {
		return
	}
	a.SpeculativeDraftTokens, a.SpeculativeAcceptedTokens = activityValueCopy(draft), activityValueCopy(accepted)
	a.SpeculativeObservedAt = time.Now().UnixMilli()
}

const activityMarker = "wildllama_activity "

type oversizedLogLine uint8

const (
	oversizedText oversizedLogLine = iota + 1
	oversizedActivity
)

func (w *StatusWriter) observeActivity(b []byte) {
	w.activityMu.Lock()
	defer w.activityMu.Unlock()
	// A write can contain multiple lines, or part of just one. Use one framing
	// pass for measurements and diagnostics, even when a marker spans writes.
	const maxLine = 32 * 1024
	for len(b) > 0 {
		part, rest, complete := bytes.Cut(b, []byte{'\n'})
		for len(part) > maxLine-len(w.activityTail) {
			// Keep the line bound independent of the caller's write size. A long
			// progress line can end in an error, but its suffix is never telemetry.
			n := maxLine - len(w.activityTail)
			chunk := part[:n]
			if len(w.activityTail) > 0 {
				chunk = append(w.activityTail, chunk...)
			}
			if w.oversizedLine == 0 {
				w.oversizedLine = oversizedText
				if bytes.HasPrefix(chunk, []byte(activityMarker)) {
					w.oversizedLine = oversizedActivity
				}
			}
			// Carry a small suffix across the internal boundary so even an
			// error marker split there is recognized exactly once.
			carry := min(256, len(chunk)-w.statusTailStart)
			w.captureLongDiagnostic(chunk, carry)
			w.activityTail = append(w.activityTail[:0], chunk[len(chunk)-carry:]...)
			part = part[n:]
		}
		if !complete {
			w.activityTail = append(w.activityTail, part...)
			break
		}
		if len(w.activityTail) > 0 {
			part = append(w.activityTail, part...)
		}
		w.finishStatusLine(part)
		b = rest
	}
}

func (w *StatusWriter) captureLongDiagnostic(line []byte, carry int) {
	detail, oom := w.pendingDiagnostic(line)
	if carry > 0 && detail != "" {
		cut := len(line) - carry
		// Defer markers wholly inside the overlap. Match the same trailing
		// padding rules as pendingDiagnostic, not the size of the raw tail.
		if len(detail) <= len(bytes.TrimRight(line[cut:], " \t\r")) {
			detail = ""
		} else if oom {
			start := w.statusTailStart
			if at := memoryMarker().FindIndex(line[start:]); at != nil && start+at[0] >= cut {
				detail, oom = w.pendingDiagnostic(line[:cut])
			}
		}
	}
	w.statusTailStart = 0
	if detail == "" {
		return
	}
	// The overlap and the fixed input chunk can start or end inside a rune.
	// Discard only those fragments in the diagnostic. Forwarded bytes stay intact.
	detail = strings.ToValidUTF8(boundedStatusDetail(detail), "")
	w.lastErrMsg = joinStatusError(w.lastErrMsg, detail)
	if oom {
		w.recordMemoryFailure(detail)
	}
}

// Called with activityMu held. A discarded suffix must
// also break the association between adjacent memory diagnostics.
func (w *StatusWriter) finishStatusLine(line []byte) {
	if w.oversizedLine != 0 {
		w.captureLongDiagnostic(line, 0)
		w.kvReserveDiagnostic, w.lastCUDAReservation = "", ""
	} else {
		w.observeActivityLine(line)
	}
	if w.priorDiagnosticLine {
		w.lastCUDAReservation, w.kvReserveDiagnostic = "", ""
		w.priorDiagnosticLine = false
	}
	w.activityTail = w.activityTail[:0]
	w.oversizedLine = 0
}

// Wait has drained the child's pipes. Commit a final diagnostic without
// needing a synthetic newline in the forwarded log.
func (w *StatusWriter) finishLog() {
	if w == nil {
		return
	}
	w.activityMu.Lock()
	defer w.activityMu.Unlock()
	if len(w.activityTail) != 0 {
		w.finishStatusLine(w.activityTail)
	}
}

func (w *StatusWriter) recordMemoryFailure(detail string) {
	// The shared stderr pipe cannot identify which slot failed. Keep the
	// process diagnostic in LastError, but never turn an unrelated request's
	// compute error into an OOM retry. Explicit HTTP/SSE errors still apply.
	if w.runtimeRequestsOverlap || w.priorDiagnosticLine {
		return
	}
	detail = boundedStatusDetail(detail)
	w.memoryErrorMu.Lock()
	w.memoryErrorVersion++
	w.memoryErrorMessage = detail
	w.memoryErrorMu.Unlock()
}

func (w *StatusWriter) observeActivityLine(line []byte) {
	// This path already assembles full lines across pipe writes. Do not lose
	// an allocation-denied diagnostic split between stdout/stderr chunks.
	previousReserve, previousDenial := w.kvReserveDiagnostic, w.lastCUDAReservation
	w.lastCUDAReservation = ""
	w.kvReserveDiagnostic = ""
	if plainMappedWeightLine(line) {
		w.statusTailStart = 0
		return
	}
	diagnostic, oom := w.pendingDiagnostic(line)
	w.lastErrMsg = joinStatusError(w.lastErrMsg, diagnostic)
	newLine := w.statusTailStart == 0
	w.statusTailStart = 0
	now := time.Now().UnixMilli()
	if newLine && bytes.HasPrefix(line, []byte("KV growth: keeping ")) {
		w.kvReserveDiagnostic = string(bytes.TrimSpace(line))
	} else if newLine && bytes.HasPrefix(line, []byte("host spill denied")) {
		// A denied optional allocation alone is not a terminal error.
		w.lastCUDAReservation = string(bytes.TrimSpace(line))
	} else if newLine && bytes.HasPrefix(line, []byte("KV growth: cannot commit ")) {
		detail := string(bytes.TrimSpace(line))
		if previousDenial != "" {
			detail = previousDenial + "\n" + detail
		}
		w.recordMemoryFailure(detail)
	} else if oom && !bytes.Contains(line, []byte("Out of memory while expanding KV cache within GPU and host memory budgets.")) {
		detail := string(bytes.TrimSpace(line))
		if bytes.HasPrefix(line, []byte("ggml_cuda_memory_reservation:")) && bytes.Contains(line, []byte("allocation denied:")) {
			if previousReserve != "" {
				detail = previousReserve + "\n" + detail
			}
			w.lastCUDAReservation = detail
		}
		w.recordMemoryFailure(detail)
	}
	a := &w.activity
	if bytes.HasPrefix(line, []byte(activityMarker)) {
		var event runtimeEvent
		if json.Unmarshal(line[len(activityMarker):], &event) != nil {
			return
		}
		switch event.Kind {
		case "phase":
			if !runtimePhaseAllowed(event.Phase) {
				return
			}
			a.setPhase(event.Phase, now)
			if event.Stage == "text_model" || event.Stage == "mmproj_model" || event.Stage == "spec_model" {
				a.Stage = event.Stage
			}
			if event.Progress != nil && !math.IsNaN(*event.Progress) && *event.Progress >= 0 && *event.Progress <= 1 {
				a.Progress = event.Progress
			}
			if event.PromptProcessed != nil {
				a.PromptProcessed = event.PromptProcessed
			}
			if event.PromptTotal != nil {
				a.PromptTotal = event.PromptTotal
			}
			if event.GeneratedTokens != nil {
				a.GeneratedTokens = event.GeneratedTokens
			}
			if event.TokensPerSecond != nil && !math.IsNaN(*event.TokensPerSecond) && !math.IsInf(*event.TokensPerSecond, 0) && *event.TokensPerSecond >= 0 {
				a.TokensPerSecond = event.TokensPerSecond
			}
		case "operation":
			if a.Phase == "ready" || a.Phase == "sleeping" || a.Phase == "failed" {
				return
			}
			switch event.Name {
			case "compute", "routing", "reading_weights", "uploading_weights":
				a.Operation = &RuntimeOperation{Name: event.Name, Layer: event.Layer, UpdatedAt: now}
			default:
				return
			}
		case "memory":
			if event.Memory == nil {
				return
			}
			// RAM/SSD counters and CUDA accounting are emitted independently.
			// Only an explicit zero is evidence of an empty allocator.
			ram := event.Stage == "ram" && event.Memory.RAMBytes != nil
			cuda := event.Stage == "cuda" && event.Memory.VRAMBytes != nil
			if !ram && !cuda {
				return
			}
			if a.Memory == nil {
				a.Memory = &RuntimeMemory{}
			}
			if ram {
				// A process can own independent caches for the target and draft.
				// Replace one allocator's gauges and cumulative counters, never add
				// the same cumulative sample twice. Legacy runners use ID zero.
				m := event.Memory
				if w.weightSamples == nil {
					w.weightSamples = make(map[uint64]weightSample)
				}
				if _, ok := w.weightSamples[m.CacheID]; !ok && len(w.weightSamples) >= 32 {
					return
				}
				w.weightSamples[m.CacheID] = weightSample{*m.RAMBytes, m.RAMLimitBytes, m.SSDBytes, m.H2DBytes}
				var total weightSample
				for _, v := range w.weightSamples {
					total.ram = vramAdd(total.ram, v.ram)
					// Target and draft report the same configured cap.
					total.limit = max(total.limit, v.limit)
					total.ssd = vramAdd(total.ssd, v.ssd)
					total.h2d = vramAdd(total.h2d, v.h2d)
				}
				a.Memory.RAMBytes, a.Memory.RAMLimitBytes = total.ram, total.limit
				a.Memory.SSDBytes, a.Memory.H2DBytes = total.ssd, total.h2d
			} else {
				a.Memory.VRAMBytes, a.Memory.VRAMLimitBytes = *event.Memory.VRAMBytes, event.Memory.VRAMLimitBytes
				a.Memory.cudaObserved = true
			}
			a.Memory.UpdatedAt = now
		default:
			return
		}
		a.Detailed, a.UpdatedAt = true, now
		return
	}
	// Older native payloads still report useful milestones. These are concrete
	// log messages, never inferred from a timer or from increasing RAM usage.
	switch {
	case bytes.Contains(line, []byte("load_tensors:")) && bytes.Contains(line, []byte("loading model tensors")):
		a.setPhase("loading", now)
	case bytes.Contains(line, []byte("llama_context:")) && bytes.Contains(line, []byte("constructing llama_context")):
		a.setPhase("context", now)
	case bytes.Contains(line, []byte("warmup")) && bytes.Contains(line, []byte("running")):
		a.setPhase("warming", now)
	}
}

func (w *StatusWriter) setActivityPhase(phase string) {
	if w == nil {
		return
	}
	w.activityMu.Lock()
	defer w.activityMu.Unlock()
	w.activity.setPhase(phase, time.Now().UnixMilli())
}

func (w *StatusWriter) ActivitySnapshot() RuntimeActivity {
	if w == nil {
		return RuntimeActivity{}
	}
	w.activityMu.Lock()
	defer w.activityMu.Unlock()
	value := w.activity
	value.RequestID = w.activeRuntimeRequestID
	value.Progress = activityValueCopy(value.Progress)
	value.PromptProcessed = activityValueCopy(value.PromptProcessed)
	value.PromptTotal = activityValueCopy(value.PromptTotal)
	value.GeneratedTokens = activityValueCopy(value.GeneratedTokens)
	value.TokensPerSecond = activityValueCopy(value.TokensPerSecond)
	value.SpeculativeDraftTokens = activityValueCopy(value.SpeculativeDraftTokens)
	value.SpeculativeAcceptedTokens = activityValueCopy(value.SpeculativeAcceptedTokens)
	value.History = append([]RuntimePhase{}, value.History...)
	if value.Memory != nil {
		memory := *value.Memory
		value.Memory = &memory
	}
	if value.Operation != nil {
		operation := *value.Operation
		operation.Layer = activityValueCopy(operation.Layer)
		value.Operation = &operation
	}
	return value
}

func activityValueCopy[T any](value *T) *T {
	if value == nil {
		return nil
	}
	copy := *value
	return &copy
}

// managedVRAM reports successful live allocations in the native CUDA allocator.
// This includes expert caches and graph pools, but excludes the driver and other
// processes. An observed zero quota still provides a valid allocation count.
func (w *StatusWriter) managedVRAM() (uint64, bool) {
	if w == nil {
		return 0, false
	}
	w.activityMu.Lock()
	defer w.activityMu.Unlock()
	if w.activity.Memory == nil || !w.activity.Memory.cudaObserved {
		return 0, false
	}
	return w.activity.Memory.VRAMBytes, true
}

// Optional so non-llama.cpp backends retain their existing interface.
type RuntimeActivityReporter interface{ RuntimeActivity() RuntimeActivity }

func (s *llamaServerRunner) RuntimeActivity() RuntimeActivity { return s.status.ActivitySnapshot() }
