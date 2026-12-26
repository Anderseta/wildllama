package llm

import (
	"bytes"
	"io"
	"strings"
	"sync"
)

// StatusWriter is a writer that captures error messages from the llama runner process
type StatusWriter struct {
	out io.Writer
	// Subprocess wrappers may wire both stdout and stderr to the same
	// StatusWriter, and os/exec serializes Write calls in that case.
	activityMu             sync.Mutex
	lastErrMsg             string // completed diagnostic lines, protected by activityMu
	statusTailStart        int    // skip bytes predating a diagnostic reset
	activityTail           []byte
	oversizedLine          oversizedLogLine
	lastCUDAReservation    string // previous CUDA denial, protected by activityMu
	kvReserveDiagnostic    string // previous complete runner line, protected by activityMu
	activity               RuntimeActivity
	weightSamples          map[uint64]weightSample // protected by activityMu
	activeRuntimeRequests  int
	activeRuntimeRequestID string
	memoryErrorMu          sync.Mutex
	memoryErrorVersion     uint64
	memoryErrorMessage     string
}

const maxCapturedErrorBytes = 8 * 1024

func NewStatusWriter(out io.Writer) *StatusWriter {
	return &StatusWriter{
		out: out,
	}
}

func (w *StatusWriter) LastError() string {
	if w == nil {
		return ""
	}
	w.activityMu.Lock()
	defer w.activityMu.Unlock()
	// A child may exit without a final newline. Inspect that tail without
	// committing a fragment each time the startup monitor polls.
	detail, _ := w.pendingDiagnostic(w.activityTail)
	return joinStatusError(w.lastErrMsg, detail)
}

func (w *StatusWriter) SetLastError(msg string) {
	if w == nil {
		return
	}
	w.activityMu.Lock()
	defer w.activityMu.Unlock()
	w.lastErrMsg = msg
	w.statusTailStart = len(w.activityTail)
}

func (w *StatusWriter) AppendError(msg string) {
	if w == nil || msg == "" {
		return
	}

	w.activityMu.Lock()
	defer w.activityMu.Unlock()
	w.lastErrMsg = joinStatusError(w.lastErrMsg, msg)
}

func joinStatusError(current, msg string) string {
	if msg == "" {
		return current
	}
	if current != "" {
		msg = current + "\n" + msg
	}

	if len(msg) > maxCapturedErrorBytes {
		msg = msg[len(msg)-maxCapturedErrorBytes:]
		if i := strings.IndexByte(msg, '\n'); i >= 0 {
			msg = msg[i+1:]
		}
	}

	return msg
}

// TODO - regex matching to detect errors like
// libcublasLt.so.11: cannot open shared object file: No such file or directory

var errorPrefixes = []string{
	"mlx:",
	"MLX:",
	"panic:",
	"fatal error:",
	"error:",
	"Error:",
	"CUDA error",
	"ROCm error",
	"cudaMalloc failed",
	"\"ERR\"",
	"error loading model",
	"GGML_ASSERT",
	"Deepseek2 does not support K-shift",
	"signal arrived during cgo execution",
	"llama_init_from_model:",
}

// The native MoE runner can recover a failed allocation by shrinking only
// its expert cache. Keep that retry distinct from a failed final attempt.
const expertCacheRetry = "mib expert cache after allocation failure; context unchanged"

var outOfMemorySubstrings = []string{
	"out of memory",
	"out of device memory",
	"cudamalloc failed",
	"hipmalloc failed",
	"failed to allocate",
	"allocation failed",
	"not enough memory",
	"insufficient memory",
	"vk_error_out_of_device_memory",
	"erroroutofmemory",
	// graph buffer reservation failures are memory exhaustion (llama.cpp
	// ggml_backend_sched_alloc_splits and the llama_context probe checks);
	// older llama.cpp surfaced these as "failed to allocate graph"
	"failed to reserve graph",
	"allocation denied",
	"memory budget exhausted",
	"kv growth: cannot commit ",
	"cuda compute pool exhausted",
	expertCacheRetry,
	"insufficient vram after bounded expert-cache retry",
}

var recoverableOutOfMemorySubstrings = []string{
	"retrying without pipeline parallelism",
	expertCacheRetry,
}

func IsOutOfMemory(err error) bool {
	if err == nil {
		return false
	}
	return IsOutOfMemoryMessage(err.Error())
}

func isRecoverableOutOfMemory(err error) bool {
	if err == nil {
		return false
	}
	return isRecoverableOutOfMemoryMessage(err.Error())
}

func IsOutOfMemoryMessage(msg string) bool {
	msg = strings.ToLower(msg)
	for _, needle := range outOfMemorySubstrings {
		if strings.Contains(msg, needle) {
			return true
		}
	}
	return false
}

func isRecoverableOutOfMemoryMessage(msg string) bool {
	lastLine := lastNonEmptyLine(msg)
	if !IsOutOfMemoryMessage(lastLine) {
		return false
	}

	lastLine = strings.ToLower(lastLine)
	for _, needle := range recoverableOutOfMemorySubstrings {
		if strings.Contains(lastLine, needle) {
			return true
		}
	}
	return false
}

func lastNonEmptyLine(msg string) string {
	lines := strings.Split(strings.TrimSpace(msg), "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		if line := strings.TrimSpace(lines[i]); line != "" {
			return line
		}
	}
	return ""
}

func (w *StatusWriter) Write(b []byte) (int, error) {
	w.observeActivity(b)
	if w.out == nil {
		return len(b), nil
	}

	return w.out.Write(b)
}

// Classify the same logical record for the startup monitor and runtime OOM
// tracking. Structured progress values are never diagnostics.
func (w *StatusWriter) pendingDiagnostic(raw []byte) (string, bool) {
	if len(raw) == 0 || w.oversizedLine == oversizedActivity || bytes.HasPrefix(raw, []byte(activityMarker)) {
		return "", false
	}
	line := string(bytes.TrimRight(raw[w.statusTailStart:], " \t\r"))
	oom := IsOutOfMemoryMessage(line)
	errStart := -1
	for _, prefix := range errorPrefixes {
		if i := strings.Index(line, prefix); i >= 0 && (errStart < 0 || i < errStart) {
			errStart = i
			if i == 0 {
				break
			}
		}
	}

	if errStart >= 0 {
		return line[errStart:], oom
	}

	if oom {
		return line, true
	}

	return "", false
}
