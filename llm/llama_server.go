// llama_server.go wraps the llama-server binary as a subprocess
//
// Ollama uses two chat paths with llama-server. Models with explicit Ollama
// renderers/parsers, Harmony handling, MLX, or an enabled Go TEMPLATE layer
// still render prompts in Go and call /completion. Other GGUF chat models use
// llama-server's chat_template handling through /v1/chat/completions.
//
// For structured output, a JSON schema is passed to llama-server via its
// json_schema field and the "json" format as a builtin grammar via the grammar
// field. A format that applies after a response's thinking is sent as a
// grammar built around the GBNF llama-server itself derives from the schema.
//
// llama-server auto-detects GPU layers (-ngl), thread count (-t), and flash
// attention (--flash-attn).
package llm

import (
	"bytes"
	"context"
	crand "crypto/rand"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"image/png"
	"io"
	"log/slog"
	"math"
	"math/bits"
	"math/rand"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/image/webp"
	"golang.org/x/sync/semaphore"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/internal/runnerport"
	"github.com/ollama/ollama/internal/streamio"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
)

var grammarJSON = `
root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws
object ::=
  "{" ws (
         string ":" ws value
    ("," ws string ":" ws value)*
  )? ws "}"
array  ::=
  "[" ws (
            value
    ("," ws value)*
  )? ws "]"
string ::=
  "\"" (
    [^"\\\x7F\x00-\x1F] |
    "\\" (["\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F]) # escapes
  )* "\""
number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)?
# Optional space: by convention, applied in this grammar after literal chars when allowed
ws ::= ([ \t\n] ws)?
`

// DefaultEmbeddingNumBatch is the default NumBatch used for embedding models
// when neither the model nor the request specifies num_batch.
const (
	DefaultEmbeddingNumBatch             = 2048
	openEndedGenerationContextMultiplier = 10
)

const (
	llamaArgFitTargetEnv = "LLAMA_ARG_FIT_TARGET"
	bytesPerMiB          = 1 << 20

	// mmprojOffloadHeadroom leaves 1 GiB for backend buffers beyond projector weights.
	mmprojOffloadHeadroom = 1 << 30
)

// LlamaServerBatch resolves the batch size and extra memory allowance used
// when deciding whether to load a model alongside other models.
func LlamaServerBatch(f *gguf.Model, opts api.Options, completion bool) (int, uint64) {
	batch := opts.NumBatch
	// These decision heads read the whole prompt without a KV cache, so the
	// physical batch must hold the entire effective context.
	wholePrompt := f.KV().Uint("decision.block_count") > 0
	if wholePrompt {
		batch = opts.NumCtx
		if trainCtx := int(f.KV().ContextLength()); trainCtx > 0 {
			batch = min(batch, trainCtx)
		}
	}
	if !completion && !wholePrompt {
		return batch, 0
	}
	physical := batch
	if !wholePrompt {
		physical = physicalGenerationBatch(opts)
	}
	return batch, LlamaServerBatchMemory(physical)
}

// LlamaServerBatchMemory is the conservative extra memory allowance for a
// generation or whole-prompt decision batch above the default batch size.
func LlamaServerBatchMemory(batch int) uint64 {
	switch {
	case batch >= 2048:
		return 2 << 30
	case batch >= 1024:
		return 768 << 20
	default:
		return 0
	}
}

func boundedNumPredict(numPredict, numCtx int) int {
	if numCtx <= 0 {
		return numPredict
	}
	// Ollama's default num_predict=-1 means "generate until a stop condition".
	// llama-server still needs a finite request budget, so keep open-ended
	// generations bounded while allowing several full context windows.
	limit := openEndedGenerationContextMultiplier * numCtx
	if numPredict < 0 || numPredict > limit {
		return limit
	}
	return numPredict
}

// llamaServerRunner wraps an upstream llama-server process and implements the LlamaServer interface.
// It communicates with llama-server over HTTP.
type llamaServerRunner struct {
	checkpointRuntime      string // immutable after the first opted-in request on this runner
	checkpointResident     string // single-slot runners only; protected by sem
	handoffBlocked         bool   // slot contents have no confirmed owner; protected by sem
	checkpointTime         time.Time
	checkpointTokens       int
	checkpointWriting      atomic.Pointer[checkpointWrite]
	checkpointRebase       string          // prefix requiring an independent save after a failed detached delta
	processMu              sync.RWMutex    // serializes starts, stops and split alias cleanup
	closed                 bool            // terminal Close, unlike a stop during a startup retry
	pending                context.Context // queued and auxiliary work for one native child
	cancelPending          context.CancelFunc
	port                   int
	cmd                    *exec.Cmd
	done                   chan struct{}
	doneErr                error
	client                 *http.Client
	memoryMu               sync.RWMutex
	memTotal               uint64 // actual total buffer size parsed from llama-server logs (bytes)
	memGPU                 uint64 // actual GPU buffer size parsed from llama-server logs (bytes)
	memModelFileBacked     uint64 // model weight bytes whose buffers mirror the on-disk file (mmap views + direct device copies); excludes repacked copies like CPU_REPACK
	memCPUMappedModel      uint64 // model weight bytes in mmap-backed CPU buffers (e.g. CPU_Mapped), parsed from llama-server logs
	moeRAMWeightLimit      uint64 // bounded locked host-weight cache; zero preserves normal mmap accounting
	memAuxiliaryHost       uint64 // non-context host buffers outside the target GGUF (draft and projector)
	memHostExperts         bool   // host expert weights can remain even with all layers on GPU
	gpuLayers              uint64 // model layers loaded on GPU, parsed from llama-server logs
	layerPlacementObserved bool   // only a final native offload line confirms placement
	gpuLayerOverflow       int    // number of GPU-selected layers partially overflowed to CPU
	status                 *StatusWriter
	options                api.Options
	modelPath              string
	// mediaMarker must match the LLAMA_MEDIA_MARKER value passed to llama-server.
	// llama.cpp randomizes this by default; Ollama renders stable [img-N] markers
	// and rewrites them before forwarding the request.
	mediaMarker string

	// Per-device VRAM tracking, populated from llama-server log parsing.
	// Keys are device names from llama-server output (e.g., "CUDA0", "ROCm0", "MTL0").
	vramByDevice map[string]uint64

	// System-reported free VRAM per device at model load time, parsed from
	// "using device CUDA0 ... - 15221 MiB free" log lines. This reflects
	// real system state including external VRAM consumers (on platforms where
	// the GPU driver reports accurately). Keys match vramByDevice (e.g., "CUDA0").
	systemFreeAtLoad map[string]uint64

	// gpus is the list of GPU devices assigned to this runner at creation time,
	// used to map DeviceIDs to device names for VRAMByGPU lookups.
	gpus []ml.DeviceInfo

	metadata      *gguf.Model
	totalLayers   uint64 // maximum offloadable model layers
	loadStart     time.Time
	loadActivity  atomic.Int64
	loadTracking  atomic.Bool
	rawEmbeddings bool
	splitDirs     []string

	sem *semaphore.Weighted

	launch                   llamaServerLaunchConfig
	output                   *memoryParsingWriter
	mmprojOffloadOOMRetried  bool
	cudaModuleLoadingRetried bool
	loadReady                bool
}

type llamaServerLaunchConfig struct {
	companionExe         string
	handoff              *imageHandoffConfig
	modelPath            string
	splitIdentity        map[string]string // load-specific hard link -> ordered immutable shard set
	modelBlobPath        string            // first GGUF before the runner's numbered split links
	modelArch            string
	draftType            string
	museDraftBytes       uint64
	ternaryGains         bool
	projectors           []string
	mmprojMemory         uint64
	modelExperts         uint64
	modelLayers          uint64
	adapters             []string
	opts                 api.Options
	numParallel          int
	kvCacheType          string
	embedding            bool
	decision             bool
	config               LlamaServerConfig
	gpus                 []ml.DeviceInfo
	gpuLibs              []string
	extraEnvs            map[string]string
	forceNoMMProjOffload bool
}

func newLlamaServerHTTPClient() *http.Client {
	return &http.Client{
		// The runner has one fixed endpoint. Never replay prompts or slot
		// credentials at a redirect target, even on a temporary redirect.
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return errors.New("unexpected redirect from llama-server")
		},
		Transport: requestIDTransport{base: &http.Transport{
			DisableKeepAlives: true,
			Proxy:             nil,
		}},
	}
}

var defaultLlamaServerHTTPClient = newLlamaServerHTTPClient()

func (s *llamaServerRunner) httpClient() *http.Client {
	if s.client != nil {
		return s.client
	}
	return defaultLlamaServerHTTPClient
}

func (s *llamaServerRunner) ModelPath() string {
	return s.modelPath
}

// Snapshot the child and its completion barrier together. A startup retry
// can replace the child while discovery is still checking its old endpoint.
func (s *llamaServerRunner) processSnapshot() (*exec.Cmd, <-chan struct{}, int, bool) {
	s.processMu.RLock()
	defer s.processMu.RUnlock()
	return s.cmd, s.done, s.port, s.closed
}

var errRunnerClosed = errors.New("llama-server process no longer running")

// A callback may still hold a slot when the child exits. Release queued
// requests without cancelling active streams, which need their native error
// details. Only contended admissions need an extra request context.
func (s *llamaServerRunner) acquireSlots(ctx context.Context, slots int64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	s.processMu.RLock()
	pending := s.pending
	if s.closed || pending != nil && pending.Err() != nil {
		s.processMu.RUnlock()
		return errRunnerClosed
	}
	acquired := s.sem.TryAcquire(slots)
	s.processMu.RUnlock()
	if acquired {
		return nil
	}
	if pending == nil {
		return s.sem.Acquire(ctx, slots)
	}
	wait, cancel := context.WithCancel(ctx)
	defer cancel()
	stop := context.AfterFunc(pending, cancel)
	defer stop()
	err := s.sem.Acquire(wait, slots)
	if pending.Err() != nil {
		if err == nil {
			s.sem.Release(slots)
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return errRunnerClosed
	}
	return err
}

func (s *llamaServerRunner) Pid() int {
	cmd, _, _, _ := s.processSnapshot()
	if cmd != nil && cmd.Process != nil {
		return cmd.Process.Pid
	}
	return 0
}

func (s *llamaServerRunner) GetPort() int {
	_, _, port, _ := s.processSnapshot()
	return port
}

func (s *llamaServerRunner) HasExited() bool {
	cmd, done, _, _ := s.processSnapshot()
	return exitedProcessState(cmd, done) != nil
}

// Cmd.Wait writes ProcessState. Receiving done establishes the happens-before
// relation for health checks, discovery and concurrent shutdown; reading the
// field merely to check for nil while Wait runs is itself a data race.
func exitedProcessState(cmd *exec.Cmd, done <-chan struct{}) *os.ProcessState {
	if done != nil {
		select {
		case <-done:
		default:
			return nil
		}
	}
	if cmd == nil {
		return nil
	}
	return cmd.ProcessState
}

func (s *llamaServerRunner) llamaServerMediaMarker() string {
	if s.mediaMarker != "" {
		return s.mediaMarker
	}
	return "<__media__>"
}

func newLlamaServerMediaMarker() string {
	var b [16]byte
	if _, err := crand.Read(b[:]); err == nil {
		return fmt.Sprintf("<__ollama_media_%x__>", b)
	}

	return fmt.Sprintf("<__ollama_media_%d_%d__>", time.Now().UnixNano(), rand.Int63())
}

func (s *llamaServerRunner) completionPrompt(prompt, leadingBOS string) string {
	if s.tokenizerAddsBOS() {
		if leadingBOS != "" && strings.HasPrefix(prompt, leadingBOS) {
			return strings.TrimPrefix(prompt, leadingBOS)
		}

		if strings.HasPrefix(prompt, "<bos>") {
			return strings.TrimPrefix(prompt, "<bos>")
		}
	}

	return prompt
}

func (s *llamaServerRunner) tokenizerAddsBOS() bool {
	if s.metadata == nil {
		return false
	}

	kv := s.metadata.KV()

	if kv.String("tokenizer.ggml.pre") == "lfm2" {
		return true
	}

	// llama.cpp forces add_bos on for Gemma4 at load time, even for GGUFs
	// whose tokenizer.ggml.add_bos_token metadata is explicitly false. Some
	// GGUFs omit tokenizer.ggml.pre and are still treated as Gemma4 from
	// tokenizer.ggml.model.
	if kv.String("tokenizer.ggml.pre") == "gemma4" || kv.String("tokenizer.ggml.model") == "gemma4" {
		return true
	}

	return kv.Bool("tokenizer.ggml.add_bos_token")
}

func (s *llamaServerRunner) completionPromptForRequest(ctx context.Context, req CompletionRequest) (any, error) {
	prompt := s.completionPrompt(req.Prompt, req.LeadingBOS)
	noShift := s.requestDisablesShift(req.Shift)
	// The native media processor needs the original placeholders and counts
	// the projected embeddings itself. A text-only tokenization cannot do that.
	if len(req.Media) > 0 || !s.needsCompletionTokens(prompt, noShift, req.Truncate) {
		return prompt, nil
	}

	if err := ctx.Err(); err != nil {
		return nil, err
	}
	reply, err := s.completionTokens(ctx, prompt, req.PreparedPrompt)
	fullPromptLimit := s.options.NumCtx - 1
	if err != nil {
		return nil, err
	}
	if noShift {
		req.Options.NumPredict, err = noShiftNumPredict(req.Options.NumPredict, s.options.NumCtx, reply.count)
		if err != nil {
			return nil, err
		}
	}
	// An empty token array means a batch of zero prompts to llama-server.
	if reply.count == 0 {
		return prompt, nil
	}
	if reply.count <= fullPromptLimit {
		// /tokenize above uses the same BOS and special-token rules as
		// /completion. Pass those exact IDs to avoid a second tokenizer pass.
		if reply.compact != nil {
			return reply.compact, nil
		}
		return reply.ids, nil
	}

	if !s.launch.config.ContextShift {
		return nil, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: promptTooLongMessage}
	}

	nKeep := req.Options.NumKeep
	if nKeep < 0 {
		nKeep = fullPromptLimit
	}
	nKeep = min(nKeep, fullPromptLimit)
	if nKeep < fullPromptLimit && s.tokenizerAddsBOS() {
		nKeep++
	}

	limit := contextShiftPromptLimit(s.options.NumCtx, nKeep)
	tail := limit - nKeep
	slog.Warn("truncating input prompt", "limit", limit, "prompt", reply.count, "keep", nKeep, "new", limit)
	if reply.compact != nil {
		return reply.compact.keepEnds(nKeep, tail), nil
	}
	truncated := make([]int, 0, limit)
	truncated = append(truncated, reply.ids[:nKeep]...)
	return append(truncated, reply.ids[reply.count-tail:]...), nil
}

func (s *llamaServerRunner) requestDisablesShift(shift bool) bool {
	return !shift && s.launch.config.ContextShift && len(s.launch.projectors) == 0 && s.options.NumCtx > 1
}

func noShiftNumPredict(requested, context, promptTokens int) (int, error) {
	remaining := context - promptTokens
	if remaining <= 0 {
		return 0, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: promptTooLongMessage}
	}
	if requested < 0 || requested > remaining {
		return remaining, nil
	}
	return requested, nil
}

func contextShiftPromptLimit(numCtx, numKeep int) int {
	if numCtx <= 1 {
		return 0
	}

	numKeep = max(0, min(numKeep, numCtx-1))

	// Match the old runners' first context shift: preserve num_keep, then free
	// roughly half of the remaining context before generation needs the slot.
	return numCtx - max((numCtx-numKeep)/2, 1)
}

func (s *llamaServerRunner) ContextLength() int {
	return s.options.NumCtx
}

// FindLlamaServer locates the llama-server binary in lib/ollama/.
// There is a single binary that dynamically loads GPU backends at runtime.
func FindLlamaServer() (string, error) {
	path, candidates, err := findLlamaCppBinary("llama-server", defaultLlamaCppBinarySearch())
	if err != nil {
		return "", fmt.Errorf("llama-server binary not found (checked: %s). Run 'cmake -S llama/server --preset cpu && cmake --build --preset cpu' first", strings.Join(candidates, ", "))
	}
	return path, nil
}

// startLlamaServer spawns the upstream llama-server process with appropriate CLI flags.
func startLlamaServer(launch llamaServerLaunchConfig, out io.Writer, port *runnerport.Reservation) (*exec.Cmd, error) {
	exe, err := launch.nativeExecutable()
	if err != nil {
		return nil, err
	}

	moeArgs, err := appendMoeRAMLimitArgs(nil, launch.opts, launch.modelExperts)
	if err != nil {
		return nil, err
	}
	expertReadMode, err := resolveExpertReadMode(launch.opts, launch.modelExperts, len(moeArgs) != 0 && moeArgs[1] != "0")
	if err != nil {
		return nil, err
	}
	if expertReadMode == "resident" && launch.modelArch != NemoChonkArchitecture &&
		(nativeEngineDirectory(launch.modelArch) != "" || !NativeRuntimeSupportsEnvironment(exe, launch.gpuLibs, legacyResidentEnv)) {
		return nil, fmt.Errorf("the selected native runner does not support resident MoE host weights")
	}

	// Build CLI flags â€” minimal set, let llama-server auto-detect the rest
	params := []string{
		"--model", launch.modelPath,
		"--port", strconv.Itoa(port.Number()),
		"--host", "127.0.0.1",
		"--no-webui",
		"--offline",
		"-c", strconv.Itoa(launch.opts.NumCtx * launch.numParallel),
	}
	// The questions of a decision request share their prompt only while they
	// run in parallel slots. Their prompts rarely repeat across requests, and
	// at trace verbosity llama-server logs its whole prompt cache after each one.
	if launch.decision {
		params = append(params, "-np", "16", "--kv-unified", "--cache-ram", "0")
	} else {
		params = append(params, "-np", strconv.Itoa(launch.numParallel))
	}
	if launch.modelArch == NemoChonkArchitecture {
		params, err = launch.appendNemoChonkArgs(params, exe)
		if err != nil {
			return nil, err
		}
	} else if launch.modelArch == MuseGlimmerArchitecture {
		if err := launch.validateMuseOptions(moeArgs); err != nil {
			return nil, err
		}
		params = append(params, "--poll", "0")
	} else if launch.modelArch == inkling2Architecture {
		// Upstream's runner cannot enforce the WildLlama SSD expert-weight limit.
		if len(moeArgs) != 0 && moeArgs[1] != "0" {
			return nil, fmt.Errorf("Inkling's native runner cannot enforce moe_ram_limit_mib; clear the MoE weight limit in this model's profile")
		}
	} else {
		params = append(params, moeArgs...)
	}
	params, err = appendRunnerWarmupArgs(params, launch.opts)
	if err != nil {
		return nil, err
	}
	params = appendLlamaServerLogArgs(params)
	params = appendJinjaArgs(params, launch.config)

	params = appendMMProjArgs(params, launch)
	params = appendDraftArgs(params, launch.draftType, launch.config.DraftModelPath, launch.opts, launch.numParallel)

	if len(launch.projectors) > 0 || launch.modelArch != "qwen4exp" {
		params = append(params, qwenVLServerArgs(launch.modelArch, &launch.opts)...)
	}

	for _, adapter := range launch.adapters {
		if launch.modelArch != MuseGlimmerArchitecture {
			slog.Warn("LoRA adapters are deprecated and will be removed in a future release", "adapter", adapter)
		}
		params = append(params, "--lora", adapter)
	}

	params = appendLoadModeArgs(params, launch.opts, launch.gpus)

	// KV cache type
	kType, vType := launch.cacheStorageTypes()
	if kType != "" {
		params = append(params, "--cache-type-k", kType)
	}
	if vType != "" {
		params = append(params, "--cache-type-v", vType)
	}

	mode := "auto"
	switch LlamaServerFlashAttentionForOptions(launch.gpus, launch.opts) {
	case ml.FlashAttentionEnabled:
		mode = "on"
	case ml.FlashAttentionDisabled:
		mode = "off"
	}
	params = append(params, "--flash-attn", mode)

	params = appendBatchArgs(params, launch.opts, launch.embedding, launch.numParallel)

	// GPU layer offloading â€” only pass if user explicitly set it (non-default).
	// Default behavior: let llama-server auto-detect via -ngl auto.
	if launch.opts.NumGPU > 0 {
		params = append(params, "-ngl", strconv.Itoa(launch.opts.NumGPU))
	} else if launch.opts.NumGPU == 0 {
		// Explicit 0 means CPU only
		params = append(params, "-ngl", "0")
	}
	// NumGPU == -1 (default): don't pass -ngl, let llama-server auto-detect

	// Thread count â€” only pass if user explicitly set it.
	// Default behavior: let llama-server auto-detect.
	if launch.opts.NumThread > 0 {
		params = append(params, "-t", strconv.Itoa(launch.opts.NumThread))
	}

	params = appendMainGPUArgs(params, launch.opts)
	params, err = appendGPUExecutionArgs(params, launch.opts)
	if err != nil {
		return nil, err
	}

	params = appendContextShiftArgs(params, launch.opts, launch.config.ContextShift)
	if launch.opts.HostKVRecovery {
		params = append(params, "--no-kv-offload")
	}

	// Set up library paths for GPU backend discovery
	if launch.handoff != nil {
		params = append(params, "--slot-save-path", launch.handoff.directory)
	}
	cmd := exec.Command(exe, params...)

	if out != nil {
		out = newNativeLogFilter(out)
		// After the child exits, a helper inheriting its pipe must not
		// keep Cmd.Wait and the scheduler's unload queue blocked forever.
		cmd.WaitDelay = 2 * time.Second
		// os/exec serializes Write calls when stdout and stderr share a writer.
		cmd.Stdout = out
		cmd.Stderr = out
	}
	cmd.SysProcAttr = LlamaServerSysProcAttr
	projectorLifecycleSupported := len(launch.projectors) > 0 && (launch.usesNemoChonkRunner() ||
		nativeEngineDirectory(launch.modelArch) == "" && NativeRuntimeSupportsEnvironment(exe, launch.gpuLibs, projectorOnDemandEnvironment))
	childEnvs := cloneStringMap(launch.extraEnvsForStart(projectorLifecycleSupported))
	setExpertReadEnvironment(childEnvs, expertReadMode)
	if launch.modelArch == NemoChonkArchitecture {
		launch.setNemoChonkEnvironment(childEnvs, moeArgs)
	} else if launch.modelArch == MuseGlimmerArchitecture {
		launch.setMuseEnvironment(childEnvs)
	}
	childEnvs["WILDLLAMA_QWEN4_LOOP"] = launch.opts.RunnerEnv["WILDLLAMA_QWEN4_LOOP"]
	if childEnvs["WILDLLAMA_QWEN4_LOOP"] == "t3" {
		if launch.modelArch != "qwen4exp" || !NativeRuntimeSupportsEnvironment(exe, launch.gpuLibs, "WILDLLAMA_QWEN4_LOOP") {
			return nil, fmt.Errorf("Looped T3 requires a compatible Qwen4-35B-A3B model and native runner")
		}
		adapter, info, err := qwen4LoopFile()
		if err != nil {
			return nil, fmt.Errorf("Looped T3 adapter: %w", err)
		}
		childEnvs["WILDLLAMA_QWEN4_LOOP_FILE"] = adapter
		if launch.handoff != nil {
			launch.handoff.bindLoopAdapter(adapter, info)
		}
	}
	launch.setBackendEnvironment(childEnvs)
	if launch.handoff != nil {
		childEnvs["WILDLLAMA_IMAGE_HANDOFF_AUTH"] = launch.handoff.auth
	}
	setProjectorLifecycleEnvironment(childEnvs, launch.projectors, projectorLifecycleSupported)
	launch.setRuntimePolicies(childEnvs, exe)
	// Older runners ignore this preference. The current runner checks K/V writes
	// and attention kernels against the actual placement for target and draft.
	if gpuNativeEnvironment(launch.opts, "WILDLLAMA_FP8_KV") == "" {
		childEnvs["WILDLLAMA_FP8_KV"] = "1"
	}
	setCUDAKernelDefaults(childEnvs, launch)
	SetupLlamaServerCommandEnv(cmd, exe, launch.gpuLibs, childEnvs)

	slog.Info("starting llama-server", "cmd", cmd)
	slog.Debug("subprocess", "", filteredEnv(cmd.Env))

	if err = port.Start(cmd); err != nil {
		return nil, err
	}

	if err = AddRunnerToJob(cmd.Process.Pid); err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return nil, fmt.Errorf("assign llama-server to runner job: %w", err)
	}
	return cmd, nil
}

func (launch *llamaServerLaunchConfig) setRuntimePolicies(env map[string]string, exe string) {
	env["WILDLLAMA_SLOT_RAM_ADAPTIVE"] = ""
	if nativeEngineDirectory(launch.modelArch) != "" {
		// Avoid spawning an unsupported feature query and reading both
		// native payloads to fingerprint a policy this runner cannot load.
		setAdaptivePrefixCacheEnvironment(env, false, false)
		clearCUDATuningEnvironment(env)
		return
	}
	requested := adaptivePrefixCacheRequested(launch.opts, launch.decision)
	supported := requested && NativeRuntimeSupportsEnvironment(exe, launch.gpuLibs, adaptivePrefixCacheEnvironment)
	setAdaptivePrefixCacheEnvironment(env, requested, supported)
	// Live rewind states also exist with --cache-ram 0. Protect them without
	// enabling the cross-request prefix cache or changing its configured size.
	if !launch.decision {
		env["WILDLLAMA_SLOT_RAM_ADAPTIVE"] = "1"
	}
	setCUDATuningEnvironment(env, exe, launch.gpus, launch.gpuLibs)
}

func (launch llamaServerLaunchConfig) cacheStorageTypes() (string, string) {
	base := launch.kvCacheType
	if nativeEngineDirectory(launch.modelArch) == "" {
		return base, base
	}
	k, v := separateKVCacheTypes(launch.opts, base)
	if launch.opts.NumGPU != 0 && len(launch.gpus) == 1 &&
		strings.EqualFold(launch.gpus[0].Library, "cuda") && launch.gpus[0].ComputeMajor == 12 &&
		gpuNativeEnvironment(launch.opts, "WILDLLAMA_FP8_KV") != "0" &&
		LlamaServerFlashAttentionForOptions(launch.gpus, launch.opts) == ml.FlashAttentionEnabled {
		prefer := func(t string) string {
			switch strings.ToLower(t) {
			case "", "f32", "f16", "bf16", "q8_0":
				return "f8_e4m3"
			default:
				return t
			}
		}
		k, v = prefer(k), prefer(v)
	}
	return k, v
}

func (launch *llamaServerLaunchConfig) baseWeightsPath() string {
	if launch.modelBlobPath != "" {
		return launch.modelBlobPath
	}
	return launch.modelPath
}

// A local opt-in follows the base weights across profile edits, but never a
// different quantization or a new download with the same model name.
func blackwellMoESelected(launch llamaServerLaunchConfig) bool {
	opts := launch.opts
	if launch.modelArch != "qwen4exp" || gpuNativeEnvironment(opts, "WILDLLAMA_MOE_FILE_EXPERTS") != "resident" ||
		opts.HostKVRecovery || (opts.GPUExclusive != nil && *opts.GPUExclusive) ||
		(opts.GPUDiagnostics != nil && *opts.GPUDiagnostics) || opts.RunnerEnv["WILDLLAMA_QWEN4_LOOP"] != "" {
		return false
	}
	root := envconfig.Models()
	path := launch.baseWeightsPath()
	blob := filepath.Base(path)
	if manifest.ValidateDigest(blob) != nil || filepath.Dir(path) != filepath.Join(root, "blobs") {
		return false
	}
	info, err := os.Lstat(filepath.Join(root, "optimizations", blob+".blackwell-moe"))
	return err == nil && info.Mode().IsRegular()
}

// The backend checks the actual weight, cache and graph layouts for these SM120 kernels.
func setCUDAKernelDefaults(environment map[string]string, launch llamaServerLaunchConfig) {
	if launch.opts.NumGPU == 0 || len(launch.gpus) != 1 {
		return
	}
	gpu := launch.gpus[0]
	if !strings.EqualFold(gpu.Library, "cuda") || gpu.ComputeMajor != 12 || gpu.ComputeMinor != 0 {
		return
	}
	configured := func(name string) bool {
		if _, ok := os.LookupEnv(name); ok {
			return true
		}
		for key := range environment {
			if strings.EqualFold(key, name) {
				return true
			}
		}
		return false
	}
	defaults := []string{"WILDLLAMA_CUDA_IQ3_FAST_SIGN"}
	mode, resolved := environment[expertModeEnv]
	if (!resolved || mode == "resident") && blackwellMoESelected(launch) && !configured("WILDLLAMA_MOE_TRANSPORT") {
		environment["WILDLLAMA_MOE_TRANSPORT"] = "blackwell"
		defaults = append(defaults, "WILDLLAMA_MOE_DECODE_HEAT", "WILDLLAMA_MOE_REUSE_DISTANCE", "WILDLLAMA_MOE_REBALANCE")
		slog.Info("selected local Blackwell MoE preset", "model", filepath.Base(launch.baseWeightsPath()))
	}
	draftType := launch.draftType
	if launch.opts.SpeculativeType != "" && launch.opts.SpeculativeType != "auto" {
		draftType = launch.opts.SpeculativeType
	}
	if draftType == draftTypeMTP && launch.opts.DraftNumPredict > 0 {
		defaults = append(defaults, "WILDLLAMA_CUDA_GQA_Q8_VERIFY", "GGML_CUDA_Q4_HEAD_WARP",
			"WILDLLAMA_CUDA_GDN_GATHER", "WILDLLAMA_GDN_REUSE_REPLAY")
		if launch.numParallel == 1 && launch.modelArch == "qwen35" && launch.kvCacheType == "q8_0" {
			adaptiveFour := launch.opts.DraftNumPredict == 4 && launch.opts.SpeculativeAdaptive != nil && *launch.opts.SpeculativeAdaptive
			if launch.opts.DraftNumPredict == 2 || adaptiveFour {
				defaults = append(defaults, "WILDLLAMA_CUDA_TARGET_BLOCKING", "WILDLLAMA_CUDA_PREFILL_BLOCKING", "WILDLLAMA_CUDA_DRAFT_OUTPUT_BLOCKING")
			}
			if adaptiveFour {
				defaults = append(defaults, "WILDLLAMA_MTP_EDIT_LOOKUP", "WILDLLAMA_MTP_REUSE_TARGET_FENCE")
			}
		}
	}
	for _, name := range defaults {
		if !configured(name) {
			environment[name] = "1"
		}
	}
}

// SetupLlamaServerCommandEnv configures the environment for a llama-server
// subprocess so discovery and real model runners use the same library search
// paths and GPU backend selection.
func SetupLlamaServerCommandEnv(cmd *exec.Cmd, exe string, gpuLibs []string, extraEnvs map[string]string) {
	inherited := os.Environ()
	cmd.Env = make([]string, 0, len(inherited)+len(extraEnvs)+2)

	envUpdates := make(map[string]string, len(extraEnvs)+2)
	for k, v := range extraEnvs {
		envUpdates[k] = v
	}

	libraryPaths := llamaServerLibraryPaths(exe, gpuLibs, envUpdates)
	pathEnv := llamaServerLibraryPathEnv()
	envUpdates[pathEnv] = strings.Join(libraryPaths, string(filepath.ListSeparator))

	applied := make(map[string]bool, len(envUpdates))
	clearRunnerOverride := func(key, value string) bool {
		// A companion runner needs discovery next to its executable.
		// An empty GGML_BACKEND_PATH asks ggml to open an empty filename.
		return value == "" && (key == "GGML_BACKEND_PATH" || key == "GGML_CUDA_TUNING_CACHE" ||
			key == "GGML_CUDA_TUNING_FINGERPRINT" || strings.HasPrefix(key, "LLAMA_ARG_") ||
			strings.HasPrefix(key, "OLLAMA_") || strings.HasPrefix(key, "WILDLLAMA_"))
	}
	for _, entry := range inherited {
		key, _, ok := strings.Cut(entry, "=")
		if !ok {
			cmd.Env = append(cmd.Env, entry)
			continue
		}
		matched := false
		for updateKey, updateVal := range envUpdates {
			if strings.EqualFold(key, updateKey) {
				if !clearRunnerOverride(updateKey, updateVal) {
					cmd.Env = append(cmd.Env, updateKey+"="+updateVal)
				}
				applied[updateKey] = true
				matched = true
				break
			}
		}
		if !matched {
			cmd.Env = append(cmd.Env, entry)
		}
	}
	for key, val := range envUpdates {
		if !applied[key] && !clearRunnerOverride(key, val) {
			cmd.Env = append(cmd.Env, key+"="+val)
		}
	}
}

func llamaServerLibraryPathEnv() string {
	switch runtime.GOOS {
	case "windows":
		return "PATH"
	case "darwin":
		return "DYLD_LIBRARY_PATH"
	default:
		return "LD_LIBRARY_PATH"
	}
}

func llamaServerLibraryPaths(exe string, gpuLibs []string, envUpdates map[string]string) []string {
	llamaDir := filepath.Dir(exe)
	seen := map[string]bool{}
	var libraryPaths []string
	addPath := func(path string) {
		if path == "" || seen[path] {
			return
		}
		seen[path] = true
		libraryPaths = append(libraryPaths, path)
	}

	// Library path ordering:
	// 1. llama-server's own directory â€” ggml-base, ggml-cpu, libllama
	// 2. GPU variant directories â€” cublas, cudart, backend DLL/.so
	// 3. User/system library path
	addPath(llamaDir)
	for _, dir := range gpuLibs {
		if dir == ml.LibOllamaPath || dir == llamaDir {
			continue
		}
		if _, specified := envUpdates["GGML_BACKEND_PATH"]; !specified {
			if backend := findLlamaServerGPUBackend(dir); backend != "" {
				envUpdates["GGML_BACKEND_PATH"] = backend
			}
		}
		addPath(dir)
	}
	if libraryPath, ok := os.LookupEnv(llamaServerLibraryPathEnv()); ok {
		for _, dir := range filepath.SplitList(libraryPath) {
			addPath(dir)
		}
	}
	return adjustPlatformLibraryPaths(libraryPaths, gpuLibs)
}

func findLlamaServerGPUBackend(dir string) string {
	patterns := []string{
		"libggml-*.so*",
		"libggml-*.dylib",
		"libggml-*.dll",
		"ggml-*.dll",
	}
	var candidates []string
	for _, pattern := range patterns {
		matches, _ := filepath.Glob(filepath.Join(dir, pattern))
		candidates = append(candidates, matches...)
	}
	slices.Sort(candidates)

	for _, match := range candidates {
		if isLlamaServerGPUBackend(match) {
			return match
		}
	}
	return ""
}

func isLlamaServerGPUBackend(path string) bool {
	name := strings.ToLower(filepath.Base(path))
	for _, prefix := range []string{
		"libggml-base",
		"ggml-base",
		"libggml-cpu",
		"ggml-cpu",
	} {
		if strings.HasPrefix(name, prefix) {
			return false
		}
	}
	return true
}

func embeddingBatchSize(opts api.Options, numParallel int) int {
	batchSize := opts.NumBatch
	if batchSize <= 0 {
		return 0
	}
	if opts.NumCtx > 0 {
		batchSize = min(batchSize, opts.NumCtx*max(numParallel, 1))
	}
	return batchSize
}

func appendLlamaServerLogArgs(params []string) []string {
	// llama.cpp maps core INFO messages (including memory/offload accounting)
	// to common TRACE (4), while its server uses INFO (3). Keep both visible.
	verbosity := "4"
	if envconfig.LogLevel() <= slog.LevelDebug {
		verbosity = "5"
	}
	return append(params,
		"--log-verbosity", verbosity,
		"--no-log-prefix",
		"--no-log-timestamps",
	)
}

func appendBatchArgs(params []string, opts api.Options, embedding bool, numParallel int) []string {
	if embedding {
		params = append(params, "--embedding")
		if batchSize := embeddingBatchSize(opts, numParallel); batchSize > 0 {
			params = append(params, "-b", strconv.Itoa(batchSize), "-ub", strconv.Itoa(batchSize))
		}
		return params
	}

	if opts.NumBatch > 0 {
		ubatch := physicalGenerationBatch(opts)
		params = append(params, "-b", strconv.Itoa(opts.NumBatch), "-ub", strconv.Itoa(ubatch))
	} else if opts.NumUbatch > 0 {
		params = append(params, "-ub", strconv.Itoa(opts.NumUbatch))
	}
	return params
}

// LlamaServerFlashAttention resolves the flash-attention mode passed to llama-server.
func LlamaServerFlashAttention(gpus []ml.DeviceInfo) ml.FlashAttentionType {
	enabled := envconfig.FlashAttention(false)
	userSet := enabled == envconfig.FlashAttention(true)
	if userSet {
		if enabled {
			return ml.FlashAttentionEnabled
		}
		return ml.FlashAttentionDisabled
	}

	if !ml.FlashAttentionSupported(gpus) {
		return ml.FlashAttentionDisabled
	}
	return ml.FlashAttentionAuto
}

func LlamaServerFlashAttentionForOptions(gpus []ml.DeviceInfo, opts api.Options) ml.FlashAttentionType {
	if value, exists := opts.RunnerEnv["OLLAMA_FLASH_ATTENTION"]; exists {
		switch value {
		case "1":
			return ml.FlashAttentionEnabled
		case "0":
			return ml.FlashAttentionDisabled
		}
		if ml.FlashAttentionSupported(gpus) {
			return ml.FlashAttentionAuto
		}
		return ml.FlashAttentionDisabled
	}
	if value, exists := opts.RunnerEnv["LLAMA_ARG_FLASH_ATTN"]; exists && value != "" {
		if value == "on" {
			return ml.FlashAttentionEnabled
		}
		if value == "off" {
			return ml.FlashAttentionDisabled
		}
		if ml.FlashAttentionSupported(gpus) {
			return ml.FlashAttentionAuto
		}
		return ml.FlashAttentionDisabled
	}
	return LlamaServerFlashAttention(gpus)
}

func appendFlashAttentionArgs(params []string, gpus []ml.DeviceInfo) []string {
	switch LlamaServerFlashAttention(gpus) {
	case ml.FlashAttentionEnabled:
		return append(params, "--flash-attn", "on")
	case ml.FlashAttentionDisabled:
		return append(params, "--flash-attn", "off")
	default:
		return append(params, "--flash-attn", "auto")
	}
}

// appendLoadModeArgs selects llama-server's single model loading mode. Direct I/O
// skips the page cache on load for integrated CUDA/ROCm GPUs, which share system
// memory with the CPU and would otherwise double-buffer weights.
func appendLoadModeArgs(params []string, opts api.Options, gpus []ml.DeviceInfo) []string {
	for _, g := range gpus {
		if runtime.GOOS == "linux" && g.Integrated && (strings.EqualFold(g.Library, "CUDA") || strings.EqualFold(g.Library, "ROCm")) {
			return append(params, "--load-mode", "dio")
		}
	}

	if opts.UseMMap != nil && !*opts.UseMMap {
		return append(params, "--load-mode", "none")
	}

	return params
}

func appendMainGPUArgs(params []string, opts api.Options) []string {
	if opts.MainGPU == nil {
		return params
	}

	return append(params, "--split-mode", "none", "--main-gpu", strconv.Itoa(*opts.MainGPU))
}

func appendMMProjArgs(params []string, launch llamaServerLaunchConfig) []string {
	if len(launch.projectors) == 0 {
		return params
	}

	params = append(params, "--mmproj", launch.projectors[0])
	if disable, reason := launch.mmprojOffloadDisabled(); disable {
		slog.Info("disabling multimodal projector offload", "reason", reason, "model", launch.modelPath, "projector", launch.projectors[0])
		params = append(params, "--no-mmproj-offload")
	}

	return params
}

func (launch llamaServerLaunchConfig) mmprojOffloadDisabled() (bool, string) {
	if launch.requiresMMProjGPUOffload() {
		return false, ""
	}
	if launch.forceNoMMProjOffload {
		return true, "startup-oom-retry"
	}
	return shouldDisableMMProjOffload(launch.opts, launch.gpus, launch.modelLayers, launch.mmprojMemory)
}

func (launch llamaServerLaunchConfig) requiresMMProjGPUOffload() bool {
	if launch.opts.GPUExclusive != nil && *launch.opts.GPUExclusive {
		return true
	}
	// Gemma3n's MobileNetV5 projector silently produces corrupted image
	// embeddings when it runs on the CPU backend, so keep it on the GPU
	// whenever one is in play.
	return launch.modelArch == "gemma3n" && launch.opts.NumGPU != 0 && len(launch.gpus) > 0
}

// Match the scheduler's per-device budget. The caller accounts for its
// own scratch space separately from the operator's VRAM reserve.
func unreservedVRAM(gpu ml.DeviceInfo) uint64 {
	free := gpu.FreeMemory
	if gpu.TotalMemory > 0 {
		free = min(free, gpu.TotalMemory)
	}
	return free - min(free, envconfig.GpuOverhead())
}

func shouldDisableMMProjOffload(opts api.Options, gpus []ml.DeviceInfo, modelLayers, mmprojMemory uint64) (bool, string) {
	if opts.NumGPU == 0 {
		return true, "cpu-only"
	}
	if opts.NumGPU > 0 && modelLayers > 0 && uint64(opts.NumGPU) < modelLayers {
		return true, "partial-text-offload"
	}

	requiredMemory := vramAdd(mmprojMemory, mmprojOffloadHeadroom)
	// The runner limit applies to its own allocations. The per-device
	// reserve protects free space outside that limit, so check both bounds
	// independently. GPU-exclusive and GPU-only projectors bypass this check.
	if limit := opts.GPUVRAMLimitMiB; limit != nil && *limit > 0 && vramMul(uint64(*limit), bytesPerMiB) < requiredMemory {
		return true, "limited-vram"
	}
	for _, gpu := range gpus {
		// Zero free on a device with known capacity means exhausted.
		// Leave placement to the runner only if discovery reported neither.
		if gpu.TotalMemory == 0 && gpu.FreeMemory == 0 {
			continue
		}
		if unreservedVRAM(gpu) < requiredMemory {
			return true, "limited-vram"
		}
	}

	return false, ""
}

func (launch llamaServerLaunchConfig) extraEnvsForStart(nativeProjectorFit bool) map[string]string {
	// Runners with our projector lifecycle measure placement by device during fit.
	// Adding the historical weight and scratch allowance here counts vision twice.
	if nativeProjectorFit {
		return launch.extraEnvs
	}
	pad, ok := launch.mmprojFitTargetMiB()
	if !ok {
		return launch.extraEnvs
	}

	if existing, ok := launch.extraEnvs[llamaArgFitTargetEnv]; ok && existing != "" {
		existingTarget, err := strconv.ParseUint(existing, 10, 64)
		if err != nil {
			slog.Warn("invalid llama-server fit target", "env", llamaArgFitTargetEnv, "value", existing, "error", err)
			return launch.extraEnvs
		}

		envs := cloneStringMap(launch.extraEnvs)
		envs[llamaArgFitTargetEnv] = strconv.FormatUint(vramAdd(existingTarget, pad), 10)
		return envs
	}

	_, explicit := launch.extraEnvs[llamaArgFitTargetEnv]
	if _, ok := os.LookupEnv(llamaArgFitTargetEnv); ok && !explicit {
		// Preserve an inherited user override. SetupLlamaServerCommandEnv
		// will pass it through unless extraEnvs overrides it.
		return launch.extraEnvs
	}

	envs := cloneStringMap(launch.extraEnvs)
	envs[llamaArgFitTargetEnv] = strconv.FormatUint(pad, 10)
	return envs
}

func (launch llamaServerLaunchConfig) mmprojFitTargetMiB() (uint64, bool) {
	// The separate engine measures the projector graph and includes it
	// in fit automatically. Padding twice can spill otherwise resident experts.
	if nativeEngineDirectory(launch.modelArch) != "" {
		return 0, false
	}
	if len(launch.projectors) == 0 || launch.mmprojMemory == 0 {
		return 0, false
	}
	if disable, _ := launch.mmprojOffloadDisabled(); disable {
		return 0, false
	}

	requiredMemory := vramAdd(launch.mmprojMemory, mmprojOffloadHeadroom)
	return 1 + (requiredMemory-1)/bytesPerMiB, true
}

// mmprojMemoryRequirement is a stopgap until fit accounts for mmproj memory directly.
func mmprojMemoryRequirement(modelPath string, f *gguf.Model, projectors []string) (uint64, error) {
	if len(projectors) == 0 {
		return 0, nil
	}

	if projectors[0] == modelPath {
		if f == nil {
			return 0, errors.New("read inline mmproj metadata: missing model metadata")
		}
		size := f.Tensors().Size("v.", "mm.", "a.")
		if size == 0 {
			return 0, errors.New("read inline mmproj metadata: no projector tensors found")
		}
		return size, nil
	}

	projector, err := LoadModel(projectors[0], 1024)
	if err != nil {
		return 0, fmt.Errorf("read mmproj metadata %q: %w", projectors[0], err)
	}
	size := projector.Tensors().Size()
	if size == 0 {
		return 0, fmt.Errorf("read mmproj metadata %q: no projector tensors found", projectors[0])
	}
	return size, nil
}

func appendJinjaArgs(params []string, config LlamaServerConfig) []string {
	if config.DisableJinja {
		// Go-rendered chat paths send already-rendered prompts through completion
		// endpoints. Override any GGUF chat template so llama-server startup
		// does not parse an unused model template. llama-server still requires a
		// template name, so chatml is a startup-only placeholder and must not be
		// used for request routing.
		return append(params, "--no-jinja", "--chat-template", "chatml")
	}

	return params
}

func appendContextShiftArgs(params []string, opts api.Options, enabled bool) []string {
	if !enabled {
		return params
	}

	params = append(params, "--context-shift")
	if opts.NumKeep > 0 {
		params = append(params, "--keep", strconv.Itoa(opts.NumKeep))
	}

	return params
}

const (
	draftTypeMTP     = "draft-mtp"
	draftTypeEagle3  = "draft-eagle3"
	draftTypeDFlash  = "draft-dflash"
	draftTypeDFlash2 = "draft-dflash2"
	draftTypeDSpark  = "draft-dspark"
	draftTypeSimple  = "draft-simple"
)

func appendDraftArgs(params []string, draftType, draftModelPath string, opts api.Options, parallel int) []string {
	if opts.SpeculativeType != "" && opts.SpeculativeType != "auto" {
		draftType = opts.SpeculativeType
		switch draftType {
		case "none":
			return append(params, "--spec-type", "none")
		case draftTypeSimple, draftTypeMTP, draftTypeEagle3, draftTypeDFlash, draftTypeDFlash2, draftTypeDSpark:
			// An explicit draft algorithm still needs its configured sidecar.
		default:
			// Self-speculative algorithms use the target without a draft model.
			draftModelPath = ""
		}
	}
	if draftType == "" && draftModelPath == "" {
		return params
	}
	if opts.DraftNumPredict <= 0 {
		return params
	}

	if draftType == draftTypeDFlash2 && draftModelPath != "" && parallel == 1 && opts.NumGPU != 0 &&
		opts.DraftNumPredict == 15 && physicalGenerationBatch(opts) >= 128 &&
		gpuNativeEnvironment(opts, "WILDLLAMA_MUSE_LOOKUP") != "0" {
		// This widens only verified copies of the prompt. DFlash-2 keeps its
		// trained block size and ordinary generation still uses the assistant.
		params = append(params, "--spec-type", "ngram-simple,draft-dflash2",
			"--spec-ngram-simple-size-n", "12", "--spec-ngram-simple-size-m", "127")
	} else if draftType != "" {
		params = append(params, "--spec-type", draftType)
	}
	params = append(params, "--spec-draft-n-max", strconv.Itoa(opts.DraftNumPredict))
	if draftType == draftTypeMTP {
		params = append(params, "--spec-draft-backend-sampling")
	}
	if draftModelPath != "" {
		params = append(params, "--spec-draft-model", draftModelPath)
	}
	return params
}

// ExternalDraftType identifies a separate GGUF drafter without loading its weights.
func ExternalDraftType(path string, shards ...string) (string, error) {
	f, err := LoadModel(path, 1, shards...)
	if err != nil {
		return "", fmt.Errorf("load draft model metadata: %w", err)
	}
	// Report the actual algorithm to /api/show. Only the launch path can
	// omit --spec-type when native detection already sees the Markov head.
	return externalDraftType(f), nil
}

// Native DSpark detection reads only the first GGUF. For split drafts,
// pass the algorithm resolved from all shards so a Markov head in a later
// part cannot be mistaken for ordinary DFlash.
func draftLaunchType(kind string, shards []string) string {
	if kind == draftTypeDSpark && len(shards) == 0 {
		return ""
	}
	return kind
}

func externalDraftType(f *gguf.Model) string {
	if f.KV().Architecture() == "dflash" {
		// DFlash and DSpark share an architecture; a Markov head selects
		// the separate DSpark algorithm in the native runner.
		if f.Tensors().Has("markov_w1.weight") {
			return draftTypeDSpark
		}
		if isMuseDFlash2(f) {
			return draftTypeDFlash2
		}
		return draftTypeDFlash
	}
	if hasMTPDraft(f) {
		return draftTypeMTP
	}
	if f.KV().Architecture() == "eagle3" {
		return draftTypeEagle3
	}
	return ""
}

func hasMTPDraft(f *gguf.Model) bool {
	return f != nil && HasEmbeddedMTP(f.KV(), f.Tensors())
}

// HasEmbeddedMTP checks GGUF metadata without loading weights.
func HasEmbeddedMTP(kv *gguf.Metadata, tensors gguf.Tensors) bool {
	if kv.Uint("nextn_predict_layers") > 0 {
		return true
	}
	switch kv.Architecture() {
	case "qwen35", "qwen35moe":
		return tensors.HasPrefix("mtp.")
	default:
		return false
	}
}

func resolveDraftConfig(f *gguf.Model, opts api.Options, config *LlamaServerConfig) (string, error) {
	plan, err := config.PrepareDraft(f, opts)
	return draftLaunchType(plan.kind, config.DraftModelShardPaths), err
}

// DraftPlan holds the selected header for all admission passes of one load.
// It contains no weights and is never persisted in a placement fingerprint.
type DraftPlan struct {
	kind  string
	model *gguf.Model
}

// Qwen4 and NemoChonk consume a family-specific hidden state. Do not
// impose their contract on architectures with trained projection bridges.
func validatePairedMTP(target, draft *gguf.Metadata) error {
	arch, head := target.Architecture(), draft.Architecture()
	paired := func(a string) bool { return a == "qwen4exp" || a == NemoChonkArchitecture }
	if !paired(arch) && !paired(head) {
		return nil
	}
	if arch != head {
		return fmt.Errorf("%s MTP head is incompatible with %s target", head, arch)
	}
	if blocks, ok := draft.UintOK("block_count"); ok && draft.Uint("nextn_predict_layers") > blocks {
		return fmt.Errorf("%s MTP prediction layers exceed block count", arch)
	}
	for _, key := range []string{"embedding_length", "hyper_connection.count"} {
		t, tok := target.UintOK(key)
		d, dok := draft.UintOK(key)
		if (target.Has(key) && (!tok || t == 0)) || (draft.Has(key) && (!dok || d == 0)) {
			return fmt.Errorf("invalid %s MTP %s", arch, key)
		}
		if tok && dok && t != d {
			return fmt.Errorf("%s MTP %s %d does not match target %d", arch, key, d, t)
		}
	}
	t, tok := target.KeyValue("tokenizer.ggml.tokens").ArrayLen()
	d, dok := draft.KeyValue("tokenizer.ggml.tokens").ArrayLen()
	if tok && dok && t != d {
		return fmt.Errorf("%s MTP vocabulary size %d does not match target %d", arch, d, t)
	}
	return nil
}

// PrepareDraft resolves the same sidecar for admission and launch. Disabled
// and self-speculative profiles must work even after the file was removed.
func (config *LlamaServerConfig) PrepareDraft(f *gguf.Model, opts api.Options) (DraftPlan, error) {
	mode := opts.SpeculativeType
	var plan DraftPlan
	// This is a result of resolving the current target. A prior admission
	// pass cannot supply evidence of an embedded head for another GGUF.
	config.EnableMTP = false
	clearExternal := func() {
		config.DraftModelPath, config.DraftModelShardPaths, config.DraftRevision = "", nil, ""
		plan = DraftPlan{}
	}
	if opts.DraftNumPredict <= 0 || mode == "none" || strings.HasPrefix(mode, "ngram-") {
		clearExternal()
		return plan, nil
	}
	if config.DraftModelPath != "" {
		// Keep layer arrays for the memory plan. Immutable blobs reuse the
		// parsed header on launch; mutable profile paths are revalidated.
		model, err := LoadModel(config.DraftModelPath, 1024, config.DraftModelShardPaths...)
		if err != nil {
			return DraftPlan{}, fmt.Errorf("load draft model metadata: %w", err)
		}
		plan = DraftPlan{kind: externalDraftType(model), model: model}
		// A full model can use its own trunk even with optional MTP layers.
		// Feature-conditioned heads need their native algorithm and cannot
		// serve as independent draft models.
		if mode == draftTypeSimple {
			switch plan.kind {
			case draftTypeDFlash, draftTypeDFlash2, draftTypeDSpark, draftTypeEagle3:
				return DraftPlan{}, fmt.Errorf("%s cannot use a %s draft model", mode, plan.kind)
			case draftTypeMTP:
				if layers, mtp, _, known := estimateMemoryLayers(model.KV()); known && layers == mtp {
					return DraftPlan{}, fmt.Errorf("%s requires a standalone model with a trunk", mode)
				}
			}
			plan.kind = draftTypeSimple
		}
		if mode == draftTypeMTP && plan.kind != draftTypeMTP && hasMTPDraft(f) {
			clearExternal()
		} else if (mode == draftTypeMTP || mode == draftTypeEagle3) && mode != plan.kind {
			if plan.kind == "" {
				return DraftPlan{}, fmt.Errorf("%s requires a matching draft head, missing from %s GGUF", mode, model.KV().Architecture())
			}
			return DraftPlan{}, fmt.Errorf("%s cannot use a %s draft model", mode, plan.kind)
		}
		if plan.kind == draftTypeMTP && f != nil {
			if err := validatePairedMTP(f.KV(), model.KV()); err != nil {
				return DraftPlan{}, err
			}
		}
	}
	if plan.kind == draftTypeDFlash2 || mode == draftTypeDFlash2 || (plan.kind == draftTypeDFlash && f != nil && f.KV().Architecture() == MuseGlimmerArchitecture) {
		if plan.kind != draftTypeDFlash2 {
			return DraftPlan{}, fmt.Errorf("Muse Glimmer DFlash-2 requires its matching assistant GGUF with a selector head")
		}
		if f == nil {
			return DraftPlan{}, fmt.Errorf("missing target for Muse Glimmer DFlash-2")
		}
		if err := ValidateMuseAssistant(f.KV(), plan.model, opts.DraftNumPredict); err != nil {
			return DraftPlan{}, err
		}
	}
	if mode == draftTypeDFlash && plan.kind != draftTypeDFlash {
		return DraftPlan{}, fmt.Errorf("draft-dflash requires a separate DRAFT GGUF with DFlash architecture")
	}
	if mode == draftTypeDSpark && plan.kind != draftTypeDSpark {
		return DraftPlan{}, fmt.Errorf("draft-dspark requires a separate DFlash GGUF with a Markov head")
	}
	if plan.kind == draftTypeDFlash && f != nil {
		if err := validateDFlashBlockDraft(f.KV(), plan.model.KV(), opts.RunnerEnv["WILDLLAMA_QWEN4_LOOP"] == "t3"); err != nil {
			return DraftPlan{}, err
		}
	}
	if config.DraftModelPath == "" {
		if mode == draftTypeEagle3 || mode == draftTypeSimple {
			return DraftPlan{}, fmt.Errorf("%s requires a separate DRAFT GGUF", mode)
		}
		if hasMTPDraft(f) {
			config.EnableMTP = true
			plan.kind = draftTypeMTP
		} else if mode == draftTypeMTP {
			// appendDraftArgs forwards explicit modes even when the automatic
			// plan is empty. Fail before allocating an unusable target context.
			return DraftPlan{}, fmt.Errorf("draft-mtp requires an embedded MTP head or a separate matching DRAFT GGUF")
		}
	}
	return plan, nil
}

// The native context counter is 32-bit. Include per-slot KV padding as in
// EstimateServerVRAM, even if the unpadded -c argument itself fits.
func validNativeContext(tokens, parallel int) bool {
	return parallel > 0 && parallel <= math.MaxInt32 && tokens >= 0 &&
		vramRoundUp(uint64(tokens), 256) <= uint64(math.MaxUint32)/uint64(parallel) && tokens <= math.MaxInt/parallel
}

// NewLlamaServerRunner creates a new llama-server runner that wraps the upstream llama-server binary.
func NewLlamaServerRunner(
	gpus []ml.DeviceInfo,
	modelPath string,
	f *gguf.Model,
	adapters, projectors []string,
	opts api.Options,
	numParallel int,
	kvCacheType string,
	config LlamaServerConfig,
) (LlamaServer, error) {
	if !validNativeContext(opts.NumCtx, numParallel) {
		return nil, fmt.Errorf("invalid native context size for num_ctx=%d and parallel=%d", opts.NumCtx, numParallel)
	}
	if opts.RunnerEnv != nil {
		validated, err := api.ParseRunnerEnvironment(opts.RunnerEnv)
		if err != nil {
			return nil, err
		}
		opts.RunnerEnv = validated
	}
	var err error
	var execution api.GPUExecutionConfig
	opts, execution, err = api.NormalizeGPUExecution(opts)
	if err != nil {
		return nil, err
	}
	hostExperts := explicitHostExperts(opts, f.KV())
	if err := validateGPUExecution(opts, gpus, f.KV().BlockCount()+1, hostExperts); err != nil {
		return nil, err
	}
	// Check if this is an embedding model
	arch := f.KV().Architecture()
	var companion companionChoice
	if runtime.GOOS == "windows" && nativeEngineDirectory(arch) != "" {
		companion, err = selectCompanion(arch, gpus, opts)
		if err != nil {
			return nil, err
		}
		gpus = companion.gpus
		opts = companion.launchOptions(opts)
	} else if CPUOnlyRequested(opts) {
		gpus, opts.NumGPU, opts.MainGPU = nil, 0, nil
	}
	isEmbedding := f.KV().Has("pooling_type")
	ternaryGains := arch == MuseGlimmerArchitecture && hasTernaryGains(f.KV())
	if ternaryGains && !isEmbedding {
		opts = ternaryLaunchOptions(opts, gpus, f.FileSize())
	}
	decisionType := f.KV().String("decision.type")
	if opts.NumUbatch > 0 && (isEmbedding || f.KV().Uint("decision.block_count") > 0) {
		physical := embeddingBatchSize(opts, numParallel)
		if !isEmbedding {
			physical, _ = LlamaServerBatch(f, opts, true)
		}
		if opts.NumUbatch < physical {
			return nil, fmt.Errorf("num_ubatch must be at least %d for this whole-prompt model", physical)
		}
	}

	// Older Ollama-format GGUFs store vision tensors (v.*, mm.*) inline in
	// the main model file rather than in a separate projector layer. When
	// the arch has a llama/compat clip handler, we can point --mmproj at
	// the same file and the in-process shim translates the two views.
	//
	// If we auto-enable --mmproj for an arch whose clip handler doesn't
	// exist yet, upstream's clip loader sees un-translated Ollama tensors
	// and aborts model load. So gate on an explicit allowlist that mirrors
	// the compat layer's clip-side coverage in llama/compat/.
	if len(projectors) == 0 && InlineVisionProjectorType(arch) != "" && f.Tensors().HasPrefix("v.") {
		projectors = []string{modelPath}
		config.ContextShift = false
	}
	mmprojMemory, err := mmprojMemoryRequirement(modelPath, f, projectors)
	if err != nil {
		return nil, err
	}
	draftPlan, err := config.PrepareDraftForDevices(f, opts, gpus, numParallel)
	draftType := draftLaunchType(draftPlan.kind, config.DraftModelShardPaths)
	if err != nil {
		return nil, err
	}
	modelFiles := f.Files()
	splitModel, err := materializeSplitModels(modelFiles, projectors, config)
	if err != nil {
		return nil, err
	}
	identity, stableSplits := splitIdentities(splitModel, modelFiles, config)
	config.DraftModelPath = splitModel.draftModelPath

	gpuLibs := ml.LibraryPaths(gpus)
	if companion.runtimeDir != "" {
		gpuLibs = []string{companion.runtimeDir}
	}
	status := NewStatusWriter(os.Stderr)

	// memWriter wraps the status writer and parses buffer size lines from llama-server logs
	memWriter := &memoryParsingWriter{inner: status, hostExpertOverride: hostExperts}

	mediaMarker := newLlamaServerMediaMarker()
	extraEnvs := ml.GetDevicesEnv(gpus)
	serverEnvs := make(map[string]string, len(extraEnvs)+1)
	for k, v := range extraEnvs {
		serverEnvs[k] = v
	}
	serverEnvs["LLAMA_MEDIA_MARKER"] = mediaMarker
	for key, value := range opts.RunnerEnv {
		serverEnvs[key] = value
	}
	setMOERuntimeEnvironment(serverEnvs, execution.Runtime)
	if useAutomaticCUDAKV(opts, gpus, arch, isEmbedding) {
		// Commit progressively on single-GPU text runners. Preserve explicit full/initial
		// layouts and use the same value for placement, diagnostics and the child.
		initial := 1024
		opts.KVCacheInitialTokens = &initial
		execution.KVCacheInitialTokens = initial
	}
	setKVCacheInitialEnvironment(serverEnvs, execution.KVCacheInitialTokens)
	// Only resolved CLI flags carry these policies; clear inherited native aliases
	// so an explicit API false cannot accidentally re-enable the mode in the child.
	serverEnvs["LLAMA_ARG_GPU_EXCLUSIVE"] = ""
	serverEnvs["LLAMA_ARG_GPU_VRAM_LIMIT_MIB"] = ""
	serverEnvs["LLAMA_ARG_GPU_DIAGNOSTICS"] = ""
	serverEnvs["WILDLLAMA_ACTIVITY"] = "1"
	if value, exists := opts.RunnerEnv["OLLAMA_KV_CACHE_TYPE"]; exists {
		kvCacheType = value
	}

	launch := llamaServerLaunchConfig{
		companionExe:  companion.exe,
		modelPath:     splitModel.modelPath,
		modelBlobPath: modelFiles[0],
		splitIdentity: identity,
		modelArch:     arch,
		ternaryGains:  ternaryGains,
		modelExperts:  f.KV().ExpertCount(),
		draftType:     draftType,
		projectors:    slices.Clone(splitModel.projectors),
		mmprojMemory:  mmprojMemory,
		modelLayers:   f.KV().BlockCount() + 1,
		adapters:      slices.Clone(adapters),
		opts:          opts,
		numParallel:   numParallel,
		kvCacheType:   kvCacheType,
		embedding:     isEmbedding,
		decision:      decisionType != "",
		config:        config,
		gpus:          slices.Clone(gpus),
		gpuLibs:       slices.Clone(gpuLibs),
		extraEnvs:     cloneStringMap(serverEnvs),
	}

	if arch == MuseGlimmerArchitecture && draftPlan.model != nil {
		launch.museDraftBytes = draftPlan.model.FileSize()
	}
	launch.handoff = newImageHandoff(launch, !stableSplits)
	s := &llamaServerRunner{
		client:           newLlamaServerHTTPClient(),
		status:           status,
		options:          opts,
		modelPath:        modelPath,
		splitDirs:        splitModel.dirs,
		mediaMarker:      mediaMarker,
		vramByDevice:     make(map[string]uint64),
		systemFreeAtLoad: make(map[string]uint64),
		gpus:             launch.gpus,
		metadata:         f,
		totalLayers:      f.KV().BlockCount() + 1,
		rawEmbeddings:    legacyEmbeddingsWereRaw(f.KV()),
		sem:              semaphore.NewWeighted(int64(numParallel)),
		launch:           launch,
		output:           memWriter,
	}
	// Point the memory parsing writer at this runner so values are updated as logs stream in
	memWriter.runner = s

	if err := s.startProcess(); err != nil {
		_ = s.removeSplitDirs()
		msg := s.lastErrMsg()
		return nil, fmt.Errorf("error starting llama-server: %v %s", err, msg)
	}

	return s, nil
}

func cloneStringMap(src map[string]string) map[string]string {
	dst := make(map[string]string, len(src))
	for k, v := range src {
		dst[k] = v
	}
	return dst
}

func legacyEmbeddingsWereRaw(kv *gguf.Metadata) bool {
	arch := kv.Architecture()
	if !kv.Has("pooling_type") {
		return false
	}

	// Legacy /api/embeddings returned runner output, so preserve only old raw embed paths.
	switch arch {
	case "bert":
		if kv.String("tokenizer.ggml.model", "bert") != "bert" {
			return true
		}
		return !kv.Bool("normalize_embeddings", true)
	case "nomic-bert", "nomic-bert-moe":
		return !kv.Bool("normalize_embeddings", false)
	case "gemma3", "gemma-embedding", "qwen3":
		return false
	default:
		return false
	}
}

func (s *llamaServerRunner) startProcess() error {
	s.processMu.Lock()
	defer s.processMu.Unlock()
	if s.closed {
		return errRunnerClosed
	}
	port, err := runnerport.Reserve()
	if err != nil {
		return err
	}
	cmd, err := startLlamaServer(s.launch, s.output, port)
	if err != nil {
		port.Release()
		return err
	}

	s.cmd = cmd
	s.port = port.Number()
	s.done = make(chan struct{})
	s.pending, s.cancelPending = context.WithCancel(context.Background())
	cancelPending := s.cancelPending
	s.doneErr = nil
	s.loadStart = time.Now()
	s.startLoadTracking(s.loadStart)

	// Reap subprocess when it exits.
	grammars := schemaGrammars
	go func(cmd *exec.Cmd, done chan struct{}) {
		err := cmd.Wait()
		s.status.finishLog()
		cancelPending()
		port.Release()
		s.doneErr = err
		if msg := s.lastErrMsg(); err != nil && msg != "" {
			slog.Error("llama-server terminated", "error", err, "exit", ExitStatusFromError(err))
			s.doneErr = errors.New(msg)
		}
		close(done)
		grammars.retire(done)
	}(s.cmd, s.done)

	return nil
}

// QwenVisionMinTokens is shared with the fallback history budget. The exact
// native counter remains authoritative, including for mixed media prompts.
func QwenVisionMinTokens(modelArch string, opts *api.Options) int {
	switch modelArch {
	case "qwen2vl", "qwen25vl", "qwen3vl", "qwen3vlmoe":
		// Upstream mtmd warns that Qwen-VL needs at least 1024 image tokens for
		// correct grounding/counting behavior; the GGUF metadata default is too low.
		return 1024
	case "qwen4exp":
		// Grounding is opt-in. Ordinary chat retains the projector's own
		// minimum, especially with small source images and tight input budgets.
		if opts != nil && gpuNativeEnvironment(*opts, "WILDLLAMA_QWEN4_VISION_DETAIL") == "1" {
			return 1024
		}
	}
	return 0
}

func qwenVLServerArgs(modelArch string, opts *api.Options) []string {
	if n := QwenVisionMinTokens(modelArch, opts); n > 0 {
		return []string{"--image-min-tokens", strconv.Itoa(n)}
	}
	return nil
}

// Load waits for llama-server to finish loading the model. llama-server loads
// the model at startup and auto-detects GPU layers, so this just waits for
// health to report ready. The scheduler handles full-fit preflight for
// llama-server before this point.
func (s *llamaServerRunner) Load(ctx context.Context, systemInfo ml.SystemInfo, _ []ml.DeviceInfo, _ bool) ([]ml.DeviceID, error) {
	slog.Info("loading model via llama-server", "model", s.modelPath)

	if err := s.waitUntilRunningWithStartupRetries(ctx, s.WaitUntilRunning, s.startProcess); err != nil {
		return nil, err
	}
	if err := s.restoreImageHandoff(ctx); err != nil {
		// A failed clear leaves an indeterminate native slot. Use a fresh runner.
		if stop := s.stopProcess(); stop != nil {
			return nil, errors.Join(err, stop)
		}
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		s.resetLoadAccounting()
		if err := s.startProcess(); err != nil {
			return nil, err
		}
		if err := s.WaitUntilRunning(ctx); err != nil {
			return nil, err
		}
	}
	// A failed handoff may require a fresh child with exactly the same
	// target and draft shard paths. Release aliases after the last restart.
	if err := s.removeSplitDirs(); err != nil {
		slog.Debug("split GGUF alias cleanup deferred until runner shutdown", "error", err)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	s.processMu.RLock()
	stopped := s.closed || s.pending != nil && s.pending.Err() != nil
	s.processMu.RUnlock()
	if stopped {
		return nil, errRunnerClosed
	}
	s.rememberPlacement()

	// Verify that buffer size parsing captured GPU allocations.
	// If parsing failed (e.g., llama-server log format changed), warn so the
	// issue is visible in logs when users report problems.
	if len(s.gpus) > 0 && !s.hasParsedVRAM() {
		slog.Warn("llama-server VRAM tracking: no per-device buffer sizes were parsed from "+
			"llama-server logs. VRAM accounting will be inaccurate. This may indicate a "+
			"change in llama-server's log format â€” check for 'buffer size' lines in the output.",
			"model", s.modelPath, "gpus", len(s.gpus))
	}

	// Report only devices actually selected for this child. A companion can
	// require CPU placement even when the primary engine discovered CUDA.
	gpus := s.gpus
	if s.options.MainGPU != nil && *s.options.MainGPU >= 0 && *s.options.MainGPU < len(gpus) {
		return []ml.DeviceID{gpus[*s.options.MainGPU].DeviceID}, nil
	}

	// Return device IDs for all GPUs when llama-server manages layer placement itself.
	deviceIDs := make([]ml.DeviceID, len(gpus))
	for i, g := range gpus {
		deviceIDs[i] = g.DeviceID
	}

	return deviceIDs, nil
}

func (s *llamaServerRunner) retryWithMMProjCPUOffload(ctx context.Context, loadErr error, restart func() error) (bool, error) {
	if !s.shouldRetryMMProjCPUOffload(loadErr) {
		return false, nil
	}

	slog.Warn("llama-server startup failed with projector GPU offload; retrying with projector CPU offload", "model", s.modelPath, "error", loadErr)
	s.mmprojOffloadOOMRetried = true

	if err := s.stopProcess(); err != nil {
		return false, fmt.Errorf("llama-server startup failed before projector CPU offload retry: %w; error stopping failed process: %v", loadErr, err)
	}
	s.resetLoadAccounting()
	if err := ctx.Err(); err != nil {
		return false, fmt.Errorf("projector CPU offload startup retry cancelled before restart: %w", err)
	}
	s.memoryMu.Lock()
	s.launch.forceNoMMProjOffload = true
	s.memoryMu.Unlock()
	if err := restart(); err != nil {
		return false, fmt.Errorf("llama-server startup failed before projector CPU offload retry: %w; error starting retry: %v", loadErr, err)
	}
	return true, nil
}

func (s *llamaServerRunner) shouldRetryMMProjCPUOffload(err error) bool {
	if s.launch.opts.GPUExclusive != nil && *s.launch.opts.GPUExclusive {
		return false
	}
	if err == nil || s.mmprojOffloadOOMRetried || !IsOutOfMemory(err) || len(s.launch.projectors) == 0 {
		return false
	}
	if s.launch.requiresMMProjGPUOffload() {
		return false
	}
	// llama-server --fit can select a text-layer placement that fits before
	// mtmd/CLIP allocates the multimodal projector. Retry once with the
	// projector on CPU so the scheduler can keep the text model placement.
	disabled, _ := s.launch.mmprojOffloadDisabled()
	return !disabled
}

func (s *llamaServerRunner) resetLoadAccounting() {
	s.memoryMu.Lock()
	defer s.memoryMu.Unlock()

	s.memTotal = 0
	s.memGPU = 0
	s.memModelFileBacked = 0
	s.memCPUMappedModel = 0
	s.memAuxiliaryHost, s.memHostExperts = 0, false
	s.moeRAMWeightLimit = 0
	s.gpuLayers = 0
	s.totalLayers = s.launch.modelLayers
	s.layerPlacementObserved = false
	s.gpuLayerOverflow = 0
	for k := range s.vramByDevice {
		delete(s.vramByDevice, k)
	}
	for k := range s.systemFreeAtLoad {
		delete(s.systemFreeAtLoad, k)
	}
	// stopProcess has reaped the failed child and its output goroutines before
	// this reset. Neither a partial log line nor a previous managed-VRAM sample
	// may become an observation of the replacement process.
	if s.output != nil {
		s.output.buffers = nil
		s.output.totals = bufferTotals{}
		s.output.buffersChanged = false
		s.output.targetContext = memoryContextState{}
		s.output.draftContext = memoryContextState{}
		s.output.tail = nil
		s.output.discardingLine = false
		s.output.draftLoading = false
		s.output.draftPreloaded = false
		s.output.draftWeightLimit = 0
		s.output.boundedExpertCache = 0
		s.output.overflowByDevice = nil
		s.output.managedMappings = false
		s.output.kvCommitted = nil
		s.output.projectorState = ""
		s.output.projectorProgress = nil
	}
	s.loadActivity.Store(0)
	s.loadTracking.Store(false)
	if s.status != nil {
		s.status.activityMu.Lock()
		s.status.lastErrMsg = ""
		s.status.statusTailStart = 0
		s.status.activityTail = nil
		s.status.priorDiagnosticLine = false
		s.status.oversizedLine = 0
		s.status.lastCUDAReservation = ""
		s.status.kvReserveDiagnostic = ""
		s.status.weightSamples = nil
		s.status.memoryErrorMu.Lock()
		s.status.memoryErrorMessage = ""
		s.status.memoryErrorMu.Unlock()
		s.status.activity = RuntimeActivity{}
		s.status.activity.setPhase("starting", time.Now().UnixMilli())
		s.status.activityMu.Unlock()
	}
}

func (s *llamaServerRunner) hasParsedVRAM() bool {
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()

	_, observed := s.status.managedVRAM()
	return len(s.vramByDevice) > 0 || (len(s.gpus) == 1 && observed)
}

func (s *llamaServerRunner) startLoadTracking(t time.Time) {
	if s == nil {
		return
	}
	s.loadTracking.Store(true)
	s.noteLoadActivity(t)
}

func (s *llamaServerRunner) stopLoadTracking() {
	if s == nil {
		return
	}
	s.loadTracking.Store(false)
}

func (s *llamaServerRunner) noteLoadActivity(t time.Time) {
	if s == nil || t.IsZero() {
		return
	}
	if !s.loadTracking.Load() {
		return
	}

	ns := t.UnixNano()
	for {
		prev := s.loadActivity.Load()
		if ns <= prev {
			return
		}
		if s.loadActivity.CompareAndSwap(prev, ns) {
			return
		}
	}
}

func (s *llamaServerRunner) lastLoadActivity() time.Time {
	if s == nil {
		return time.Time{}
	}
	if ns := s.loadActivity.Load(); ns > 0 {
		return time.Unix(0, ns)
	}
	return time.Time{}
}

// getServerStatus checks llama-server's /health endpoint.
// llama-server returns {"status":"ok"}, {"status":"loading model"}, or {"status":"error"}.
func (s *llamaServerRunner) getServerStatus(ctx context.Context) (ServerStatus, error) {
	s.processMu.RLock()
	cmd, done, port, closed, child := s.cmd, s.done, s.port, s.closed, s.pending
	s.processMu.RUnlock()
	if closed {
		return ServerStatusError, errRunnerClosed
	}
	if state := exitedProcessState(cmd, done); state != nil {
		msg := s.lastErrMsg()
		if state.ExitCode() == -1 {
			slog.Warn("llama-server process no longer running", "sys", state.Sys(), "string", state)
		}
		return ServerStatusError, fmt.Errorf("llama-server process no longer running: %s %s", ExitStatus(state.ExitCode()), msg)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, fmt.Sprintf("http://127.0.0.1:%d/health", port), nil)
	if err != nil {
		return ServerStatusError, fmt.Errorf("error creating health request: %v", err)
	}

	resp, err := s.doNative(nativeRequest{Request: req, child: child})
	if err != nil {
		if ctx.Err() != nil {
			return ServerStatusNotResponding, ctx.Err()
		}
		if errors.Is(err, context.DeadlineExceeded) {
			return ServerStatusNotResponding, errors.New("server not responding")
		}
		if strings.Contains(err.Error(), "connection refused") {
			return ServerStatusNotResponding, errors.New("connection refused")
		}
		return ServerStatusError, fmt.Errorf("health resp: %w", err)
	}
	// Health replies contain only a state and a short diagnostic. Never
	// buffer an arbitrary stream every time the scheduler polls the child.
	const maxHealthReply = 64 << 10
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxHealthReply+1))
	// Finish transport cleanup before checking the child and publishing
	// readiness. Shutdown or a replacement can race with the last read.
	resp.Body.Close()
	if ctx.Err() != nil {
		return ServerStatusNotResponding, ctx.Err()
	}
	if err != nil {
		return ServerStatusError, fmt.Errorf("read health response: %w", err)
	}
	if len(body) > maxHealthReply {
		return ServerStatusError, fmt.Errorf("llama-server health reply exceeds %d bytes", maxHealthReply)
	}

	// llama-server returns {"status":"ok"}, {"status":"loading model"}, {"status":"error", ...}
	var result struct {
		Status  string           `json:"status"`
		Message string           `json:"message"`
		Error   *json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return ServerStatusError, fmt.Errorf("health unmarshal: %w", err)
	}

	// A loading or busy response also makes Ping succeed. Revalidate every
	// status against the child that answered, including legacy 503 replies.
	current, currentDone, _, closed := s.processSnapshot()
	if closed || current != cmd || currentDone != done || child != nil && child.Err() != nil {
		return ServerStatusError, errRunnerClosed
	}
	if state := exitedProcessState(cmd, done); state != nil {
		return ServerStatusError, fmt.Errorf("llama-server process no longer running: %s %s", ExitStatus(state.ExitCode()), s.lastErrMsg())
	}
	// Loading and busy are legitimate on 200 and on the older 503 envelope.
	// Never turn a conflicting error into a healthy Ping or hide the cause
	// of a failed load from WaitUntilRunning.
	unhealthy := func() (ServerStatus, error) {
		return ServerStatusError, fmt.Errorf("llama-server health returned HTTP %d: %s", resp.StatusCode, body)
	}
	if (resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusServiceUnavailable) || IsOutOfMemoryMessage(result.Message) {
		return unhealthy()
	}
	if result.Error != nil {
		var detail struct {
			Message string `json:"message"`
			Code    int    `json:"code"`
		}
		if err := json.Unmarshal(*result.Error, &detail); err != nil || (detail.Code != 0 && detail.Code != http.StatusServiceUnavailable) {
			return unhealthy()
		}
		transient := strings.ToLower(strings.TrimSpace(detail.Message))
		if (transient != "loading model" && transient != "no slot available") ||
			(result.Status != "" && result.Status != "error" && result.Status != transient) {
			return unhealthy()
		}
		result.Status = transient
	}
	switch result.Status {
	case "ok":
		if resp.StatusCode != http.StatusOK {
			return unhealthy()
		}
		return ServerStatusReady, nil
	case "loading model":
		return ServerStatusLoadingModel, nil
	case "no slot available":
		return ServerStatusNoSlotsAvailable, nil
	default:
		return unhealthy()
	}
}

func (s *llamaServerRunner) getServerStatusRetry(ctx context.Context) (ServerStatus, error) {
	var retries int
	for {
		status, err := s.getServerStatus(ctx)
		if err != nil {
			return status, err
		}
		if status == ServerStatusNoSlotsAvailable {
			if retries >= 10 {
				return status, fmt.Errorf("no slots available after %d retries", retries)
			}
			select {
			case <-ctx.Done():
				return status, ctx.Err()
			case <-time.After(5 * time.Millisecond):
			}
			retries++
			continue
		}
		return status, nil
	}
}

func (s *llamaServerRunner) Ping(ctx context.Context) error {
	_, err := s.getServerStatus(ctx)
	if err != nil {
		slog.Debug("llama-server unhealthy", "error", err)
	}
	return err
}

func (s *llamaServerRunner) WaitUntilRunning(ctx context.Context) error {
	s.processMu.RLock()
	cmd, done, started, closed := s.cmd, s.done, s.loadStart, s.closed
	s.processMu.RUnlock()
	if closed {
		return errRunnerClosed
	}
	s.startLoadTracking(time.Now())
	defer s.stopLoadTracking()

	stallTimeout := envconfig.LoadTimeout()
	lastActivity := s.lastLoadActivity()
	if lastActivity.IsZero() {
		lastActivity = started
	}
	if lastActivity.IsZero() {
		lastActivity = time.Now()
	}
	loadDeadline := lastActivity.Add(stallTimeout)

	slog.Info("waiting for llama-server to start responding")
	var headroom loadHeadroom
	defer headroom.report()
	var lastStatus ServerStatus = -1
	loadingObserved := false

	for {
		select {
		case <-ctx.Done():
			slog.Warn("client connection closed before llama-server finished loading, aborting load")
			return fmt.Errorf("timed out waiting for llama-server to start: %w", ctx.Err())
		case <-done:
			// The completion barrier publishes only this generation's
			// ProcessState and doneErr. Don't read a replacement's fields.
			s.processMu.RLock()
			defer s.processMu.RUnlock()
			if s.closed || s.cmd != cmd || s.done != done {
				return errRunnerClosed
			}
			if msg := s.lastErrMsg(); msg != "" {
				if s.doneErr == nil {
					return fmt.Errorf("llama-server process has terminated: %s", msg)
				}
				if s.cmd != nil && s.cmd.ProcessState != nil && s.cmd.ProcessState.ExitCode() >= 0 {
					return fmt.Errorf("llama-server process has terminated: %s: %s", ExitStatus(s.cmd.ProcessState.ExitCode()), msg)
				}
				if exit := ExitStatusFromError(s.doneErr); exit.Known() {
					return fmt.Errorf("llama-server process has terminated: %s: %s", exit, msg)
				}
				return fmt.Errorf("llama-server process has terminated: %w: %s", s.doneErr, msg)
			}
			if s.doneErr == nil {
				if s.cmd != nil && s.cmd.ProcessState != nil {
					return fmt.Errorf("llama-server process has terminated: %s", ExitStatus(s.cmd.ProcessState.ExitCode()))
				}
				return errors.New("llama-server process has terminated")
			}
			if exit := ExitStatusFromError(s.doneErr); exit.Known() {
				return fmt.Errorf("llama-server process has terminated: %s", exit)
			}
			return fmt.Errorf("llama-server process has terminated: %w", s.doneErr)
		default:
		}

		if runtime.GOOS == "windows" && time.Since(headroom.last) >= 250*time.Millisecond {
			activity := s.RuntimeActivity()
			phase := activity.Stage
			if phase == "" {
				phase = activity.Phase
			}
			headroom.observe(phase)
		}
		if activity := s.lastLoadActivity(); activity.After(lastActivity) {
			lastActivity = activity
			loadDeadline = lastActivity.Add(stallTimeout)
		}

		if time.Now().After(loadDeadline) {
			msg := s.lastErrMsg()
			return fmt.Errorf("timed out waiting for llama-server to start - %s", msg)
		}

		if state := exitedProcessState(cmd, done); state != nil {
			msg := s.lastErrMsg()
			return fmt.Errorf("llama-server process no longer running: %s %s", ExitStatus(state.ExitCode()), msg)
		}

		pollCtx, cancel := context.WithTimeout(ctx, 200*time.Millisecond)
		status, statusErr := s.getServerStatus(pollCtx)
		cancel()
		if err := ctx.Err(); err != nil {
			return fmt.Errorf("llama-server startup cancelled: %w", err)
		}
		if errors.Is(statusErr, errRunnerClosed) {
			current, currentDone, _, closed := s.processSnapshot()
			if closed || done == nil || current != cmd || currentDone != done {
				return statusErr
			}
			// Wait for the reaper to publish this child's exit diagnostic.
			// It cancels pending work before completing CUDA retry details.
			status = ServerStatusNotResponding
		}

		statusChanged := lastStatus != status
		if statusChanged && status != ServerStatusReady {
			slog.Info("waiting for llama-server to become available", "status", status)
		}
		// Only the first loading reply establishes progress. Intermittent
		// failed polls must not keep a silent, stalled child alive forever.
		if !loadingObserved && status == ServerStatusLoadingModel {
			loadingObserved = true
			lastActivity = time.Now()
			loadDeadline = lastActivity.Add(stallTimeout)
		}

		switch status {
		case ServerStatusReady:
			if current, currentDone, _, closed := s.processSnapshot(); closed || current != cmd || currentDone != done {
				return errRunnerClosed
			}
			if s.status != nil {
				s.status.SetLastError("")
				s.status.setActivityPhase("ready")
			}
			slog.Info(fmt.Sprintf("llama-server started in %0.2f seconds", time.Since(started).Seconds()))
			return nil
		case ServerStatusError:
			msg := s.lastErrMsg()
			if !isRecoverableOutOfMemoryMessage(msg) && !isRecoverableOutOfMemory(statusErr) {
				if IsOutOfMemoryMessage(msg) {
					return fmt.Errorf("llama-server reported out-of-memory during startup: %s", msg)
				}
				if IsOutOfMemory(statusErr) {
					return fmt.Errorf("llama-server reported out-of-memory during startup: %w", statusErr)
				}
			}
		}
		lastStatus = status
		select {
		case <-ctx.Done():
		case <-done:
		case <-time.After(250 * time.Millisecond):
		}
	}
}

func (s *llamaServerRunner) lastErrMsg() string {
	if s.status == nil {
		return ""
	}
	return s.status.LastError()
}

// llamaServerCompletionRequest is the request format for llama-server's POST /completion endpoint.
type llamaServerCompletionRequest struct {
	BackendSampling     *bool           `json:"backend_sampling,omitempty"`
	SpeculativeAdaptive *bool           `json:"speculative_adaptive,omitempty"`
	Prompt              any             `json:"prompt,omitempty"`
	Stream              bool            `json:"stream"`
	CachePrompt         bool            `json:"cache_prompt"`
	ReturnProgress      bool            `json:"return_progress,omitempty"`
	ResponseFields      []string        `json:"response_fields,omitempty"`
	NPredict            int             `json:"n_predict"`
	NKeep               int             `json:"n_keep"` // zero resets a resident runner's launch-time --keep
	Temperature         float32         `json:"temperature"`
	TopK                int             `json:"top_k"`
	TopP                float32         `json:"top_p"`
	MinP                float32         `json:"min_p"`
	Stop                []string        `json:"stop,omitempty"`
	RepeatPenalty       float32         `json:"repeat_penalty"`
	RepeatLastN         int             `json:"repeat_last_n"`
	FreqPenalty         float32         `json:"frequency_penalty"`
	PresPenalty         float32         `json:"presence_penalty"`
	TypicalP            float32         `json:"typical_p,omitempty"`
	Seed                int             `json:"seed"`
	Grammar             string          `json:"grammar,omitempty"`
	JsonSchema          json.RawMessage `json:"json_schema,omitempty"`
	NProbs              int             `json:"n_probs,omitempty"`
	PreservedTokens     []string        `json:"preserved_tokens,omitempty"`
	TimingsPerToken     bool            `json:"timings_per_token,omitempty"`
}

// schemaGrammar converts a JSON schema to GBNF with llama-server's own
// converter. An empty completion evaluates and generates nothing, but its
// final response still reports the grammar the schema was converted to.
func (s *llamaServerRunner) schemaGrammar(ctx context.Context, schema json.RawMessage) (string, error) {
	_, child, _, closed := s.processSnapshot()
	if closed {
		return "", errRunnerClosed
	}
	return schemaGrammars.getOrConvert(ctx, schemaGrammarKey{child, string(schema)}, func() (string, error) {
		return s.convertSchemaGrammar(ctx, schema)
	})
}

func (s *llamaServerRunner) convertSchemaGrammar(ctx context.Context, schema json.RawMessage) (string, error) {
	body, err := json.Marshal(struct {
		Prompt         [][]int         `json:"prompt"`
		NPredict       int             `json:"n_predict"`
		JsonSchema     json.RawMessage `json:"json_schema"`
		ResponseFields []string        `json:"response_fields"`
	}{Prompt: [][]int{{}}, JsonSchema: schema, ResponseFields: []string{"generation_settings/grammar"}})
	if err != nil {
		return "", fmt.Errorf("failed to marshal grammar request: %v", err)
	}
	serverReq, err := s.newNativePost(ctx, "/completion", bytes.NewReader(body))
	if err != nil {
		return "", fmt.Errorf("error creating grammar request: %w", err)
	}
	memoryVersion := s.status.memoryFailureVersion()
	res, err := s.doNative(serverReq)
	if err != nil {
		return "", fmt.Errorf("llama-server grammar request failed: %w", err)
	}
	resBody, err := readNativeResponse(ctx, res)
	if err != nil {
		return "", fmt.Errorf("failed reading llama-server grammar response: %w", err)
	}
	if res.StatusCode >= 400 {
		return "", api.StatusError{StatusCode: res.StatusCode, ErrorMessage: s.statusErrorMessage(resBody, memoryVersion)}
	}
	var lsRes struct {
		Error   *nativeReplyError `json:"error"`
		Grammar string            `json:"generation_settings/grammar"`
	}
	if err := json.Unmarshal(resBody, &lsRes); err != nil {
		return "", fmt.Errorf("error unmarshalling llama-server grammar response: %w", err)
	}
	if lsRes.Grammar == "" {
		return "", errors.New("llama-server returned no grammar for the schema")
	}

	return lsRes.Grammar, nil
}

func llamaServerPreservedTokens(parserTokens []string, toolCallTag string) []string {
	tokens := append([]string{}, parserTokens...)
	tokens = append(tokens, llamaServerPreservedTokensForToolTag(toolCallTag)...)
	return tokens
}

// llama-server only preserves strings that tokenize to one special token. Some
// Go templates use a parser tag like "[TOOL_CALLS][", where the first segment
// is the special token and the trailing "[" is regular JSON punctuation.
func llamaServerPreservedTokensForToolTag(tag string) []string {
	if tag == "" || tag == "{" || tag == "[" {
		return nil
	}

	if token := leadingSpecialTokenCandidate(tag); token != "" {
		return []string{token}
	}

	return []string{tag}
}

func leadingSpecialTokenCandidate(tag string) string {
	if len(tag) == 0 {
		return ""
	}

	var close byte
	switch tag[0] {
	case '[':
		close = ']'
	case '<':
		close = '>'
	default:
		return ""
	}

	end := strings.IndexByte(tag, close)
	if end <= 0 {
		return ""
	}

	return tag[:end+1]
}

// llamaServerMultimodalPrompt is used when images are present.
// llama-server's /completion endpoint accepts this as the "prompt" field.
type llamaServerMultimodalPrompt struct {
	PromptString   string   `json:"prompt_string"`
	MultimodalData [][]byte `json:"multimodal_data"`
}

// llamaServerCompletionResponse is the response format from llama-server's /completion endpoint.
type llamaServerCompletionResponse struct {
	Error                   any                        `json:"error"`
	PromptProgress          *llamaServerPromptProgress `json:"prompt_progress"`
	Content                 string                     `json:"content"`
	Stop                    bool                       `json:"stop"`
	StopType                string                     `json:"stop_type"`
	Timings                 llamaServerTimings         `json:"timings"`
	CompletionProbabilities []llamaServerTokenProb     `json:"completion_probabilities"`
}

type nativeToolCallDelta struct {
	Error    *nativeReplyError `json:"error"`
	Index    *int              `json:"index"`
	ID       string            `json:"id"`
	Type     string            `json:"type"`
	Function struct {
		Error     *nativeReplyError       `json:"error"`
		Name      string                  `json:"name"`
		Arguments nativeToolArgumentDelta `json:"arguments"`
	} `json:"function"`
}

type llamaServerChatChoice struct {
	Index   int               `json:"index"`
	Error   *nativeReplyError `json:"error"`
	Message *struct{}         `json:"message"` // non-streaming response
	Delta   struct {
		Error            *nativeReplyError     `json:"error"`
		Content          string                `json:"content"`
		ReasoningContent string                `json:"reasoning_content"`
		ToolCalls        []nativeToolCallDelta `json:"tool_calls"`
	} `json:"delta"`
	FinishReason *string `json:"finish_reason"`
	Logprobs     struct {
		Content []llamaServerTokenProb `json:"content"`
	} `json:"logprobs"`
}

type llamaServerChatResponse struct {
	PromptProgress *llamaServerPromptProgress `json:"prompt_progress"`
	Choices        []llamaServerChatChoice    `json:"choices"`
	Timings        llamaServerTimings         `json:"timings"`
	Error          any                        `json:"error"`
}

type llamaServerPromptProgress struct {
	Total     int     `json:"total"`
	Cache     int     `json:"cache"`
	Processed int     `json:"processed"`
	TimeMS    float64 `json:"time_ms"`
}

// Native progress can arrive once per microbatch. Keep public updates bounded,
// while always publishing the first measurement and completed prefill.
type llamaServerProgressEmitter struct {
	last          time.Time
	lastProcessed int
}

func (e *llamaServerProgressEmitter) next(p *llamaServerPromptProgress) *api.PromptProgress {
	if p == nil || p.Total <= 0 || p.Cache < 0 || p.Processed < p.Cache ||
		p.Cache > p.Total || p.Processed > p.Total ||
		p.TimeMS < 0 || math.IsNaN(p.TimeMS) || math.IsInf(p.TimeMS, 0) {
		return nil
	}
	complete := p.Processed == p.Total
	now := time.Now()
	// Repeated or stale measurements must not keep a stalled prefill alive.
	if !e.last.IsZero() && (p.Processed <= e.lastProcessed || !complete && now.Sub(e.last) < 250*time.Millisecond) {
		return nil
	}
	e.last, e.lastProcessed = now, p.Processed
	// Native processed includes the reused prefix (slot.prompt.tokens.size).
	// Expose newly evaluated tokens separately from cached tokens.
	return &api.PromptProgress{Total: p.Total, Cached: p.Cache, Processed: p.Processed - p.Cache, ElapsedMS: p.TimeMS}
}

type llamaServerTimings struct {
	DraftN         *int                  `json:"draft_n"`
	DraftNAccepted *int                  `json:"draft_n_accepted"`
	GPUFirst       json.RawMessage       `json:"gpu_first,omitempty"`
	CacheN         *int                  `json:"cache_n"`
	CacheReuse     *api.PromptCacheReuse `json:"cache_reuse,omitempty"`
	PromptN        int                   `json:"prompt_n"`
	PromptMS       float64               `json:"prompt_ms"`
	PredictN       int                   `json:"predicted_n"`
	PredictMS      float64               `json:"predicted_ms"`
}

func (t llamaServerTimings) speculativeCounts() (*int, *int) {
	if t.DraftN == nil || t.DraftNAccepted == nil || *t.DraftN < 0 || *t.DraftNAccepted < 0 || *t.DraftNAccepted > *t.DraftN {
		return nil, nil
	}
	return activityValueCopy(t.DraftN), activityValueCopy(t.DraftNAccepted)
}

func (t llamaServerTimings) promptEvalCount() int {
	if t.CacheN == nil {
		return t.PromptN
	}
	return *t.CacheN + t.PromptN
}

type llamaServerApplyTemplateResponse struct {
	requestBody      []byte            // immutable streaming body used for sizing
	rejectedBody     []byte            // bounded text history for further sizing, never submit this
	Prompt           *string           `json:"prompt"`
	TokenCount       *int              `json:"token_count"`
	Prepared         bool              `json:"prepared"`
	PreparedNPredict int               `json:"prepared_n_predict"`
	Error            *nativeReplyError `json:"error"`
}

type llamaServerTokenProb struct {
	Token       string                 `json:"token"`
	Bytes       []int                  `json:"bytes"`
	Logprob     *float64               `json:"logprob"`
	Prob        *float64               `json:"prob"`
	TopLogprobs []llamaServerTokenProb `json:"top_logprobs"`
	TopProbs    []llamaServerTokenProb `json:"top_probs"`
}

func (s *llamaServerRunner) Completion(ctx context.Context, req CompletionRequest, fn func(CompletionResponse)) error {
	slog.Debug("llama-server completion request", "media", len(req.Media), "prompt_len", len(req.Prompt))

	if req.Options == nil {
		opts := api.DefaultOptions()
		req.Options = &opts
	} else if s.requestDisablesShift(req.Shift) {
		// The request-local cap must not mutate the caller's shared options.
		opts := *req.Options
		req.Options = &opts
	}

	if err := s.acquireSlots(ctx, 1); err != nil {
		if errors.Is(err, context.Canceled) {
			slog.Info("aborting completion request due to client closing the connection")
		}
		return err
	}
	defer s.sem.Release(1)
	defer s.status.beginRuntimeRequest(api.RequestID(ctx))()
	speculativeGeneration := s.status.beginSpeculativeGeneration()
	memoryVersion := s.status.memoryFailureVersion()

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return err
	} else if status != ServerStatusReady {
		return fmt.Errorf("unexpected server status: %s", status)
	}

	prompt, err := s.completionPromptForRequest(ctx, req)
	if err != nil {
		return err
	}

	// Build the llama-server request
	lsReq := llamaServerCompletionRequest{
		BackendSampling:     req.Options.BackendSampling,
		SpeculativeAdaptive: req.Options.SpeculativeAdaptive,
		Prompt:              prompt,
		Stream:              true,
		CachePrompt:         true,
		ReturnProgress:      true,
		ResponseFields:      []string{"content", "stop", "stop_type", "timings", "completion_probabilities", "prompt_progress", "error"},
		NPredict:            boundedNumPredict(req.Options.NumPredict, s.options.NumCtx),
		NKeep:               req.Options.NumKeep,
		Temperature:         req.Options.Temperature,
		TopK:                req.Options.TopK,
		TopP:                req.Options.TopP,
		MinP:                req.Options.MinP,
		Stop:                req.Options.Stop,
		RepeatPenalty:       req.Options.RepeatPenalty,
		RepeatLastN:         req.Options.RepeatLastN,
		FreqPenalty:         req.Options.FrequencyPenalty,
		PresPenalty:         req.Options.PresencePenalty,
		TypicalP:            req.Options.TypicalP,
		Seed:                req.Options.Seed,
		PreservedTokens:     llamaServerPreservedTokens(req.PreservedTokens, req.ToolCallTag),
	}

	if req.Logprobs {
		lsReq.NProbs = max(req.TopLogprobs, 1)
	}

	// Handle format: pass JSON schema directly to llama-server, or use grammar
	if len(req.Format) > 0 {
		switch string(req.Format) {
		case `null`, `""`:
			// not set
		case `"json"`:
			lsReq.Grammar = grammarJSON
		default:
			if req.Format[0] == '{' {
				lsReq.JsonSchema = req.Format
			} else {
				return fmt.Errorf("invalid format: %q; expected \"json\" or a valid JSON Schema object", req.Format)
			}
		}
	}

	// A format on a thinking response applies after the closing string, which
	// only a grammar of our own can express, so a schema is converted first.
	if len(req.ThinkingClose) > 0 && (lsReq.Grammar != "" || lsReq.JsonSchema != nil) {
		if lsReq.Grammar == "" {
			grammar, err := s.schemaGrammar(ctx, lsReq.JsonSchema)
			if err != nil {
				return err
			}
			lsReq.Grammar, lsReq.JsonSchema = grammar, nil
		}
		lsReq.Grammar = thinkingGrammar(req.ThinkingClose, lsReq.Grammar)
	}

	// Convert media: replace Ollama's stable [img-N] markers with the per-process
	// llama-server media marker and package the matching payloads as base64.
	if len(req.Media) > 0 {
		multimodal, err := completionMediaPrompt(lsReq.Prompt.(string), s.llamaServerMediaMarker(), req.Media)
		if err != nil {
			return err
		}
		lsReq.Prompt = multimodal
	}

	buffer, err := encodeNativeCompletion(lsReq)
	if err != nil {
		return fmt.Errorf("failed to marshal completion request: %v", err)
	}

	serverReq, err := s.newPromptPost(ctx, "/completion", buffer)
	if err != nil {
		return fmt.Errorf("error creating completion request: %w", err)
	}

	if s.launch.handoff != nil {
		s.checkpointResident = ""
		s.handoffBlocked = true
	}
	serverReq.drain = true
	res, err := s.doNative(serverReq)
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		slog.Error("llama-server completion error", "error", err)
		return s.incompleteStreamError(ctx, "completion", err, memoryVersion)
	}
	if res.StatusCode >= 400 {
		return s.streamHTTPError(ctx, res, memoryVersion)
	}
	defer res.Body.Close()

	// Release the response body before publishing a terminal callback.
	// Follow-up requests may need the same native connection.
	scanner := streamio.NewLineScanner(res.Body, llamaServerStreamInitialBufferSize, llamaServerStreamMaxBufferSize)

	var lastToken string
	var tokenRepeat int
	var finalResp CompletionResponse
	var hasFinalResp bool
	var progress llamaServerProgressEmitter
	var lsResp nativeCompletionEvent
	var events streamio.EventDecoder

	for ctx.Err() == nil && scanner.Scan() {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
			// A blank SSE line resets the decoder's event type, but cannot
			// populate a response. Clear the destination only for actual lines.
			if len(scanner.Bytes()) != 0 {
				lsResp.llamaServerCompletionResponse = llamaServerCompletionResponse{}
			}
			evt, failed, err := events.Read(ctx, scanner, &lsResp, llamaServerStreamMaxBufferSize)
			if failed {
				return s.runtimeStreamEventError(evt, memoryVersion)
			}
			if err != nil {
				return fmt.Errorf("error unmarshalling llama-server response: %w", err)
			}
			if len(evt) == 0 {
				continue
			}
			if bytes.Equal(evt, []byte("[DONE]")) {
				return s.incompleteStreamError(ctx, "completion", nil, memoryVersion)
			}

			if lsResp.Error != nil {
				return s.runtimeStreamEventError(evt, memoryVersion)
			}
			if !lsResp.Stop {
				if p := progress.next(lsResp.PromptProgress); p != nil {
					fn(CompletionResponse{PromptProgress: p})
					if err := ctx.Err(); err != nil {
						return err
					}
				}
			}

			// Only generated content participates in loop detection. Protocol-only
			// events and the terminal marker must not invalidate a valid completion;
			// distinct whitespace is meaningful in code and document layout.
			if !lsResp.Stop && lsResp.Content != "" {
				switch {
				case lsResp.Content == lastToken:
					tokenRepeat++
				default:
					lastToken = lsResp.Content
					tokenRepeat = 0
				}
				if tokenRepeat > 100 {
					slog.Debug("prediction aborted, token repeat limit reached")
					return fmt.Errorf("prediction aborted, token repeat limit reached")
				}
			}

			if !lsResp.Stop && (lsResp.Content != "" || len(lsResp.CompletionProbabilities) > 0) {
				fn(CompletionResponse{
					Content:  lsResp.Content,
					Logprobs: convertLogprobs(lsResp.CompletionProbabilities, req.TopLogprobs > 0),
				})
			}

			if lsResp.Stop {
				doneReason, err := s.terminalReason(lsResp.StopType, memoryVersion, false)
				if err != nil {
					return err
				}

				finalResp = CompletionResponse{
					Content:               lsResp.Content,
					Logprobs:              convertLogprobs(lsResp.CompletionProbabilities, req.TopLogprobs > 0),
					Done:                  true,
					DoneReason:            doneReason,
					PromptEvalCount:       lsResp.Timings.promptEvalCount(),
					PromptEvalCachedCount: lsResp.Timings.CacheN,
					PromptCacheReuse:      lsResp.Timings.CacheReuse,
					PromptEvalDuration:    time.Duration(lsResp.Timings.PromptMS * float64(time.Millisecond)),
					EvalCount:             lsResp.Timings.PredictN,
					EvalDuration:          time.Duration(lsResp.Timings.PredictMS * float64(time.Millisecond)),
					GPUFirst:              lsResp.Timings.GPUFirst,
				}
				finalResp.SpeculativeDraftTokens, finalResp.SpeculativeAcceptedTokens = lsResp.Timings.speculativeCounts()
				hasFinalResp = true
			}
		}

		if hasFinalResp {
			break
		}
	}

	if hasFinalResp {
		// A terminal frame is authoritative. Waiting for EOF here can hold the
		// runner slot forever when a backend keeps the SSE connection alive.
		// Close before callbacks, which may make a tokenization request.
		if err := closeTerminalStream(ctx, res.Body); err != nil {
			return fmt.Errorf("error closing llama-server response: %w", err)
		}

		s.status.observeSpeculativeGeneration(speculativeGeneration, finalResp.SpeculativeDraftTokens, finalResp.SpeculativeAcceptedTokens)
		fn(finalResp)
		if s.launch.handoff != nil {
			s.handoffBlocked = false
		}
		return nil
	}

	return s.incompleteStreamError(ctx, "completion", scanner.Err(), memoryVersion)
}

// One interrupted HTTP response does not establish that the shared process
// exited. Leave its other slots and model files for the scheduler to manage.
func (s *llamaServerRunner) incompleteStreamError(ctx context.Context, kind string, readErr error, memoryVersion uint64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	message := "llama-server " + kind + " stream ended without a completion marker"
	if readErr != nil {
		if strings.Contains(readErr.Error(), "token too long") {
			return fmt.Errorf("llama-server %s stream event exceeded %d MB limit", kind, llamaServerStreamMaxBufferSize/(1000*1000))
		}
		message += ": " + readErr.Error()
	}
	if s.HasExited() {
		// LastError spans the lifetime of the runner. Only attach memory
		// errors observed on this request, via runtimeStreamError below.
		if detail := s.lastErrMsg(); detail != "" && !IsOutOfMemoryMessage(detail) {
			message += ": " + detail
		}
	}
	return s.runtimeStreamError(message, memoryVersion, http.StatusInternalServerError)
}

func (s *llamaServerRunner) statusErrorMessage(body []byte, memoryVersion uint64) string {
	errMsg := extractLlamaServerErrorMessage(body)
	if errMsg == "" {
		errMsg = strings.TrimSpace(string(body))
	}
	statusMsg := s.status.memoryFailureSince(memoryVersion)
	if statusMsg != "" && !strings.Contains(strings.ToLower(errMsg), strings.ToLower(statusMsg)) {
		return strings.TrimSpace(errMsg + "\n" + statusMsg)
	}

	return errMsg
}

func (p *llamaServerTokenProb) tokenLogprob() TokenLogprob {
	token := TokenLogprob{Token: p.Token, Bytes: p.Bytes}
	switch {
	case p.Logprob != nil:
		token.Logprob = *p.Logprob
	case p.Prob != nil && *p.Prob > 0:
		token.Logprob = math.Log(*p.Prob)
	case p.Prob != nil:
		// Match llama-server's finite JSON representation for log(0).
		token.Logprob = -math.MaxFloat32
	}
	return token
}

func (p *llamaServerTokenProb) topAlternatives() []llamaServerTokenProb {
	if len(p.TopLogprobs) != 0 {
		return p.TopLogprobs
	}
	return p.TopProbs
}

// convertLogprobs converts llama-server's completion_probabilities to Ollama's Logprob format.
// includeTop controls whether top alternatives are included in the output.
func convertLogprobs(probs []llamaServerTokenProb, includeTop bool) []Logprob {
	if len(probs) == 0 {
		return nil
	}
	result := make([]Logprob, len(probs))
	// Pack the alternatives for the whole event, including ragged rows.
	var alternatives []TokenLogprob
	if includeTop {
		total := 0
		for i := range probs {
			total += len(probs[i].topAlternatives())
		}
		alternatives = make([]TokenLogprob, total)
	}
	for i := range probs {
		result[i].TokenLogprob = probs[i].tokenLogprob()

		if !includeTop {
			continue
		}

		top := probs[i].topAlternatives()
		if n := len(top); n != 0 {
			// Appending to one row must not overwrite the next.
			result[i].TopLogprobs = alternatives[:n:n]
			for j := range top {
				alternatives[j] = top[j].tokenLogprob()
			}
			alternatives = alternatives[n:]
		}
	}
	return result
}

type nativeTemplateMode uint8

const (
	renderTemplate nativeTemplateMode = iota
	renderAndCountTemplate
	countTemplateOnly
)

func (s *llamaServerRunner) ApplyChatTemplate(ctx context.Context, req ChatRequest) (string, error) {
	response, err := s.applyChatTemplate(ctx, req, renderTemplate, "", 0)
	if err != nil {
		return "", err
	}
	return *response.Prompt, nil
}

// CountChatInput uses the same multimodal parser as generation. Its result
// already includes template, media and markers. An older backend can decline.
func (s *llamaServerRunner) CountChatInput(ctx context.Context, req ChatRequest) (int, bool, error) {
	if err := ctx.Err(); err != nil {
		return 0, false, err
	}
	data, err := s.llamaServerChatRequest(req, false)
	if err != nil {
		return 0, false, err
	}
	wire, err := encodeLlamaServerChatRequest(data)
	if err != nil {
		return 0, false, err
	}
	httpReq, err := s.newNativePost(ctx, "/v1/chat/completions/input_tokens", wire)
	if err != nil {
		return 0, false, err
	}
	res, err := s.doNative(httpReq)
	if err != nil {
		return 0, false, err
	}
	defer res.Body.Close()
	if res.StatusCode == http.StatusNotFound || res.StatusCode == http.StatusMethodNotAllowed || res.StatusCode == http.StatusNotImplemented {
		return 0, false, nil
	}
	if res.StatusCode != http.StatusOK {
		return 0, false, fmt.Errorf("native input token count returned HTTP %d", res.StatusCode)
	}
	var reply struct {
		Error  *nativeReplyError `json:"error"`
		Tokens *int              `json:"input_tokens"`
	}
	if err := decodeNativeAcknowledgement(res.Body, &reply, "native input token count"); err != nil {
		return 0, false, err
	}
	if reply.Tokens == nil || *reply.Tokens <= 0 {
		return 0, false, errors.New("missing or invalid native input token count")
	}
	return *reply.Tokens, true, nil
}

// ApplyChatTemplateWithTokenCount sizes the entire rendered text with generation's
// BOS/special-token policy. Older payloads omit token_count and use /tokenize.
// Media token accounting remains the caller's separate, model-aware concern.
func (s *llamaServerRunner) ApplyChatTemplateWithTokenCount(ctx context.Context, req ChatRequest) (string, int, error) {
	return s.RenderFittingChatTemplate(ctx, req, 0)
}

// RenderFittingChatTemplate returns an exact count but omits the prompt for a
// rejected probe. A positive budget without a key is local to the decoder.
func (s *llamaServerRunner) RenderFittingChatTemplate(ctx context.Context, req ChatRequest, budget int) (string, int, error) {
	response, err := s.applyChatTemplate(ctx, req, renderAndCountTemplate, "", budget)
	if err != nil {
		return "", 0, err
	}
	count, err := s.chatTemplateTokenCount(ctx, response)
	if budget > 0 && count > budget {
		return "", count, err
	}
	return *response.Prompt, count, err
}

// ChatTemplateTokenCount needs no copy of a counted reply's rendered text.
// Older runners still supply the prompt for the separate tokenizer call.
func (s *llamaServerRunner) ChatTemplateTokenCount(ctx context.Context, req ChatRequest) (int, error) {
	response, err := s.applyChatTemplate(ctx, req, countTemplateOnly, "", 0)
	if err != nil {
		return 0, err
	}
	return s.chatTemplateTokenCount(ctx, response)
}

// PrepareChatTemplateWithTokenCount supports existing callers that submit the
// ChatRequest separately with the same preparation key.
func (s *llamaServerRunner) PrepareChatTemplateWithTokenCount(ctx context.Context, req ChatRequest, budget int) (int, bool, error) {
	count, submit, err := s.PrepareChatSnapshot(ctx, req, req.PreparedChat, budget)
	return count, submit != nil, err
}

// PrepareChatSnapshot returns a submit function only for the exact
// candidate the native runner accepted. The snapshot also works after native
// cache eviction because it retains the complete original request body.
func (s *llamaServerRunner) PrepareChatSnapshot(ctx context.Context, req ChatRequest, key string, budget int) (int, PreparedChat, error) {
	if req.Logprobs && len(req.Tools) > 0 {
		count, err := s.ChatTemplateTokenCount(ctx, req)
		return count, nil, err
	}
	response, err := s.applyChatTemplate(ctx, req, countTemplateOnly, key, budget)
	if err != nil {
		return 0, nil, err
	}
	return s.finishChatSnapshot(ctx, req, key, response)
}

func (s *llamaServerRunner) finishChatSnapshot(ctx context.Context, req ChatRequest, key string, response llamaServerApplyTemplateResponse) (int, PreparedChat, error) {
	count, err := s.chatTemplateTokenCount(ctx, response)
	if err != nil || response.requestBody == nil {
		return count, nil, err
	}
	body := nativeChatWire{response.requestBody}
	if s.requestDisablesShift(req.Shift) {
		opts := s.boundedChatOptions(req.Options)
		capped, err := noShiftNumPredict(opts.NumPredict, s.options.NumCtx, count)
		if err != nil {
			// The caller may still fit a shorter candidate during history truncation.
			return count, nil, nil
		}
		if capped != opts.NumPredict {
			body = cappedPreparedBody(response.requestBody, opts.NumPredict, capped)
			// Older runners prepare the original budget only. A new runner
			// must acknowledge the exact independently computed cap. Always
			// send the capped body itself, including on eviction or restart.
			if body.empty() || response.PreparedNPredict != capped {
				key = ""
			}
			if body.empty() {
				opts.NumPredict = capped
				req.Options = opts
				data, err := s.llamaServerChatRequest(req, true)
				if err != nil {
					return 0, nil, err
				}
				buffer, err := encodeLlamaServerChatRequest(data)
				if err != nil {
					return 0, nil, err
				}
				body = nativeChatWire{buffer.Bytes()}
			}
		}
	}
	// Capture the wire bytes and the decoding option, never the original history.
	decode := ChatRequest{TopLogprobs: req.TopLogprobs, CheckpointSession: req.CheckpointSession}
	submit := func(ctx context.Context, fn func(ChatResponse)) error {
		slog.Debug("submitting prepared llama-server chat", "bytes", body.size())
		return s.chat(ctx, decode, fn, key, body)
	}
	return count, submit, nil
}

func (s *llamaServerRunner) chatTemplateTokenCount(ctx context.Context, response llamaServerApplyTemplateResponse) (int, error) {
	if response.TokenCount != nil {
		if *response.TokenCount < 0 {
			return 0, errors.New("llama-server returned a negative template token count")
		}
		return *response.TokenCount, nil
	}
	return s.tokenCount(ctx, *response.Prompt, true)
}

const preparedChatHeader = "X-Wildllama-Chat-Preparation"

// A submission can also be read by checkpoint restoration or replayed by
// HTTP. Keep the encoded bytes immutable and give each reader its own cursor.
// A normal request uses only the first span. Budget edits can use four.
type nativeChatWire [4][]byte

func (w *nativeChatWire) empty() bool { return w[0] == nil }

func (w *nativeChatWire) size() int {
	n := 0
	for _, part := range w {
		n += len(part)
	}
	return n
}

func (s *llamaServerRunner) newChatPost(ctx context.Context, route string, wire nativeChatWire) (nativeRequest, error) {
	if wire[1] == nil {
		return s.newNativePost(ctx, route, bytes.NewReader(wire[0]))
	}
	// net.Buffers consumes slice headers, never the shared history itself.
	reader := func() *net.Buffers {
		spans := wire
		parts := net.Buffers(spans[:])
		return &parts
	}
	req, err := s.newNativePost(ctx, route, reader())
	if err != nil {
		return nativeRequest{}, err
	}
	req.ContentLength = int64(wire.size())
	req.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(reader()), nil }
	return req, nil
}

// Only for the compact, typed nativeChatRequest emitted by this runner.
// The first n_predict follows messages (tool arguments are escaped strings)
// and precedes all user-supplied raw JSON schemas. Avoid re-rendering a long
// history just to remove count_tokens and reduce the output budget. Keep
// the original HTTP body immutable and fall back if the wire layout changes.
func cappedPreparedBody(body []byte, requested, capped int) nativeChatWire {
	const count = `,"count_tokens":true`
	const predict = `,"n_predict":`
	before, after, ok := bytes.Cut(body, []byte(count))
	if !ok || !bytes.HasPrefix(after, []byte(`,"frequency_penalty":`)) {
		return nativeChatWire{}
	}
	middle, tail, ok := bytes.Cut(after, []byte(predict))
	if !ok {
		return nativeChatWire{}
	}
	var digits [24]byte
	tail, ok = bytes.CutPrefix(tail, strconv.AppendInt(digits[:0], int64(requested), 10))
	if !ok || !bytes.HasPrefix(tail, []byte(`,"presence_penalty":`)) {
		return nativeChatWire{}
	}
	// Expanding -1 can add digits. Splice around the original number without
	// copying messages, attachments or schemas into a second large buffer.
	middle = after[:len(middle)+len(predict)]
	// For bodies within the HTTP writer's normal buffer, one small copy
	// is cheaper than setting up multiple readers and replay state.
	if len(body) <= 4096 {
		replacement := strconv.AppendInt(digits[:0], int64(capped), 10)
		return nativeChatWire{bytes.Join([][]byte{before, middle, replacement, tail}, nil)}
	}
	return nativeChatWire{before, middle, strconv.AppendInt(nil, int64(capped), 10), tail}
}

func (s *llamaServerRunner) applyChatTemplate(ctx context.Context, req ChatRequest, mode nativeTemplateMode, key string, prepareBudget int) (llamaServerApplyTemplateResponse, error) {
	if err := ctx.Err(); err != nil {
		return llamaServerApplyTemplateResponse{}, err
	}
	prepare := prepareBudget > 0 && key != ""
	if prepare {
		req.Options = s.boundedChatOptions(req.Options)
	}
	data, err := s.llamaServerChatRequest(req, prepare)
	if err != nil {
		return llamaServerApplyTemplateResponse{}, err
	}
	data.CountTokens = mode != renderTemplate
	window := 0
	if prepare && s.requestDisablesShift(req.Shift) {
		window = s.options.NumCtx
	}
	return s.applyNativeChatTemplate(ctx, data, key, prepareBudget, mode == countTemplateOnly, window)
}

func (s *llamaServerRunner) applyNativeChatTemplate(ctx context.Context, data *nativeChatRequest, key string, prepareBudget int, countOnly bool, window int) (llamaServerApplyTemplateResponse, error) {
	body, err := encodeLlamaServerChatRequest(data)
	if err != nil {
		return llamaServerApplyTemplateResponse{}, fmt.Errorf("failed to marshal chat template request: %v", err)
	}
	return s.postNativeTemplate(ctx, data, nativeChatWire{body.Bytes()}, key, prepareBudget, countOnly, window)
}

func (s *llamaServerRunner) postNativeTemplate(ctx context.Context, data *nativeChatRequest, wire nativeChatWire, key string, prepareBudget int, countOnly bool, window int) (llamaServerApplyTemplateResponse, error) {
	prepare := prepareBudget > 0 && key != ""
	serverReq, err := s.newChatPost(ctx, "/apply-template", wire)
	if err != nil {
		return llamaServerApplyTemplateResponse{}, fmt.Errorf("error creating chat template request: %w", err)
	}
	if prepare {
		serverReq.Header.Set(preparedChatHeader, key)
		serverReq.Header.Set("X-Wildllama-Chat-Token-Limit", strconv.Itoa(prepareBudget))
		if window > 0 {
			serverReq.Header.Set("X-Wildllama-Chat-No-Shift", strconv.Itoa(window))
		}
	}

	memoryVersion := s.status.memoryFailureVersion()
	res, err := s.doNative(serverReq)
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return llamaServerApplyTemplateResponse{}, err
		}
		return llamaServerApplyTemplateResponse{}, fmt.Errorf("llama-server apply-template error: %w", err)
	}
	reply, err := readTransientResponse(ctx, res)
	if err != nil {
		return llamaServerApplyTemplateResponse{}, fmt.Errorf("failed reading llama-server template response: %w", err)
	}
	defer reply.release()
	bodyBytes := reply.body
	if res.StatusCode >= 400 {
		return llamaServerApplyTemplateResponse{}, api.StatusError{StatusCode: res.StatusCode, ErrorMessage: s.statusErrorMessage(bodyBytes, memoryVersion)}
	}

	if data.CountTokens {
		if prompt, count, ok := countedChatPrompt(bodyBytes, countOnly, prepareBudget); ok {
			if countOnly {
				lsResp := llamaServerApplyTemplateResponse{TokenCount: &count}
				lsResp.keepNativeBody(wire, prepare, prepareBudget, data.Stream)
				return lsResp, nil
			}
			return llamaServerApplyTemplateResponse{Prompt: new(prompt), TokenCount: &count}, nil
		}
	}
	var lsResp llamaServerApplyTemplateResponse
	if prompt, ok := nativeReplyString(bodyBytes, `{"prompt":"`); ok {
		lsResp.Prompt = &prompt
	} else if err := json.Unmarshal(bodyBytes, &lsResp); err != nil {
		return llamaServerApplyTemplateResponse{}, fmt.Errorf("error unmarshalling llama-server template response: %w", err)
	}
	// Preparations can return only a count, including when the candidate
	// exceeded the budget. All other responses need a real rendered prompt.
	if lsResp.Prompt == nil && (!prepare || lsResp.TokenCount == nil) {
		return llamaServerApplyTemplateResponse{}, errors.New("llama-server template response missing prompt")
	}

	lsResp.keepNativeBody(wire, prepare, prepareBudget, data.Stream)
	return lsResp, nil
}

func (lsResp *llamaServerApplyTemplateResponse) keepNativeBody(wire nativeChatWire, prepare bool, budget int, stream bool) {
	// Direct no-shift chat reuses the body immediately. Cached submissions
	// share the native store's size limit. Join a split wire only on acceptance.
	if (!prepare && stream) || (prepare && lsResp.Prepared && lsResp.TokenCount != nil && wire.size() <= 1<<20) {
		lsResp.requestBody = wire[0]
		if wire[1] != nil {
			lsResp.requestBody = bytes.Join(wire[:], nil)
		}
	} else if prepare && lsResp.TokenCount != nil && *lsResp.TokenCount > budget && wire[1] == nil && cap(wire[0]) <= 1<<20 {
		lsResp.rejectedBody = wire[0]
	}
}

func (f *nativeTokenFrame) readCount(dst *int) bool {
	start := *f
	if !f.number() {
		return false
	}
	n, err := strconv.Atoi(string(start[:len(start)-len(*f)]))
	*dst = n
	return err == nil
}

// A counted /apply-template reply can contain an entire rendered history.
// Decode it once, or only check its syntax for sizing. Leave
// any additional fields (especially errors) to the regular JSON decoder.
func countedChatPrompt(body []byte, countOnly bool, budget int) (string, int, bool) {
	const prefix, marker = `{"prompt":`, `,"token_count":`
	rest, ok := bytes.CutPrefix(body, []byte(prefix))
	if !ok || len(rest) == 0 || rest[0] != '"' || bytes.HasSuffix(rest, []byte(`"}`)) {
		return "", 0, false
	}
	i := bytes.LastIndex(rest, []byte(marker))
	if i < 2 || rest[i-1] != '"' {
		return "", 0, false
	}
	frame := nativeTokenFrame(rest[i+len(marker):])
	var count int
	if !frame.readCount(&count) || !frame.take("}") || len(frame) != 0 {
		return "", 0, false
	}
	if countOnly || (budget > 0 && count > budget) {
		return "", count, validCountedString(rest[:i])
	}
	prompt, ok := nativeReplyText(rest[1 : i-1])
	return prompt, count, ok
}

// Both quotes were checked by countedChatPrompt. Skip the usual escaped
// quotes and newlines without unescaping a whole history. Defer Unicode
// escapes to encoding/json, including surrogate pairs.
func validCountedString(quoted []byte) bool {
	if bytes.IndexByte(quoted, '\\') < 0 {
		return json.Valid(quoted)
	}
	for i := 1; i < len(quoted)-1; i++ {
		switch c := quoted[i]; {
		case c < ' ' || c == '"':
			return false
		case c == '\\':
			i++
			if i == len(quoted)-1 {
				return false
			}
			if nativeSimpleEscapes[quoted[i]] == 0 {
				return quoted[i] == 'u' && json.Valid(quoted)
			}
		}
	}
	return true
}

func (s *llamaServerRunner) Chat(ctx context.Context, req ChatRequest, fn func(ChatResponse)) error {
	slog.Debug("llama-server chat request", "messages", len(req.Messages), "tools", len(req.Tools))
	return s.chat(ctx, req, fn, req.PreparedChat, nativeChatWire{})
}

func (s *llamaServerRunner) chat(ctx context.Context, req ChatRequest, fn func(ChatResponse), key string, wire nativeChatWire) error {

	if err := s.acquireSlots(ctx, 1); err != nil {
		if errors.Is(err, context.Canceled) {
			slog.Info("aborting chat request due to client closing the connection")
		}
		return err
	}
	defer s.sem.Release(1)
	defer s.status.beginRuntimeRequest(api.RequestID(ctx))()
	speculativeGeneration := s.status.beginSpeculativeGeneration()
	memoryVersion := s.status.memoryFailureVersion()

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return err
	} else if status != ServerStatusReady {
		return fmt.Errorf("unexpected server status: %s", status)
	}

	if wire.empty() {
		req.Options = s.boundedChatOptions(req.Options)
		noShift := s.requestDisablesShift(req.Shift)
		// As with PrepareChatSnapshot, count the streaming request whenever
		// the native template endpoint supports this combination of options.
		stream := !noShift || !req.Logprobs || len(req.Tools) == 0
		data, err := s.llamaServerChatRequest(req, stream)
		if err != nil {
			return err
		}
		if noShift {
			data.CountTokens = true
			response, err := s.applyNativeChatTemplate(ctx, data, "", 0, true, 0)
			if err != nil {
				return err
			}
			count, err := s.chatTemplateTokenCount(ctx, response)
			if err != nil {
				return err
			}
			capped, err := noShiftNumPredict(data.NPredict, s.options.NumCtx, count)
			if err != nil {
				return err
			}
			key = "" // a previously prepared request could have a different budget
			wire = cappedPreparedBody(response.requestBody, data.NPredict, capped)
			data.NPredict, data.Stream, data.ReturnProgress = capped, true, true
		}
		if wire.empty() {
			data.CountTokens = key != ""
			buffer, err := encodeLlamaServerChatRequest(data)
			if err != nil {
				return fmt.Errorf("failed to marshal chat request: %w", err)
			}
			wire = nativeChatWire{buffer.Bytes()}
		}
	}

	// Restoration may replace the native slot even if generation later
	// fails. Never save that state as an anonymous image handoff.
	if s.launch.handoff != nil {
		s.handoffBlocked = true
	}
	checkpoint, err := s.beginChatCheckpoint(ctx, req.CheckpointSession, func() ([]int, error) {
		return s.checkpointPromptTokens(ctx, wire, key)
	})
	if err != nil {
		return err
	}
	serverReq, err := s.newChatPost(ctx, "/v1/chat/completions", wire)
	if err != nil {
		return fmt.Errorf("error creating chat request: %w", err)
	}
	if key != "" {
		serverReq.Header.Set(preparedChatHeader, key)
	}

	serverReq.drain = true
	res, err := s.doNative(serverReq)
	if err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		slog.Error("llama-server chat error", "error", err)
		return s.incompleteStreamError(ctx, "chat", err, memoryVersion)
	}
	if res.StatusCode >= 400 {
		return s.streamHTTPError(ctx, res, memoryVersion)
	}
	defer res.Body.Close()

	scanner := streamio.NewLineScanner(res.Body, llamaServerStreamInitialBufferSize, llamaServerStreamMaxBufferSize)

	toolCalls := map[int]*llamaServerToolCallAccumulator{}
	var finalResp ChatResponse
	var hasFinalResp bool
	var progress llamaServerProgressEmitter
	var generationProgress GenerationProgressEmitter
	var lsResp nativeChatEvent
	var firstChoice [1]llamaServerChatChoice
	var events streamio.EventDecoder

	for ctx.Err() == nil && scanner.Scan() {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
			// Native chat normally streams one choice per token. Reuse that slot
			// within this request, clearing omitted fields before each decode.
			// Empty SSE separators still go through Read to reset event:error.
			if len(scanner.Bytes()) != 0 {
				firstChoice[0] = llamaServerChatChoice{}
				lsResp.llamaServerChatResponse = llamaServerChatResponse{Choices: firstChoice[:0]}
			}
			evt, failed, err := events.Read(ctx, scanner, &lsResp, llamaServerStreamMaxBufferSize)
			if failed {
				return s.runtimeStreamEventError(evt, memoryVersion)
			}
			if err != nil {
				// A choice, delta or tool can carry its own native error.
				// Apply the same memory and compute handling as a root error.
				var status api.StatusError
				if errors.As(err, &status) {
					return s.runtimeStreamError(status.ErrorMessage, memoryVersion, status.StatusCode)
				}
				return fmt.Errorf("error unmarshalling llama-server chat response: %w", err)
			}
			if len(evt) == 0 {
				continue
			}
			if bytes.Equal(evt, []byte("[DONE]")) {
				return s.incompleteStreamError(ctx, "chat", nil, memoryVersion)
			}

			if lsResp.Error != nil {
				return s.runtimeStreamEventError(evt, memoryVersion)
			}
			// We request one streamed choice. Never join tool fragments from
			// different choices or silently drop a non-streaming message.
			var choice *llamaServerChatChoice
			if len(lsResp.Choices) != 0 {
				choice = &lsResp.Choices[0]
				if choice.Index != 0 {
					return errors.New("llama-server returned an unexpected chat choice")
				}
				// Older runners can append unused text alternatives. Preserve
				// first-choice text, but never accept ambiguous tool batches.
				for _, other := range lsResp.Choices[1:] {
					if len(toolCalls) != 0 || len(choice.Delta.ToolCalls) != 0 || len(other.Delta.ToolCalls) != 0 {
						return errors.New("llama-server returned tools with multiple chat choices")
					}
				}
				if choice.Message != nil {
					return errors.New("llama-server returned a non-streaming chat message")
				}
				if choice.FinishReason != nil && strings.TrimSpace(*choice.FinishReason) == "" {
					choice.FinishReason = nil
				}
			}
			if choice == nil || choice.FinishReason == nil {
				if p := progress.next(lsResp.PromptProgress); p != nil {
					fn(ChatResponse{Message: api.Message{Role: "assistant"}, PromptProgress: p})
					if err := ctx.Err(); err != nil {
						return err
					}
				}
			}
			if choice == nil {
				continue
			}

			hasToolProgress := false
			for i := range choice.Delta.ToolCalls {
				tc := &choice.Delta.ToolCalls[i]
				// A continuation can omit its type. Never reinterpret another
				// kind of tool as an executable function.
				if tc.Type != "" && tc.Type != "function" {
					return errors.New("llama-server returned an unsupported tool call type")
				}
				// Index zero is a real call. A null or missing index must
				// never concatenate another fragment onto its name or arguments.
				if tc.Index == nil {
					return errors.New("llama-server response: missing tool call index")
				}
				index := *tc.Index
				if index < 0 {
					return fmt.Errorf("llama-server returned a negative tool call index: %d", index)
				}
				acc := toolCalls[index]
				if acc == nil {
					acc = &llamaServerToolCallAccumulator{index: index}
					toolCalls[index] = acc
				}
				args := &tc.Function.Arguments
				if args.fragment != nil {
					// A compact continuation has only an index and argument
					// text. Own those bytes before the next scanner read.
					acc.arguments.Write(args.fragment)
					hasToolProgress = hasToolProgress || len(args.fragment) != 0
					continue
				}
				acc.nullArguments = acc.nullArguments || args.null
				acc.append(tc.ID, tc.Function.Name, args.text)
				hasToolProgress = hasToolProgress || tc.ID != "" || tc.Function.Name != "" || args.text != ""
			}

			// Tool arguments stay private until final validation. Do not
			// materialize a public response for an otherwise empty delta.
			if choice.FinishReason == nil && choice.Delta.Content == "" && choice.Delta.ReasoningContent == "" && len(choice.Logprobs.Content) == 0 {
				if hasToolProgress {
					if p := generationProgress.Next("tool_call"); p != nil {
						fn(ChatResponse{Message: api.Message{Role: "assistant"}, GenerationProgress: p})
					}
				}
				continue
			}
			resp := ChatResponse{
				Message: api.Message{
					Role:     "assistant",
					Content:  choice.Delta.Content,
					Thinking: choice.Delta.ReasoningContent,
				},
				Logprobs: convertLogprobs(choice.Logprobs.Content, req.TopLogprobs > 0),
			}

			if choice.FinishReason != nil {
				doneReason, err := s.terminalReason(*choice.FinishReason, memoryVersion, true)
				if err != nil {
					return err
				}
				if len(toolCalls) == 0 && strings.EqualFold(strings.TrimSpace(*choice.FinishReason), "tool_calls") {
					return errors.New("llama-server reported tool_calls without tool calls")
				}

				resp.Done = true
				resp.DoneReason = doneReason
				resp.PromptEvalCount = lsResp.Timings.promptEvalCount()
				resp.PromptEvalCachedCount = lsResp.Timings.CacheN
				resp.PromptCacheReuse = lsResp.Timings.CacheReuse
				resp.PromptEvalDuration = time.Duration(lsResp.Timings.PromptMS * float64(time.Millisecond))
				resp.EvalCount = lsResp.Timings.PredictN
				resp.EvalDuration = time.Duration(lsResp.Timings.PredictMS * float64(time.Millisecond))
				resp.GPUFirst = lsResp.Timings.GPUFirst
				resp.SpeculativeDraftTokens, resp.SpeculativeAcceptedTokens = lsResp.Timings.speculativeCounts()
				completedCalls, err := accumulatedToolCalls(toolCalls, doneReason != DoneReasonLength)
				if err != nil {
					if doneReason != DoneReasonLength {
						return err
					}
					// Keep the limit visible to clients so they can request a complete,
					// smaller batch. Never expose even a valid prefix of a cut batch.
					resp.ToolCallsTruncated = true
				}
				resp.Message.ToolCalls = completedCalls
				finalResp = resp
				hasFinalResp = true
				break
			}

			fn(resp)
		}

		if hasFinalResp {
			break
		}
	}

	if hasFinalResp {
		// End the HTTP body before publishing tools/Done; the backend need not
		// close the TCP stream for an already completed generation to finish.
		if err := closeTerminalStream(ctx, res.Body); err != nil {
			return fmt.Errorf("error closing llama-server chat response: %w", err)
		}

		s.status.observeSpeculativeGeneration(speculativeGeneration, finalResp.SpeculativeDraftTokens, finalResp.SpeculativeAcceptedTokens)
		fn(finalResp)
		if checkpoint != nil {
			s.finishChatCheckpoint(ctx, checkpoint, finalResp.PromptEvalCount+finalResp.EvalCount, finalResp.PromptEvalCachedCount)
		}
		if s.launch.handoff != nil {
			// A revoked chat can still generate, but cannot own a saved slot.
			s.handoffBlocked = req.CheckpointSession != "" && checkpoint == nil
		}

		return nil
	}

	return s.incompleteStreamError(ctx, "chat", scanner.Err(), memoryVersion)
}

// encoding/json silently turns null into the zero string. An omitted
// argument list is allowed for legacy zero-argument calls, but an explicit
// null must invalidate the batch even when a sibling is complete.
type nativeToolArgumentDelta struct {
	text     string
	null     bool
	fragment []byte // compact events only, borrowed until the next Scan
}

func (a *nativeToolArgumentDelta) UnmarshalJSON(raw []byte) error {
	if bytes.Equal(raw, []byte("null")) {
		a.null = true
		return nil
	}
	// The stream decoder has already validated the surrounding frame.
	// Decode common small string fragments without a second JSON decoder.
	var scratch [128]byte
	f := nativeTokenFrame(raw)
	if text := f.text(scratch[:]); text != nil && len(f) == 0 {
		a.text = string(text)
		return nil
	}
	return json.Unmarshal(raw, &a.text)
}

type llamaServerToolCallAccumulator struct {
	index         int
	id            strings.Builder
	name          strings.Builder
	arguments     bytes.Buffer
	nullArguments bool
}

func (a *llamaServerToolCallAccumulator) append(id, name, arguments string) {
	// Most continuations have only argument text.
	if id != "" {
		a.id.WriteString(id)
	}
	if name != "" {
		a.name.WriteString(name)
	}
	// A tool argument can be an entire source file, delivered in token-sized
	// fragments. Keep the JSON bytes ready for validation without copying
	// the whole file from a completed string into another byte slice.
	a.arguments.WriteString(arguments)
}

type llamaServerChatToolCall struct {
	ID       string `json:"id,omitempty"`
	Index    int    `json:"index"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

func accumulatedToolCalls(accs map[int]*llamaServerToolCallAccumulator, allowMissingArguments bool) ([]api.ToolCall, error) {
	if len(accs) == 0 {
		return nil, nil
	}

	indices := make([]int, 0, len(accs))
	for index := range accs {
		if index < 0 {
			return nil, fmt.Errorf("llama-server returned a negative tool call index: %d", index)
		}
		indices = append(indices, index)
	}
	slices.Sort(indices)

	toolCalls := make([]api.ToolCall, 0, len(accs))
	var ids map[string]struct{}
	if len(accs) > 1 {
		ids = make(map[string]struct{}, len(accs))
	}
	// Iterate the calls actually received. Sparse or oversized wire indices
	// must not cause a scan over billions of absent calls (or integer overflow).
	for _, index := range indices {
		acc := accs[index]
		if acc == nil {
			continue
		}

		if strings.TrimSpace(acc.name.String()) == "" {
			return nil, errors.New("llama-server returned a tool call without a function name")
		}
		// IDs can span deltas. Only the assembled ID can be checked for
		// uniqueness. Legacy runners may omit IDs and rely on indices.
		id := acc.id.String()
		if ids != nil && id != "" {
			if _, duplicate := ids[id]; duplicate {
				return nil, errors.New("llama-server returned a duplicate tool call ID")
			}
			ids[id] = struct{}{}
		}
		var args api.ToolCallFunctionArguments
		if acc.nullArguments {
			return nil, fmt.Errorf("llama-server returned invalid tool call arguments for %q: unexpected null", acc.name.String())
		}
		arguments := bytes.TrimSpace(acc.arguments.Bytes())
		if len(arguments) == 0 && !allowMissingArguments {
			// A length stop can cut the call before its arguments arrive. Only an
			// explicit object (including {}) establishes a complete argument list.
			return nil, fmt.Errorf("llama-server returned incomplete tool call arguments for %q", acc.name.String())
		}
		if len(arguments) != 0 {
			if arguments[0] != '{' {
				return nil, fmt.Errorf("llama-server returned invalid tool call arguments for %q: expected an object", acc.name.String())
			}
			if err := args.UnmarshalJSON(arguments); err != nil {
				return nil, fmt.Errorf("llama-server returned invalid tool call arguments for %q: %w", acc.name.String(), err)
			}
		}

		toolCalls = append(toolCalls, api.ToolCall{
			ID: id,
			Function: api.ToolCallFunction{
				Index:     acc.index,
				Name:      acc.name.String(),
				Arguments: args,
			},
		})
	}

	return toolCalls, nil
}

func (s *llamaServerRunner) boundedChatOptions(options *api.Options) *api.Options {
	if options == nil {
		defaults := api.DefaultOptions()
		options = &defaults
	}
	bounded := *options
	bounded.NumPredict = boundedNumPredict(bounded.NumPredict, s.options.NumCtx)
	return &bounded
}

// Keep the sorted field order used by the native prepared-chat wire format.
type nativeChatRequest struct {
	BackendSampling     *bool          `json:"backend_sampling,omitempty"`
	CachePrompt         bool           `json:"cache_prompt"`
	ChatTemplateKwargs  map[string]any `json:"chat_template_kwargs,omitempty"`
	CountTokens         bool           `json:"count_tokens,omitempty"`
	FrequencyPenalty    float32        `json:"frequency_penalty"`
	Logprobs            bool           `json:"logprobs,omitempty"`
	Messages            any            `json:"messages"`
	MinP                float32        `json:"min_p"`
	NKeep               int            `json:"n_keep"`
	NPredict            int            `json:"n_predict"`
	PresencePenalty     float32        `json:"presence_penalty"`
	ReasoningBudget     *int           `json:"reasoning_budget_tokens,omitempty"`
	RepeatLastN         int            `json:"repeat_last_n"`
	RepeatPenalty       float32        `json:"repeat_penalty"`
	ResponseFormat      map[string]any `json:"response_format,omitempty"`
	ReturnProgress      bool           `json:"return_progress"`
	Seed                int            `json:"seed"`
	SpeculativeAdaptive *bool          `json:"speculative_adaptive,omitempty"`
	Stop                []string       `json:"stop"`
	Stream              bool           `json:"stream"`
	Temperature         float32        `json:"temperature"`
	Tools               api.Tools      `json:"tools,omitempty"`
	TopK                int            `json:"top_k"`
	TopLogprobs         int            `json:"top_logprobs,omitempty"`
	TopP                float32        `json:"top_p"`
	TypicalP            float32        `json:"typical_p"`
}

func encodeLlamaServerChatRequest(data *nativeChatRequest) (*bytes.Buffer, error) {
	buffer := &bytes.Buffer{}
	encoder := json.NewEncoder(buffer)
	encoder.SetEscapeHTML(false)
	if history, ok := data.Messages.(nativeTextHistory); ok {
		header := *data
		header.Messages = nil
		if err := encoder.Encode(&header); err != nil {
			return nil, err
		}
		return history.withOptions(buffer.Bytes())
	}
	if history, ok := data.Messages.(*nativeMediaHistory); ok {
		header := *data
		header.Messages = history.messages
		if err := encoder.Encode(&header); err != nil {
			return nil, err
		}
		wire, err := history.withMedia(buffer.Bytes())
		return bytes.NewBuffer(wire), err
	}
	return buffer, encoder.Encode(data)
}

func (s *llamaServerRunner) llamaServerChatRequest(req ChatRequest, stream bool) (*nativeChatRequest, error) {
	if req.Options == nil {
		opts := api.DefaultOptions()
		req.Options = &opts
	}

	messages, err := nativeChatHistory(req.Messages, req.mediaReuse)
	if err != nil {
		return nil, err
	}

	body := &nativeChatRequest{
		Messages:            messages,
		Stream:              stream,
		ReturnProgress:      stream,
		CachePrompt:         true,
		NPredict:            req.Options.NumPredict,
		NKeep:               req.Options.NumKeep,
		Temperature:         req.Options.Temperature,
		TopK:                req.Options.TopK,
		TopP:                req.Options.TopP,
		MinP:                req.Options.MinP,
		Stop:                req.Options.Stop,
		RepeatPenalty:       req.Options.RepeatPenalty,
		RepeatLastN:         req.Options.RepeatLastN,
		FrequencyPenalty:    req.Options.FrequencyPenalty,
		PresencePenalty:     req.Options.PresencePenalty,
		TypicalP:            req.Options.TypicalP,
		Seed:                req.Options.Seed,
		Tools:               req.Tools,
		BackendSampling:     req.Options.BackendSampling,
		SpeculativeAdaptive: req.Options.SpeculativeAdaptive,
	}
	if req.Options.ReasoningBudget != nil {
		budget := *req.Options.ReasoningBudget
		if budget < -1 || budget > 2097152 {
			return nil, fmt.Errorf("reasoning_budget must be between -1 and 2097152")
		}
		body.ReasoningBudget = req.Options.ReasoningBudget
	}
	if req.Logprobs {
		body.Logprobs = true
		body.TopLogprobs = max(req.TopLogprobs, 1)
	}
	if s.launch.modelArch == NemoChonkArchitecture || (s.launch.modelArch == MuseGlimmerArchitecture && s.metadata != nil && MuseGlimmerEffort(s.launch.modelArch, s.metadata.KV().String("tokenizer.chat_template"))) {
		effort := "max"
		if s.launch.modelArch == MuseGlimmerArchitecture {
			effort = "high"
		}
		if req.Think != nil {
			if req.Think.IsString() {
				effort = req.Think.String()
			} else if !req.Think.Bool() {
				effort = "low"
			}
		}
		body.ChatTemplateKwargs = map[string]any{"reasoning_effort": effort}
	} else if kwargs := llamaServerChatTemplateKwargs(req.Think); kwargs != nil {
		if s.launch.modelArch == inkling2Architecture && req.Think.IsBool() {
			if req.Think.Bool() {
				kwargs["reasoning_effort"] = "high"
			} else {
				kwargs["reasoning_effort"] = "none"
			}
		}
		body.ChatTemplateKwargs = kwargs
	}
	if format, err := llamaServerChatResponseFormat(req.Format); err != nil {
		return nil, err
	} else if format != nil {
		body.ResponseFormat = format
	}

	return body, nil
}

func llamaServerChatTemplateKwargs(think *api.ThinkValue) map[string]any {
	if think == nil {
		return nil
	}

	kwargs := map[string]any{
		"enable_thinking": think.Bool(),
	}
	if think.IsString() {
		if effort := think.String(); effort != "" {
			kwargs["reasoning_effort"] = effort
		}
	}
	return kwargs
}

// Keep the original JSON key order for templates that iterate message fields.
type nativeChatMessage[C any] struct {
	Content   C                         `json:"content"`
	Name      string                    `json:"name,omitempty"`
	Reasoning string                    `json:"reasoning_content,omitempty"`
	Role      string                    `json:"role"`
	CallID    string                    `json:"tool_call_id,omitempty"`
	Calls     []llamaServerChatToolCall `json:"tool_calls,omitempty"`
}

// Only multimodal conversations need a union of strings and content arrays.
// In text and tool histories, avoid reflection and boxing for every turn.
func nativeChatHistory(messages []api.Message, reuse *nativeMediaReuse) (any, error) {
	long := len(messages) >= 32
	var tools *nativeToolEncoder
	textBytes, callCount := 0, 0
	for i := range messages {
		m := &messages[i]
		callCount += len(m.ToolCalls)
		if long {
			textBytes += len(m.Role) + len(m.Content) + len(m.Thinking) + len(m.ToolName) + len(m.ToolCallID)
		}
		if len(m.Images) != 0 {
			mixed := make([]nativeChatMessage[any], len(messages))
			var media []nativeChatAttachment
			for j := range messages {
				entry, err := chatMessageWithMedia(&messages[j], &media, reuse, &tools)
				if err != nil {
					return nil, err
				}
				mixed[j] = entry
			}
			if len(media) != 0 {
				return &nativeMediaHistory{mixed, media}, nil
			}
			return mixed, nil
		}
	}
	// Direct encoding saves a second set of descriptors in tool histories,
	// so it also pays off for longer tool results. Keep encoding/json's
	// reusable scratch and exact-size copy for document-sized turns.
	if long {
		limit := 128
		if callCount > 0 {
			limit = 1024
		}
		if textBytes <= limit*len(messages) {
			return newNativeTextHistory(messages, callCount)
		}
	}
	if callCount > 1 {
		// Allocate all call descriptors together. Entries have disjoint,
		// capacity-limited slices, so appending to one cannot alter the next.
		tools = newNativeToolEncoder()
		tools.remaining = make([]llamaServerChatToolCall, callCount)
	}
	text := make([]nativeChatMessage[string], len(messages))
	for i := range messages {
		entry, err := chatMessageWithContent(&messages[i], messages[i].Content, &tools)
		if err != nil {
			return nil, err
		}
		text[i] = entry
	}
	return text, nil
}

func chatMessageWithContent[C any](msg *api.Message, content C, tools **nativeToolEncoder) (nativeChatMessage[C], error) {
	converted := nativeChatMessage[C]{Content: content, Role: msg.Role, Name: msg.ToolName, CallID: msg.ToolCallID}
	// Native templates decide which assistant reasoning belongs in the history.
	// Preserve it separately instead of changing content or thinking policy here.
	if msg.Role == "assistant" && msg.Thinking != "" {
		converted.Reasoning = msg.Thinking
	}
	if len(msg.ToolCalls) > 0 {
		// One encoder per history, including calls after a media turn.
		if *tools == nil {
			*tools = newNativeToolEncoder()
		}
		toolCalls, err := (*tools).calls(msg.ToolCalls)
		if err != nil {
			return nativeChatMessage[C]{}, err
		}
		converted.Calls = toolCalls
	}

	return converted, nil
}

func llamaServerChatMessage(msg *api.Message) (nativeChatMessage[any], error) {
	var tools *nativeToolEncoder
	return chatMessageWithMedia(msg, nil, nil, &tools)
}

func chatMessageWithMedia(msg *api.Message, media *[]nativeChatAttachment, reuse *nativeMediaReuse, tools **nativeToolEncoder) (nativeChatMessage[any], error) {
	converted, err := chatMessageWithContent[any](msg, &msg.Content, tools)
	if err != nil || len(msg.Images) == 0 {
		return converted, err
	}

	parts := make([]nativeChatContentPart, 0, len(msg.Images)+1)
	if msg.Content != "" {
		parts = append(parts, nativeChatContentPart{Text: msg.Content, Type: "text"})
	}
	for _, data := range msg.Images {
		part, err := llamaServerChatMediaPart(data, media, reuse)
		if err != nil {
			return nativeChatMessage[any]{}, err
		}
		// A single audio input is already encoded efficiently by encoding/json.
		// Defer it only when it can share framing with other attachments.
		if part.InputAudio != nil && media != nil && len(data) >= deferredMediaSize && (len(msg.Images) > 1 || len(*media) != 0) {
			*media = append(*media, nativeChatAttachment{data: data, audio: true})
			part.InputAudio.Data = nil
		}
		parts = append(parts, part)
	}
	converted.Content = parts
	return converted, nil
}

type nativeChatContentPart struct {
	ImageURL   *nativeChatImageURL   `json:"image_url,omitempty"`
	InputAudio *nativeChatInputAudio `json:"input_audio,omitempty"`
	Text       string                `json:"text,omitempty"`
	Type       string                `json:"type"`
}

type nativeChatImageURL struct {
	URL string `json:"url"`
}

type nativeChatInputAudio struct {
	Data   []byte `json:"data"`
	Format string `json:"format"`
}

func llamaServerChatMediaPart(data []byte, media *[]nativeChatAttachment, reuse *nativeMediaReuse) (nativeChatContentPart, error) {
	if format, ok := AudioFormat(data); ok {
		return nativeChatContentPart{Type: "input_audio", InputAudio: &nativeChatInputAudio{Data: data, Format: format}}, nil
	}

	data, err := reuse.imageBytes(data)
	if err != nil {
		return nativeChatContentPart{}, err
	}
	mime := http.DetectContentType(data)
	if !strings.HasPrefix(mime, "image/") {
		mime = "image/jpeg"
	}
	if media != nil && len(data) >= deferredMediaSize {
		*media = append(*media, nativeChatAttachment{data: data})
		return nativeChatContentPart{Type: "image_url", ImageURL: &nativeChatImageURL{URL: "data:" + mime + ";base64"}}, nil
	}
	return nativeChatContentPart{Type: "image_url", ImageURL: &nativeChatImageURL{URL: imageDataURL(mime, data)}}, nil
}

func llamaServerMediaBytes(data []byte) ([]byte, error) {
	// Empty media has always been serialized as an empty base64 string.
	if data == nil {
		return []byte{}, nil
	}
	if http.DetectContentType(data) != "image/webp" {
		return data, nil
	}

	img, err := webp.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("decode WebP image: %w", err)
	}

	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		return nil, fmt.Errorf("encode WebP image as PNG: %w", err)
	}
	return buf.Bytes(), nil
}

func llamaServerChatToolCalls(tcs []api.ToolCall) ([]llamaServerChatToolCall, error) {
	return newNativeToolEncoder().calls(tcs)
}

func (e *nativeToolEncoder) calls(tcs []api.ToolCall) ([]llamaServerChatToolCall, error) {
	var toolCalls []llamaServerChatToolCall
	if n := len(tcs); n > 0 && n <= len(e.remaining) {
		toolCalls, e.remaining = e.remaining[:n:n], e.remaining[n:]
	} else {
		toolCalls = make([]llamaServerChatToolCall, n)
	}
	for i, tc := range tcs {
		toolCalls[i].ID = tc.ID
		toolCalls[i].Index = tc.Function.Index
		toolCalls[i].Type = "function"
		toolCalls[i].Function.Name = tc.Function.Name

		args, err := e.callArguments(&tc.Function)
		if err != nil {
			return nil, err
		}
		toolCalls[i].Function.Arguments = args
	}

	return toolCalls, nil
}

func (e *nativeToolEncoder) callArguments(fn *api.ToolCallFunction) (string, error) {
	args, err := e.arguments(&fn.Arguments)
	if err != nil {
		return "", fmt.Errorf("failed to marshal tool call arguments for %q: %w", fn.Name, err)
	}
	return args, nil
}

func llamaServerChatResponseFormat(format json.RawMessage) (map[string]any, error) {
	format = bytes.TrimSpace(format)
	if len(format) == 0 {
		return nil, nil
	}

	switch string(format) {
	case `null`, `""`:
		return nil, nil
	case `"json"`:
		return map[string]any{"type": "json_object"}, nil
	default:
		if format[0] != '{' || !json.Valid(format) {
			return nil, fmt.Errorf("invalid format: %q; expected \"json\" or a valid JSON Schema object", format)
		}

		return map[string]any{
			"type": "json_schema",
			"json_schema": map[string]any{
				"name":   "schema",
				"schema": format,
			},
		}, nil
	}
}

func (s *llamaServerRunner) Embedding(ctx context.Context, input string, media [][]byte) ([]float32, int, error) {
	if err := s.acquireSlots(ctx, 1); err != nil {
		return nil, 0, err
	}
	defer s.sem.Release(1)
	defer s.status.beginRuntimeRequest(api.RequestID(ctx))()

	var prompt any = input
	if len(media) > 0 {
		if len(s.launch.projectors) == 0 {
			return nil, 0, api.StatusError{StatusCode: http.StatusNotImplemented, ErrorMessage: "model does not support media embeddings"}
		}
		multimodal := llamaServerMultimodalPrompt{PromptString: input + strings.Repeat(s.llamaServerMediaMarker(), len(media))}
		for _, m := range media {
			data, err := llamaServerMediaBytes(m)
			if err != nil {
				return nil, 0, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: err.Error()}
			}
			multimodal.MultimodalData = append(multimodal.MultimodalData, data)
		}
		prompt = multimodal
	}

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return nil, 0, err
	} else if status != ServerStatusReady {
		return nil, 0, fmt.Errorf("unexpected server status: %s", status)
	}

	// Single embeddings historically use json.Marshal with HTML escaping.
	// Borrow the immutable text only when that representation is identical.
	var span nativePromptSpan
	if len(media) == 0 && len(input) >= 8192 && nativePlainText(input) &&
		strings.IndexByte(input, '<') < 0 && strings.IndexByte(input, '>') < 0 && strings.IndexByte(input, '&') < 0 {
		span.raw = input
		prompt = ""
	}
	data, err := encodeNativeEmbedding(prompt, s.rawEmbeddings)
	if err != nil {
		return nil, 0, fmt.Errorf("error marshaling embed data: %w", err)
	}

	// Use /v1/embeddings (OAI-compatible) to get tokens_evaluated in the response
	var r nativeRequest
	if span.raw != "" {
		body, frameErr := span.frame(data, `"input":""`)
		if frameErr != nil {
			return nil, 0, frameErr
		}
		r, err = s.newPromptPost(ctx, "/v1/embeddings", body)
	} else {
		r, err = s.newNativePost(ctx, "/v1/embeddings", bytes.NewBuffer(data))
	}
	if err != nil {
		return nil, 0, fmt.Errorf("error creating embed request: %w", err)
	}

	resp, err := s.doNative(r)
	if err != nil {
		return nil, 0, fmt.Errorf("do embedding request: %w", err)
	}
	reply, err := readTransientResponse(ctx, resp)
	if err != nil {
		return nil, 0, fmt.Errorf("error reading embed response: %w", err)
	}
	defer reply.release()
	body := reply.body

	if resp.StatusCode >= 400 {
		statusCode, errMsg := normalizeEmbeddingError(resp.StatusCode, body)
		return nil, 0, api.StatusError{StatusCode: statusCode, ErrorMessage: errMsg}
	}

	return decodeEmbeddingResponse(body)
}

// The OpenAI-compatible "input" field requests prompt token counts.
type nativeEmbeddingRequest struct {
	Normalize int    `json:"embd_normalize,omitempty"`
	Encoding  string `json:"encoding_format"`
	Input     any    `json:"input"`
}

func newNativeEmbeddingRequest(input any, raw bool) nativeEmbeddingRequest {
	req := nativeEmbeddingRequest{Input: input, Encoding: "base64"}
	if raw {
		req.Normalize = -1
	}
	return req
}

func encodeNativeEmbedding(prompt any, raw bool) ([]byte, error) {
	prompt, media := splitNativeMedia(prompt)
	header, err := json.Marshal(newNativeEmbeddingRequest(prompt, raw))
	if err != nil || media == nil {
		return header, err
	}
	return encodeNativeMedia(header, media)
}

func decodeEmbeddingResponse(body []byte) ([]float32, int, error) {
	body = bytes.TrimSpace(body)
	if len(body) == 0 {
		return nil, 0, errors.New("empty embedding response")
	}
	var vector []float32
	var tokens int
	if body[0] == '[' {
		// Legacy runners return either a flat vector or one pooled row.
		var items []struct {
			Error           *nativeEmbeddingError `json:"error"`
			Index           int                   `json:"index"`
			Embedding       json.RawMessage       `json:"embedding"`
			TokensEvaluated int                   `json:"tokens_evaluated"`
		}
		if err := json.Unmarshal(body, &items); err != nil {
			return nil, 0, fmt.Errorf("unmarshal embedding response: %w", err)
		}
		if len(items) != 1 {
			return nil, 0, fmt.Errorf("expected one embedding result, got %d", len(items))
		}
		if items[0].Index != 0 {
			return nil, 0, errors.New("invalid single embedding index")
		}
		tokens = items[0].TokensEvaluated
		if tokens < 0 {
			return nil, 0, errors.New("negative embedding token count")
		}
		raw := items[0].Embedding
		if bytes.Contains(raw, []byte("null")) {
			return nil, 0, errors.New("null value in embedding")
		}
		if err := json.Unmarshal(raw, &vector); err != nil {
			var nested [][]float32
			if nestedErr := json.Unmarshal(raw, &nested); nestedErr != nil {
				return nil, 0, fmt.Errorf("unmarshal embedding values: %w", err)
			}
			if len(nested) != 1 {
				return nil, 0, fmt.Errorf("expected one pooled embedding row, got %d", len(nested))
			}
			vector = nested[0]
		}
	} else {
		response, packed := compactEmbeddingReply(body, 1)
		if !packed {
			if err := json.Unmarshal(body, &response); err != nil {
				return nil, 0, fmt.Errorf("unmarshal embedding response: %w", err)
			}
		}
		if len(response.Data) != 1 {
			return nil, 0, fmt.Errorf("expected one embedding result, got %d", len(response.Data))
		}
		if index := response.Data[0].Index; index != nil && *index != 0 {
			return nil, 0, errors.New("invalid single embedding index")
		}
		vector = response.Data[0].Embedding
		var err error
		tokens, err = response.tokenCount()
		if err != nil {
			return nil, 0, err
		}
	}
	if len(vector) == 0 {
		return nil, 0, errors.New("runner returned an empty embedding vector")
	}
	return vector, tokens, nil
}

func normalizeEmbeddingError(statusCode int, body []byte) (int, string) {
	errMsg := extractLlamaServerErrorMessage(body)
	if errMsg == "" {
		errMsg = strings.TrimSpace(string(body))
	}
	return normalizeEmbeddingMessage(statusCode, errMsg)
}

func normalizeEmbeddingMessage(statusCode int, errMsg string) (int, string) {
	if IsOutOfMemoryMessage(errMsg) {
		return http.StatusInsufficientStorage, errMsg
	}
	if (statusCode == http.StatusBadRequest || statusCode == http.StatusInternalServerError) && isEmbeddingInputLimitError(errMsg) {
		// 413 (Request Entity Too Large) distinguishes "input too long" from
		// other 400s so the server's truncate-and-retry path can tell a real
		// length problem apart from unrelated validation.
		return http.StatusRequestEntityTooLarge, "the input length exceeds the context length"
	}

	return statusCode, errMsg
}

func extractLlamaServerErrorMessage(body []byte) string {
	var resp struct {
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(body, &resp); err != nil || len(resp.Error) == 0 {
		return ""
	}

	var msg string
	if err := json.Unmarshal(resp.Error, &msg); err == nil {
		return strings.TrimSpace(msg)
	}

	var nested struct {
		Message string `json:"message"`
	}
	if err := json.Unmarshal(resp.Error, &nested); err == nil {
		return strings.TrimSpace(nested.Message)
	}

	return ""
}

const promptTooLongMessage = "the prompt is longer than the context length currently available to the model; shorten the prompt, adjust the context length in settings, or use a model with a longer context length"

func isEmbeddingInputLimitError(errMsg string) bool {
	msg := strings.ToLower(errMsg)
	// Other failures (e.g. an image that is too large or an invalid context
	// setting) cannot be fixed by discarding part of the caller's text.
	if strings.HasPrefix(msg, "input too large") || strings.HasPrefix(msg, "input is too large") ||
		strings.Contains(msg, "increase the physical batch size") || strings.Contains(msg, "exceeds the available context") {
		return true
	}
	hasContextLimit := strings.Contains(msg, "context length") || strings.Contains(msg, "context size")
	return hasContextLimit && (strings.Contains(msg, "exceed") || strings.Contains(msg, "longer than") || strings.Contains(msg, "too long"))
}

type nativeTokenIDs []int

func (ids *nativeTokenIDs) UnmarshalJSON(data []byte) error {
	if values, ok := compactTokenIDs(data); ok {
		*ids = values
		return nil
	}
	// A null row can represent empty input. A null item is never a token
	// and encoding/json would silently substitute zero or reuse an old ID.
	if len(data) > 0 && data[0] == '[' && bytes.Contains(data, []byte("null")) {
		return fmt.Errorf("null token ID in native response")
	}
	return json.Unmarshal(data, (*[]int)(ids))
}

func compactTokenIDs(data []byte) ([]int, bool) {
	ids, _, ok := readCompactTokenIDs(data, false)
	return ids, ok
}

// Most token IDs have at most six digits. When forwarding the original
// array, find the delimiter without converting each digit to an integer.
func compactDigitRun(data []byte) int {
	if len(data) >= 8 {
		// XOR maps ASCII digits to 0..9. Adding 118 sets the high bit at
		// 10. Retain the original high bits for non-ASCII bytes. Lanes
		// before the first non-digit cannot carry into the next byte.
		x := binary.LittleEndian.Uint64(data) ^ 0x3030303030303030
		mask := (x | (x + 0x7676767676767676)) & 0x8080808080808080
		if mask != 0 {
			return bits.TrailingZeros64(mask) / 8
		}
	}
	i := 0
	for i < 10 && i < len(data) && data[i]-'0' < 10 {
		i++
	}
	return i
}

// Keep the token array as validated wire bytes when the caller can forward it.
func readCompactTokenIDs(data []byte, forward bool) ([]int, int, bool) {
	return readCompactTokenIDsInto(data, forward, 1, nil)
}

// A batch may already have copied the validated IDs before offset. There
// must still be an ID after the last separator, even on a prefix hit.
func readCompactTokenIDsInto(data []byte, forward bool, offset int, values []int) ([]int, int, bool) {
	end := len(data) - 1
	if end <= offset || data[0] != '[' || data[end] != ']' || data[offset]-'0' >= 10 {
		return nil, 0, false
	}
	if forward {
		count := 0
		for i := offset; i < end; {
			digits := compactDigitRun(data[i:])
			if !validCompactToken(data, i, digits, end) {
				return nil, 0, false
			}
			i += digits + 1
			count++
		}
		return nil, count, true
	}

	// Batches can supply storage sized for all rows in one pass.
	if values == nil {
		n := 1 + bytes.Count(data, []byte(","))
		if n > end/2 { // Each ID needs at least one digit between separators.
			return nil, 0, false
		}
		values = make([]int, 0, n)
	}
	for i := offset; i < end; {
		start := i
		value := 0
		for i < end && data[i]-'0' < 10 {
			value = value*10 + int(data[i]-'0')
			i++
		}
		if !validCompactToken(data, start, i-start, end) {
			return nil, 0, false
		}
		values = append(values, value)
		i++
	}
	return values, len(values), true
}

// Both scans stop at a non-digit, at latest the closing bracket. Leave
// signed, oversized and non-compact values to encoding/json.
func validCompactToken(data []byte, start, digits, end int) bool {
	stop := start + digits
	return digits > 0 && digits <= 9 && (digits == 1 || data[start] != '0') &&
		(stop == end || (data[stop] == ',' && stop+1 < end))
}

const nativeTokensPrefix = `{"tokens":`

// compactCompletionTokens owns a complete /tokenize response validated above.
// Its envelope is replaced at submission. No request shares this storage.
type compactCompletionTokens []byte

// keepEnds removes a nonempty middle span of a validated compact integer array.
// Search inwards from the retained ends, leaving their original digits intact.
func (tokens compactCompletionTokens) keepEnds(keep, tail int) compactCompletionTokens {
	// Every two bytes contain at most one comma. Skip blocks that cannot
	// include the target separator, even if a block ends inside an ID.
	// Leave a few IDs for the exact search at each end.
	const small = 32
	front := len(nativeTokensPrefix) + 1 // skip the opening bracket
	for keep >= small {
		next := front + 2*(keep-1)
		keep -= bytes.Count(tokens[front:next], []byte(","))
		front = next
	}
	for range keep {
		front += bytes.IndexByte(tokens[front:], ',') + 1
	}
	back := len(tokens) - 2 // keep both closing delimiters
	for tail >= small {
		next := back - 2*(tail-1)
		tail -= bytes.Count(tokens[next:back], []byte(","))
		back = next
	}
	for range tail {
		back = bytes.LastIndexByte(tokens[:back], ',')
	}
	if tail > 0 {
		back++ // front already includes any required comma
	} else if keep > 0 {
		front-- // no suffix follows the last kept ID
	}
	length := front + len(tokens) - back
	if length < cap(tokens)/2 {
		// Release a disproportionately large tokenizer reply during inference.
		result := make(compactCompletionTokens, 0, length+bytes.MinRead)
		result = append(result, tokens[:front]...)
		return append(result, tokens[back:]...)
	}
	return append(tokens[:front], tokens[back:]...)
}

type nativeTokenReply struct {
	ids     []int
	compact compactCompletionTokens
	count   int
}

func parseTokenizeResponse(body []byte, forward bool) (nativeTokenReply, error) {
	return decodeNativeTokens(body, forward, false)
}

// The checkpoint route and /tokenize both return this exact envelope.
// Any extra key (including an error) requires the full JSON decoder.
func compactNativeTokens(body []byte, forward bool) (nativeTokenReply, bool) {
	trimmed := bytes.Trim(body, " \r\n\t")
	if !bytes.HasPrefix(trimmed, []byte(nativeTokensPrefix)) || trimmed[len(trimmed)-1] != '}' {
		return nativeTokenReply{}, false
	}
	ids, n, ok := readCompactTokenIDs(trimmed[len(nativeTokensPrefix):len(trimmed)-1], forward)
	if forward && ok {
		return nativeTokenReply{compact: compactCompletionTokens(trimmed), count: n}, true
	}
	return nativeTokenReply{ids: ids, count: n}, ok
}

// Token counts and ID lists share one envelope. Legacy runners can return
// IDs for a count-only request. When both fields are present, they must agree.
func decodeNativeTokens(body []byte, forward, countOnly bool) (nativeTokenReply, error) {
	// For short prompts the normal encoder is cheaper than splitting the body.
	// Count-only callers never need the actual IDs, even for legacy replies.
	if !countOnly && len(body) < 4096 {
		forward = false
	}
	if reply, ok := compactNativeTokens(body, forward); ok {
		return reply, nil
	}
	var result struct {
		Error  *nativeReplyError `json:"error"`
		Tokens nativeTokenIDs    `json:"tokens"`
		Count  *int              `json:"count"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return nativeTokenReply{}, err
	}
	if result.Tokens == nil {
		if countOnly && result.Count != nil && *result.Count >= 0 {
			return nativeTokenReply{count: *result.Count}, nil
		}
		return nativeTokenReply{}, errors.New("llama-server tokenization response missing tokens")
	}
	if result.Count != nil && *result.Count != len(result.Tokens) {
		return nativeTokenReply{}, errors.New("inconsistent token count from llama-server")
	}
	return nativeTokenReply{ids: result.Tokens, count: len(result.Tokens)}, nil
}

// Forward the validated tokenizer reply in place. A grammar, schema or
// long stop list can exceed its spare capacity. In that case let the HTTP
// writer consume both slices without first copying the entire prompt.
type nativeCompletionBody struct {
	head, tail []byte
	text       string
}

func (b nativeCompletionBody) Len() int { return len(b.head) + len(b.text) + len(b.tail) }

func (b nativeCompletionBody) Bytes() []byte {
	if b.text != "" {
		out := make([]byte, 0, b.Len())
		out = append(out, b.head...)
		out = append(out, b.text...)
		return append(out, b.tail...)
	}
	return append(b.head, b.tail...)
}

func (b nativeCompletionBody) reader() io.Reader {
	if b.text != "" {
		return io.MultiReader(bytes.NewReader(b.head), strings.NewReader(b.text), bytes.NewReader(b.tail))
	}
	if len(b.tail) > cap(b.head)-len(b.head) {
		return &net.Buffers{b.head, b.tail}
	}
	return bytes.NewReader(b.Bytes())
}

func (s *llamaServerRunner) newPromptPost(ctx context.Context, route string, body nativeCompletionBody) (nativeRequest, error) {
	r, err := s.newNativePost(ctx, route, body.reader())
	if err != nil {
		return nativeRequest{}, err
	}
	// net/http cannot infer length or replay cursors for a segmented body.
	r.ContentLength = int64(body.Len())
	if body.text != "" {
		r.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(body.reader()), nil }
	}
	return r, nil
}

func encodeNativeCompletion(req llamaServerCompletionRequest) (nativeCompletionBody, error) {
	tokens, compact := req.Prompt.(compactCompletionTokens)
	span := borrowNativePrompt(req.Prompt)
	var media [][]byte
	if compact {
		req.Prompt = nil
	} else if span.active() {
		req.Prompt = ""
	} else {
		req.Prompt, media = splitNativeMedia(req.Prompt)
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(req); err != nil {
		return nativeCompletionBody{}, err
	}
	if span.active() {
		return span.frame(buf.Bytes(), `"prompt":""`)
	}
	if compact {
		// "tokens" and "prompt" have the same width.
		copy(tokens, `{"prompt":`)
		tokens[len(tokens)-1] = ','
		return nativeCompletionBody{head: tokens, tail: buf.Bytes()[1:]}, nil
	}
	if media != nil {
		wire, err := encodeNativeMedia(buf.Bytes(), media)
		if err != nil {
			return nativeCompletionBody{}, err
		}
		return nativeCompletionBody{head: wire}, nil
	}
	return nativeCompletionBody{head: buf.Bytes()}, nil
}

func decodeTokenizeResponse(body []byte) ([]int, error) {
	reply, err := parseTokenizeResponse(body, false)
	return reply.ids, err
}

func (s *llamaServerRunner) tokenize(ctx context.Context, content any, addSpecial bool) ([]int, error) {
	reply, err := s.transientTokenReply(ctx, content, addSpecial, false)
	if err != nil {
		return nil, err
	}
	defer reply.release()
	return decodeTokenizeResponse(reply.body)
}

// Allow encodeNativeCompletion to append options to a large token list in place.
func readNativeReply(body io.Reader, length int64) ([]byte, error) {
	return streamio.ReadReply(body, length, length >= 4096)
}

func (s *llamaServerRunner) transientTokenReply(ctx context.Context, content any, addSpecial, countOnly bool) (nativeBatch, error) {
	resp, err := s.requestTokens(ctx, content, addSpecial, countOnly)
	if err != nil {
		return nativeBatch{}, err
	}
	return readTransientResponse(ctx, resp)
}

func (s *llamaServerRunner) requestTokens(ctx context.Context, content any, addSpecial, countOnly bool) (*http.Response, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	span := borrowNativePrompt(content)
	if span.active() {
		content = ""
	}
	req := struct {
		Content    any  `json:"content"`
		AddSpecial bool `json:"add_special,omitempty"`
		CountOnly  bool `json:"count_only,omitempty"`
	}{
		Content:    content,
		AddSpecial: addSpecial,
		CountOnly:  countOnly,
	}

	data, err := encodeNativeInput(req)
	if err != nil {
		return nil, err
	}

	var r nativeRequest
	if span.active() {
		body, frameErr := span.frame(data.Bytes(), `"content":""`)
		if frameErr != nil {
			return nil, frameErr
		}
		r, err = s.newPromptPost(ctx, "/tokenize", body)
	} else {
		r, err = s.newNativePost(ctx, "/tokenize", data)
	}
	if err != nil {
		return nil, err
	}
	resp, err := s.doNative(r)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode >= 400 {
		body, err := readNativeResponse(ctx, resp)
		if err != nil {
			return nil, err
		}
		return nil, fmt.Errorf("tokenize error: %s", body)
	}
	return resp, nil
}

// Tokenize calls llama-server's /tokenize endpoint.
func (s *llamaServerRunner) Tokenize(ctx context.Context, content string) ([]int, error) {
	return s.tokenize(ctx, content, false)
}

// Native vocabularies usually use at most six decimal digits. Keep 000
// through 999 so each ID needs at most two groups, including zero padding.
var tokenDecimals = func() [1000][3]byte {
	var table [1000][3]byte
	for i := range table {
		table[i] = [3]byte{'0' + byte(i/100), '0' + byte(i/10%10), '0' + byte(i%10)}
	}
	return table
}()

func appendTokenID(dst []byte, id int) []byte {
	if uint(id) >= 1_000_000 {
		return strconv.AppendInt(dst, int64(id), 10)
	}
	lead := id
	if id >= 1000 {
		lead = id / 1000
	}
	d := tokenDecimals[lead]
	if lead >= 100 {
		dst = append(dst, d[0], d[1], d[2])
	} else if lead >= 10 {
		dst = append(dst, d[1], d[2])
	} else {
		dst = append(dst, d[2])
	}
	if id >= 1000 {
		dst = append(dst, tokenDecimals[id%1000][:]...)
	}
	return dst
}

// Avoid reflecting over every integer and copying the full token prefix
// again for long generate contexts and truncated embedding inputs.
func encodeNativeDetokenize(tokens []int) []byte {
	if tokens == nil {
		return []byte(`{"tokens":null}`)
	}
	// Vocabulary IDs typically take at most six digits plus a comma.
	out := make([]byte, 0, len(`{"tokens":[]}`)+7*len(tokens))
	out = append(out, `{"tokens":[`...)
	for i, token := range tokens {
		if i > 0 {
			out = append(out, ',')
		}
		out = appendTokenID(out, token)
	}
	return append(out, ']', '}')
}

// Detokenize calls llama-server's /detokenize endpoint.
func (s *llamaServerRunner) Detokenize(ctx context.Context, tokens []int) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	data := encodeNativeDetokenize(tokens)
	r, err := s.newNativePost(ctx, "/detokenize", bytes.NewBuffer(data))
	if err != nil {
		return "", err
	}
	resp, err := s.doNative(r)
	if err != nil {
		return "", err
	}
	reply, err := readTransientResponse(ctx, resp)
	if err != nil {
		return "", err
	}
	defer reply.release()
	body := reply.body

	if resp.StatusCode >= 400 {
		return "", fmt.Errorf("detokenize error: %s", body)
	}

	if text, ok := nativeReplyString(body, `{"content":"`); ok {
		return text, nil
	}
	var result struct {
		Error   *nativeReplyError `json:"error"`
		Content *string           `json:"content"`
	}
	if err := json.Unmarshal(body, &result); err != nil {
		return "", err
	}

	if result.Content == nil {
		return "", errors.New("llama-server detokenize response missing content")
	}
	return *result.Content, nil
}

func (s *llamaServerRunner) Close() error {
	// Fence off startup retries before waiting for a checkpoint. A retry
	// that already started will be seen by stopProcess below.
	s.processMu.Lock()
	s.closed = true
	if s.cancelPending != nil {
		s.cancelPending()
	}
	s.processMu.Unlock()
	// Give an already frozen snapshot a bounded chance to finish. A stuck
	// native capture must never prevent process termination.
	if save := s.checkpointWriting.Load(); save != nil {
		select {
		case <-save.captured:
			save.wait(context.Background(), 2*time.Second)
		default:
		}
	}
	return errors.Join(s.stopProcess(), s.removeSplitDirs())
}

func (s *llamaServerRunner) stopProcess() error {
	s.processMu.Lock()
	defer s.processMu.Unlock()
	if s.cmd != nil && s.cmd.Process != nil {
		if exitedProcessState(s.cmd, s.done) != nil {
			return nil
		}
		pid := s.cmd.Process.Pid
		slog.Debug("stopping llama-server", "pid", pid)
		if err := s.cmd.Process.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
			return err
		}
		if s.done != nil {
			slog.Debug("waiting for llama-server to exit", "pid", pid)
			<-s.done
		}
		slog.Debug("llama-server stopped", "pid", pid)
	}
	return nil
}

// ml.GetDevicesEnv filters CUDA and ROCm groups in launch order. The child
// numbers those devices from zero, even if discovery skipped an adapter or
// selected a different order. Keep discovery names on returned DeviceInfos.
func (s *llamaServerRunner) logDeviceName(index int) string {
	gpu := s.gpus[index]
	if len(s.gpus) == 1 {
		return gpu.Name // deviceBytesLocked also accepts a single renumbered GPU.
	}
	switch gpu.Library {
	case "CUDA":
		// Mixed groups deliberately leave CUDA_VISIBLE_DEVICES alone.
		for _, other := range s.gpus {
			if other.Library != gpu.Library {
				return gpu.Name
			}
		}
		return gpu.Library + strconv.Itoa(index)
	case "ROCm":
		// ROCm is always filtered, including in a mixed group.
		ordinal := 0
		for _, other := range s.gpus[:index] {
			if other.Library == gpu.Library {
				ordinal++
			}
		}
		return gpu.Library + strconv.Itoa(ordinal)
	}
	return gpu.Name
}

// GetDeviceInfos returns device info for GPUs used by this runner, with FreeMemory
// updated to reflect actual usage. Uses the minimum of:
//   - Our accounting: TotalMemory minus tracked VRAM allocations
//   - System-reported: free VRAM from llama-server at load time minus our allocations
//
// The min-of-two approach handles both our own usage (accurate) and external
// consumers (system-reported, may be optimistic on some platforms).
func (s *llamaServerRunner) GetDeviceInfos(ctx context.Context) []ml.DeviceInfo {
	if len(s.gpus) == 0 {
		return nil
	}
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()
	managed, observed := s.status.managedVRAM()

	infos := make([]ml.DeviceInfo, 0, len(s.gpus))
	for i, gpu := range s.gpus {
		// Omit unmeasured devices so discovery can query the driver. Neither
		// startup free space nor a KV-only event measures the runner's total.
		// A single GPU may be renumbered in the child, and an explicit zero
		// from its native allocator is still a measurement.
		name := s.logDeviceName(i)
		_, measured := s.vramByDevice[name]
		if !measured && !(len(s.gpus) == 1 && (observed || len(s.vramByDevice) > 0)) {
			continue
		}
		used := s.deviceBytesLocked(name, managed, observed)

		// Our accounting: total minus what we allocated
		var accountedFree uint64
		if used < gpu.TotalMemory {
			accountedFree = gpu.TotalMemory - used
		}

		// System-reported: what the GPU said was free at load time, minus what
		// we've allocated since. This captures external consumers on platforms
		// where the driver reports accurately.
		systemFree := accountedFree // default to our accounting
		sysFree, ok := s.systemFreeAtLoad[name]
		if !ok && len(s.gpus) == 1 && len(s.systemFreeAtLoad) == 1 {
			// As in deviceBytesLocked, the subprocess can see CUDA0 even
			// when the selected device had a different discovery ordinal.
			for _, free := range s.systemFreeAtLoad {
				sysFree, ok = free, true
			}
		}
		if ok {
			if used < sysFree {
				systemFree = sysFree - used
			} else {
				systemFree = 0
			}
		}

		// Take the minimum â€” never optimistic
		gpu.FreeMemory = min(accountedFree, systemFree)
		infos = append(infos, gpu)
	}
	return infos
}

// MemorySize uses native CUDA allocation accounting when available, otherwise
// post-load buffer logs. CUDA accounting includes graph pools and the current
// expert cache, but not driver allocations or other processes.
func (s *llamaServerRunner) MemorySize() (total, vram uint64) {
	s.memoryMu.RLock()
	managed, observed := s.status.managedVRAM()
	memTotal := s.memTotal
	memGPU := s.memGPU
	host := memTotal - min(memTotal, memGPU)
	if observed {
		memGPU = managed
	} else {
		memGPU = s.currentGPUBytesLocked(memGPU)
	}
	memModelFileBacked := s.memModelFileBacked
	memCPUMappedModel := s.memCPUMappedModel
	auxiliaryHost, hostExperts := s.memAuxiliaryHost, s.memHostExperts
	moeRAMWeightLimit := s.moeRAMWeightLimit
	totalLayers := s.totalLayers
	gpuLayers := s.gpuLayers
	cpuWeights := s.layerPlacementObserved && gpuLayers == 0
	gpuLayerOverflow := s.gpuLayerOverflow
	initialHost, currentHost := s.hostContextMemoryLocked()
	s.memoryMu.RUnlock()

	if memTotal > 0 || observed {
		host -= min(host, initialHost)
		vram = memGPU
		// With mmap, llama-server reports each CPU_Mapped model buffer as the
		// file-offset span of its CPU-resident tensors. During partial offload
		// that span covers nearly the whole file (the first and last tensors
		// stay on CPU), re-counting weights already held in device buffers.
		// Only buffers that mirror the on-disk file can overlap this way;
		// repacked copies such as CPU_REPACK are separate real allocations and
		// must be left intact. Weights cannot exceed the model file on disk, so
		// trim that overlap from the mmap-backed (reclaimable page cache) portion.
		if moeRAMWeightLimit > 0 && memCPUMappedModel > 0 {
			// Managed host tensors reserve addresses across the GGUF files, but only
			// the locked cache consumes weight RAM. KV and other allocations stay counted.
			host -= min(host, memCPUMappedModel)
			host = vramAdd(host, min(memCPUMappedModel, moeRAMWeightLimit))
		} else if memCPUMappedModel > 0 {
			if modelSize := modelFileSize(s.modelPath, s.metadata); modelSize > 0 && memModelFileBacked > modelSize {
				host -= min(host, memCPUMappedModel, memModelFileBacked-modelSize)
			}
		}
		if totalLayers > 0 && gpuLayers >= totalLayers && gpuLayerOverflow == 0 && moeRAMWeightLimit == 0 && !hostExperts {
			// The layer count only describes the target. KV and recurrent
			// state for both contexts are already tracked in currentHost.
			host = auxiliaryHost
		}
		return vramAdd(host, currentHost, vram), vram
	}
	// A KV measurement alone says nothing about the weights. Keep the
	// file-size estimate until buffer or allocator measurements are available.
	slog.Debug("llama-server buffer sizes not available, falling back to file size estimate", "model", s.modelPath)
	weights := modelFileSize(s.modelPath, s.metadata)
	total = vramAdd(weights, memGPU, currentHost)
	if cpuWeights || s.options.NumGPU == 0 || len(s.gpus) == 0 {
		return total, memGPU
	}
	// The fallback can include host weights, especially for a large MoE
	// model. Cap only the estimate, never a measured GPU allocation.
	var capacity uint64
	for i, gpu := range s.gpus {
		if main := s.options.MainGPU; main != nil && *main != i {
			continue
		}
		if gpu.TotalMemory == 0 {
			capacity = math.MaxUint64 // unknown
			break
		}
		capacity = vramAdd(capacity, gpu.TotalMemory)
	}
	if limit := s.options.GPUVRAMLimitMiB; limit != nil && *limit > 0 {
		capacity = min(capacity, vramMul(uint64(*limit), bytesPerMiB))
	}
	return total, max(memGPU, min(vramAdd(weights, memGPU), capacity))
}

// memoryParsingWriter wraps an io.Writer and parses llama-server log output
// for buffer size lines. It updates the runner's per-device VRAM tracking.
//
// Parsed line formats (all backends):
//
//	CUDA0 model buffer size =   852.89 MiB
//	CUDA0 KV buffer size =  1920.00 MiB
//	CUDA0 compute buffer size =   378.04 MiB
//	CPU_Mapped model buffer size =   308.23 MiB
//	CUDA_Host compute buffer size =   268.05 MiB
//	MTL0_Mapped model buffer size =  1918.35 MiB
//	ROCm0 model buffer size =  1918.35 MiB
type memoryParsingWriter struct {
	inner              io.Writer
	runner             *llamaServerRunner
	buffers            map[memoryBufferKey]memoryBuffer
	totals             bufferTotals
	buffersChanged     bool
	tail               []byte
	discardingLine     bool
	targetContext      memoryContextState
	draftContext       memoryContextState
	draftLoading       bool
	draftPreloaded     bool // paired MTP weights precede the first target context
	draftWeightLimit   uint64
	boundedExpertCache uint64
	hostExpertOverride bool // fixed launch policy, also applies after a retry
	overflowByDevice   map[string]int
	managedMappings    bool
	kvCommitted        *api.RuntimeKVCommitment
	projectorState     string
	projectorProgress  *float64
}

// Attaching or discarding a draft does not retire the target's context.
// Keep its refit boundary and the last reported KV bank across draft logs.
type memoryContextState struct {
	kvCacheGroup      string
	hasContextBuffers bool
	lastKVBuffer      *memoryBufferKey
}

func (w *memoryParsingWriter) currentContextLocked() *memoryContextState {
	if w.draftLoading {
		return &w.draftContext
	}
	return &w.targetContext
}

type memoryBufferKey struct {
	component  string
	backend    string
	kind       string
	cacheGroup string
	draft      bool
}

type memoryBuffer struct {
	bytes           uint64
	capacityBytes   uint64 // virtual KV capacity reported by native growth logs
	growing         bool
	previousContext bool // keep workspace estimates until the next reservation
}

// deviceFreeRegex matches per-device free VRAM reported at model load time:
//
//	using device CUDA0 (NVIDIA GeForce RTX 4060 Ti) (0000:01:00.0) - 15221 MiB free
//	using device MTL0 (Apple M5 Max) (unknown id) - 110100 MiB free
//	using device ROCm0 (AMD Radeon RX 6800) (0000:06:00.0) - 16196 MiB free
var deviceFreeRegex = regexp.MustCompile(`using device (\S+)\s+\(.*\)\s+-\s+(\d+)\s+MiB free`)

// bufferSizeRegex matches llama-server buffer size lines and captures the
// component so repeated fit/probe values can be replaced by the final load.
var bufferSizeRegex = regexp.MustCompile(`(?m)(?:^|\n)[^\n:]*?([A-Za-z_][A-Za-z0-9_]*):\s+(\S+)\s+(model|KV|compute|output|RS|h_nextn)\s+buffer size\s*=\s*([\d.]+)\s*MiB`)
var residentExpertCacheRegex = regexp.MustCompile(`impl:\s+(\S+)\s+MoE cache size =\s+([\d.]+) MiB for [\d.]+ MiB of host experts`)
var residentHostWeightsRegex = regexp.MustCompile(`moe_ram: locked all ([\d.]+) MiB of managed host weights;`)
var boundedExpertCacheRegex = regexp.MustCompile(`gpu-exclusive:\s+([\d.]+)\s+MiB bounded expert cache`)

var (
	offloadedLayersRegex      = regexp.MustCompile(`offloaded\s+(\d+)/(\d+)\s+layers to GPU`)
	fitOverflowingLayersRegex = regexp.MustCompile(`common_params_fit_impl:\s+-\s+([^\s:]+).*:\s+(\d+)\s+layers\s+\(\s*(\d+)\s+overflowing\)`)
	kvGrowthCapacityRegex     = regexp.MustCompile(`KV growth:\s+\d+ initial cells,\s+\d+ logical cells,\s+([\d.]+) MiB virtual capacity`)
)

// isGPUBuffer returns true if the backend buffer name represents GPU memory.
// CPU, BLAS, and host-pinned buffers (*_Host) are not GPU memory.
// Device-mapped buffers (e.g., MTL0_Mapped) ARE GPU memory â€” they're model
// weights in device-accessible memory. Only CPU_Mapped is CPU memory.
func isGPUBuffer(name string) bool {
	if name == "CPU" || name == "BLAS" || strings.HasPrefix(name, "CPU_") {
		return false
	}
	if strings.HasSuffix(name, "_Host") {
		return false
	}
	return true
}

// deviceName returns the base device name for per-device VRAM tracking.
// Strips suffixes like _Mapped, _REPACK so that e.g. "MTL0_Mapped" is
// tracked under "MTL0" alongside "MTL0 KV buffer" and "MTL0 compute buffer".
func deviceName(backendName string) string {
	for _, suffix := range []string{"_Mapped", "_REPACK", "_Private"} {
		if strings.HasSuffix(backendName, suffix) {
			return strings.TrimSuffix(backendName, suffix)
		}
	}
	return backendName
}

func (w *memoryParsingWriter) Write(b []byte) (int, error) {
	if w.runner != nil {
		if len(b) > 0 && w.runner.loadTracking.Load() {
			w.runner.noteLoadActivity(time.Now())
		}

		func() {
			w.runner.memoryMu.Lock()
			defer w.runner.memoryMu.Unlock()
			// Preserve log order across pipe writes and fit/probe contexts.
			const maxLine = 32 * 1024
			for remaining := b; len(remaining) > 0; {
				i := bytes.IndexByte(remaining, '\n')
				if i < 0 {
					if !w.discardingLine && len(w.tail)+len(remaining) <= maxLine {
						w.tail = append(w.tail, remaining...)
					} else {
						w.tail, w.discardingLine = nil, true
					}
					break
				}
				if !w.discardingLine && len(w.tail)+i <= maxLine {
					line := remaining[:i]
					if len(w.tail) > 0 {
						line = append(w.tail, line...)
					}
					w.observeMemoryLineLocked(line)
				}
				if cap(w.tail) > 1024 {
					w.tail = nil
				}
				w.tail, w.discardingLine = w.tail[:0], false
				remaining = remaining[i+1:]
			}
			// No reader can see intermediate totals while memoryMu is held.
			// A pipe write can contain hundreds of mapped expert ranges.
			if w.buffersChanged {
				w.updateRunnerMemoryLocked()
				w.buffersChanged = false
			}
		}()
	}
	return w.inner.Write(b)
}

func (w *memoryParsingWriter) resetContextMemoryLocked() {
	for key, buffer := range w.buffers {
		// A paired draft may already own weights when its target creates
		// the first context. A later replacement must drop both contexts.
		staleDraft := !w.draftLoading && key.draft && !(w.draftPreloaded && key.kind == "model")
		contextBuffer := key.kind == "KV" || key.kind == "RS" || key.kind == "experts" || key.kind == "h_nextn"
		if staleDraft || (contextBuffer && key.draft == w.draftLoading) {
			delete(w.buffers, key)
		} else if key.draft == w.draftLoading && (key.kind == "compute" || key.kind == "output") && !strings.HasPrefix(key.component, "mmproj:") {
			// Keep the last graph estimate if a new context emits no
			// reservation. A replacement can move to another backend.
			buffer.previousContext = true
			w.buffers[key] = buffer
		}
	}
	w.draftContext = memoryContextState{}
	if !w.draftLoading {
		w.targetContext = memoryContextState{}
		w.boundedExpertCache = 0
		if !w.draftPreloaded {
			w.draftWeightLimit = 0
		}
		w.draftPreloaded = false
		w.kvCommitted = nil
	}
	w.buffersChanged = true
}

func (w *memoryParsingWriter) clearDraftMemoryLocked() {
	w.draftPreloaded = false
	for key := range w.buffers {
		if key.draft {
			delete(w.buffers, key)
			w.buffersChanged = true
		}
	}
	w.draftWeightLimit = 0
	w.managedMappings = false
	w.draftContext = memoryContextState{}
}

func (w *memoryParsingWriter) observeMemoryLineLocked(b []byte) {
	// Activity is a separate framed protocol. Only target KV events can
	// update this ledger. The status writer still receives every byte.
	if bytes.HasPrefix(b, []byte("wildllama_activity ")) {
		if bytes.Contains(b, []byte("kv_memory")) || bytes.Contains(b, []byte(`\u`)) {
			w.observeKVCommitmentLocked(b)
		}
		return
	}
	if w.observeProjectorMemoryLocked(b) {
		return
	}
	// One mapping per expert tensor. Process plain native records before
	// scanning for context and draft markers. Decorated lines still go
	// through the full parser below.
	current := w.currentContextLocked()
	if w.managedMappings && !current.hasContextBuffers && w.projectorState != "loading" {
		if size, ok := managedRangeBytes(b); ok {
			if w.buffers == nil {
				w.buffers = make(map[memoryBufferKey]memoryBuffer)
			}
			key := managedWeightKey(w.draftLoading)
			w.buffers[key] = memoryBuffer{bytes: vramAdd(w.buffers[key].bytes, size)}
			w.buffersChanged = true
			return
		}
	}
	// The server logs both embedded and external drafts through the same
	// pipe. Each has its own context, but only the target describes model
	// placement and the device headroom before the first allocation.
	// NemoChonk can load the auxiliary weights first, construct the target
	// context and only then attach the draft context to those same weights.
	if bytes.Contains(b, []byte("MTP: preloading NemoChonk draft weights")) {
		w.clearDraftMemoryLocked()
		w.draftLoading = true
		return
	}
	if w.draftLoading && bytes.Contains(b, []byte("MTP: NemoChonk draft weights ready")) {
		w.draftLoading, w.draftPreloaded = false, true
		w.managedMappings = false
		return
	}
	if bytes.Contains(b, []byte("common_speculative_init_result: reusing draft model ")) {
		w.draftLoading = true
		w.managedMappings = false
		w.draftContext = memoryContextState{}
		return
	}
	if bytes.Contains(b, []byte("common_speculative_init_result: loading draft model ")) ||
		bytes.Contains(b, []byte("common_speculative_init_result: creating MTP draft context ")) {
		// A new external draft may use a different backend, or be replaced
		// by an embedded MTP head with no model buffer of its own.
		w.clearDraftMemoryLocked()
		w.draftLoading = true
		return
	}
	if w.draftLoading && (bytes.Contains(b, []byte("common_speculative_init_result: failed to load draft model,")) ||
		bytes.Contains(b, []byte("failed to load NemoChonk MTP head"))) {
		// The native load returned no model. Drop its partial mappings.
		w.clearDraftMemoryLocked()
		w.draftLoading = false
		return
	}
	if w.draftLoading && (bytes.Contains(b, []byte("speculative decoding context initialized")) ||
		bytes.Contains(b, []byte("llama_server: model loaded")) || bytes.Contains(b, []byte("load_model: loading model "))) {
		w.draftLoading = false
		w.managedMappings = false
		return
	}
	if bytes.Contains(b, []byte("llama_context: constructing llama_context")) {
		w.managedMappings = false
		w.resetContextMemoryLocked()
	}
	// Full, sliding-window and indexer banks all use the same native
	// component and backend. A repeated snapshot only replaces its own bank.
	if bytes.Contains(b, []byte("KV cache")) {
		if _, rest, ok := bytes.Cut(b, []byte("creating ")); ok {
			switch {
			case bytes.HasPrefix(rest, []byte("indexer KV cache")):
				current.kvCacheGroup, current.lastKVBuffer = "indexer", nil
			case bytes.HasPrefix(rest, []byte("non-SWA KV cache")):
				current.kvCacheGroup, current.lastKVBuffer = "", nil
			case bytes.HasPrefix(bytes.TrimLeft(rest, " \t"), []byte("SWA KV cache")):
				current.kvCacheGroup, current.lastKVBuffer = "swa", nil
			}
		}
	}
	// Skip the regular expressions (in particular the general buffer
	// expression) for ordinary inference and cache-hit diagnostics.
	bufferLine := bytes.Contains(b, []byte("buffer size"))
	if !bufferLine && !bytes.Contains(b, []byte("offloaded")) && !bytes.Contains(b, []byte("using device ")) &&
		!bytes.Contains(b, []byte("KV growth:")) && !bytes.Contains(b, []byte("MoE cache size")) &&
		!bytes.Contains(b, []byte("bounded expert cache")) && !bytes.Contains(b, []byte("moe_ram: locked all ")) &&
		!bytes.Contains(b, []byte("host weight budget")) && !bytes.Contains(b, []byte("common_params_fit_impl:")) {
		return
	}
	if match := moeRAMWeightLimitRegex.FindSubmatch(b); match != nil {
		if limit, err := strconv.ParseUint(string(match[1]), 10, 64); err == nil {
			if w.draftLoading {
				w.draftWeightLimit = limit
			} else {
				w.runner.moeRAMWeightLimit = limit
			}
			// Target and draft each emit a buffer per managed GGUF range.
			// A fresh budget replaces only that model's previous ranges.
			w.managedMappings = limit > 0
			delete(w.buffers, managedWeightKey(w.draftLoading))
			w.buffersChanged = true
		}
	}
	if !w.draftLoading {
		if match := deviceFreeRegex.FindSubmatch(b); match != nil {
			devName := string(match[1])
			if mib, err := strconv.ParseUint(string(match[2]), 10, 44); err == nil {
				if w.runner.systemFreeAtLoad == nil {
					w.runner.systemFreeAtLoad = make(map[string]uint64)
				}
				w.runner.systemFreeAtLoad[devName] = mib * 1024 * 1024
			}
		}
		for _, match := range offloadedLayersRegex.FindAllSubmatch(b, -1) {
			loaded, loadedErr := strconv.ParseUint(string(match[1]), 10, 64)
			total, totalErr := strconv.ParseUint(string(match[2]), 10, 64)
			if loadedErr == nil && totalErr == nil && loaded <= total && total > 0 {
				w.runner.gpuLayers = loaded
				w.runner.totalLayers = total
				w.runner.layerPlacementObserved = true
			}
		}
		if match := fitOverflowingLayersRegex.FindSubmatch(b); match != nil {
			assigned, err := strconv.ParseUint(string(match[2]), 10, 31)
			overflowing, overflowErr := strconv.ParseUint(string(match[3]), 10, 31)
			if err == nil && overflowErr == nil && overflowing <= assigned {
				// Fit probes are snapshots, not deltas. Each device can be
				// re-fitted independently, including back to full offload.
				if w.overflowByDevice == nil {
					w.overflowByDevice = make(map[string]int)
				}
				device := string(match[1])
				w.runner.gpuLayerOverflow += int(overflowing) - w.overflowByDevice[device]
				w.overflowByDevice[device] = int(overflowing)
			}
		}
	}
	if match := residentHostWeightsRegex.FindSubmatch(b); match != nil {
		// CPU_Mapped can occur once per managed tensor. The native loader
		// reports the actual locked aggregate once all ranges are ready.
		if size, ok := memoryBytesFromMiB(match[1]); ok && size > 0 {
			w.managedMappings = false
			key := managedWeightKey(w.draftLoading)
			if w.buffers == nil {
				w.buffers = make(map[memoryBufferKey]memoryBuffer)
			}
			w.buffers[key] = memoryBuffer{bytes: size}
			w.buffersChanged = true
		}
	}
	if match := residentExpertCacheRegex.FindSubmatch(b); match != nil {
		if size, ok := memoryBytesFromMiB(match[2]); ok {
			key := memoryBufferKey{component: "impl", backend: string(match[1]), kind: "experts", draft: w.draftLoading}
			if w.buffers == nil {
				w.buffers = make(map[memoryBufferKey]memoryBuffer)
			}
			w.buffers[key] = memoryBuffer{bytes: size}
			w.buffersChanged = true
		}
	}
	if bufferLine {
		// The expression is anchored to a line boundary and Write has
		// already framed a single line.
		if match := bufferSizeRegex.FindSubmatch(b); match != nil {
			if size, ok := memoryBytesFromMiB(match[4]); ok {
				kind := string(match[3])
				projector := w.projectorState == "loading" || w.projectorState != "" && string(match[1]) == "reserve_compute_meta"
				if kind == "model" && current.hasContextBuffers && !projector {
					// The final model load also replaces fit/probe buffers when
					// an older payload omits the context construction line. A
					// refit can drop a backend entirely; it won't log a zero
					// to overwrite that backend's previous weight allocation.
					w.resetContextMemoryLocked()
					for key := range w.buffers {
						if key.kind == "model" && key.draft == w.draftLoading && key.component == string(match[1]) {
							delete(w.buffers, key)
						}
					}
				}
				group := ""
				if !projector && kind != "model" {
					// Recurrent models can have RS without KV. Whole-prompt
					// models may only log output or compute workspace.
					current.hasContextBuffers = true
					w.managedMappings = false
				}
				if kind == "KV" {
					group = current.kvCacheGroup
				}
				if w.buffers == nil {
					w.buffers = make(map[memoryBufferKey]memoryBuffer)
				}
				key := memoryBufferKey{
					component:  string(match[1]),
					backend:    string(match[2]),
					kind:       kind,
					cacheGroup: group,
					draft:      w.draftLoading && !projector,
				}
				if projector {
					key.component = "mmproj:" + key.component
				} else if kind == "compute" || kind == "output" {
					for old, buffer := range w.buffers {
						if buffer.previousContext && old.kind == kind && old.component == key.component && old.draft == key.draft {
							delete(w.buffers, old)
						}
					}
				}
				if w.managedMappings && key == managedWeightKey(w.draftLoading) {
					size = vramAdd(w.buffers[key].bytes, size)
				}
				w.buffers[key] = memoryBuffer{bytes: size}
				if kind == "KV" && !projector {
					current.lastKVBuffer = &key
				}
				w.buffersChanged = true
			}
		}
	}
	if match := kvGrowthCapacityRegex.FindSubmatch(b); match != nil && current.lastKVBuffer != nil {
		if size, ok := memoryBytesFromMiB(match[1]); ok {
			buffer := w.buffers[*current.lastKVBuffer]
			buffer.capacityBytes, buffer.growing = size, true
			w.buffers[*current.lastKVBuffer] = buffer
			w.buffersChanged = true
		}
	}
	if match := boundedExpertCacheRegex.FindSubmatch(b); !w.draftLoading && match != nil {
		if size, ok := memoryBytesFromMiB(match[1]); ok {
			// Auto sizing replaces the initial bank. Keep it separate from
			// the scheduler's compute buffers, which remain live as well.
			w.boundedExpertCache = size
			w.buffersChanged = true
		}
	}
}

func managedWeightKey(draft bool) memoryBufferKey {
	return memoryBufferKey{component: "load_tensors", backend: "CPU_Mapped", kind: "model", draft: draft}
}

func (w *memoryParsingWriter) updateRunnerMemoryLocked() {
	var total, gpu, modelFileBacked, cpuMappedModel, auxiliaryHost uint64
	hostExperts := w.boundedExpertCache > 0
	w.totals = bufferTotals{streaming: hostExperts}
	w.totals.gpu.WeightsBytes = w.boundedExpertCache
	byDevice := w.runner.vramByDevice
	if byDevice == nil {
		byDevice = make(map[string]uint64)
	} else {
		clear(byDevice)
	}

	for key, buffer := range w.buffers {
		onGPU := isGPUBuffer(key.backend)
		w.totals.add(key, buffer, onGPU)
		if w.draftWeightLimit > 0 && key == managedWeightKey(true) {
			// MemorySize caps target weights separately. Keep the original
			// mapped span in w.buffers for runtime diagnostics.
			buffer.bytes = min(buffer.bytes, w.draftWeightLimit)
		}
		total = vramAdd(total, buffer.bytes)
		if key.draft || strings.HasPrefix(key.component, "mmproj:") {
			// A separate file cannot overlap the target's mapped span or
			// consume its locked weight budget.
			if !onGPU && key.kind != "KV" && key.kind != "RS" {
				auxiliaryHost = vramAdd(auxiliaryHost, buffer.bytes)
			}
		} else if key.kind == "experts" {
			hostExperts = true
		} else if key.kind == "model" {
			// CPU expert overrides act independently of text layer placement.
			// Without an expert cache there is no streaming log to identify them.
			if w.hostExpertOverride && !onGPU && buffer.bytes > 0 {
				hostExperts = true
			}
			mmapBacked := strings.HasSuffix(key.backend, "_Mapped")
			// Device copies and mmap views mirror the on-disk weights, so their
			// spans can overlap and double-count on partial offload. Repacked or
			// host-pinned CPU copies (e.g. CPU_REPACK) are separate real
			// allocations that never overlap the file, so keep them out of the base.
			if onGPU || mmapBacked {
				modelFileBacked = vramAdd(modelFileBacked, buffer.bytes)
			}
			if !onGPU && mmapBacked {
				cpuMappedModel = vramAdd(cpuMappedModel, buffer.bytes)
			}
		}
		if onGPU {
			gpu = vramAdd(gpu, buffer.bytes)
			name := deviceName(key.backend)
			byDevice[name] = vramAdd(byDevice[name], buffer.bytes)
		}
	}

	total = vramAdd(total, w.boundedExpertCache)
	gpu = vramAdd(gpu, w.boundedExpertCache)
	if w.boundedExpertCache > 0 && len(w.runner.gpus) == 1 {
		name := w.runner.gpus[0].Name
		byDevice[name] = vramAdd(byDevice[name], w.boundedExpertCache)
	} else if w.boundedExpertCache > 0 && len(byDevice) == 1 {
		// Bounded streaming is single-device. Without a unique device, do
		// not invent a distribution for this older aggregate log format.
		for name := range byDevice {
			byDevice[name] = vramAdd(byDevice[name], w.boundedExpertCache)
		}
	}

	w.runner.memTotal = total
	w.runner.memGPU = gpu
	w.runner.memModelFileBacked = modelFileBacked
	w.runner.memCPUMappedModel = cpuMappedModel
	w.runner.memAuxiliaryHost = auxiliaryHost
	w.runner.memHostExperts = hostExperts
	w.runner.vramByDevice = byDevice
}

// VRAMByGPU returns the VRAM used by this runner on the specified device.
// A single device uses observed native CUDA allocations, including graph pools.
// Otherwise per-device buffer log accounting is retained: an aggregate native
// snapshot cannot safely be distributed among multiple GPUs.
func (s *llamaServerRunner) VRAMByGPU(id ml.DeviceID) uint64 {
	s.memoryMu.RLock()
	defer s.memoryMu.RUnlock()
	managed, observed := s.status.managedVRAM()

	for i, gpu := range s.gpus {
		if gpu.DeviceID == id {
			return s.deviceBytesLocked(s.logDeviceName(i), managed, observed)
		}
	}
	return 0
}
