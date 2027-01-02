package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
)

var ErrLoadRequiredFull = errors.New("unable to load full model on GPU")

type filteredEnv []string

func (e filteredEnv) LogValue() slog.Value {
	var attrs []slog.Attr
	for _, env := range e {
		if key, value, ok := strings.Cut(env, "="); ok {
			if filteredEnvLogKey(key) {
				attrs = append(attrs, slog.String(key, filteredEnvLogValue(key, value)))
			}
		}
	}
	return slog.GroupValue(attrs...)
}

func filteredEnvLogKey(key string) bool {
	return strings.HasPrefix(key, "CUDA_") ||
		strings.HasPrefix(key, "ROCR_") ||
		strings.HasPrefix(key, "ROCM_") ||
		strings.HasPrefix(key, "HIP_") ||
		strings.HasPrefix(key, "HSA_") ||
		strings.HasPrefix(key, "GGML_") ||
		slices.Contains([]string{
			"PATH",
			"LD_LIBRARY_PATH",
			"DYLD_LIBRARY_PATH",
		}, key)
}

func filteredEnvLogValue(key, value string) string {
	for _, token := range []string{"API", "KEY", "TOKEN", "SECRET", "PASSWORD", "PASS", "CREDENTIAL", "AUTH"} {
		if strings.Contains(strings.ToUpper(key), token) {
			return "[redacted]"
		}
	}
	return value
}

type LlamaServer interface {
	ModelPath() string
	Load(ctx context.Context, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) ([]ml.DeviceID, error)
	Ping(ctx context.Context) error
	WaitUntilRunning(ctx context.Context) error
	Completion(ctx context.Context, req CompletionRequest, fn func(CompletionResponse)) error
	Chat(ctx context.Context, req ChatRequest, fn func(ChatResponse)) error
	ApplyChatTemplate(ctx context.Context, req ChatRequest) (string, error)
	Embedding(ctx context.Context, input string, media [][]byte) ([]float32, int, error)
	Tokenize(ctx context.Context, content string) ([]int, error)
	Detokenize(ctx context.Context, tokens []int) (string, error)
	Close() error
	MemorySize() (total, vram uint64)
	VRAMByGPU(id ml.DeviceID) uint64
	Pid() int
	GetPort() int
	GetDeviceInfos(ctx context.Context) []ml.DeviceInfo
	HasExited() bool
	ContextLength() int
}

type LlamaServerConfig struct {
	DisableJinja         bool
	ContextShift         bool
	EnableMTP            bool
	ManifestDigest       string
	DraftModelPath       string
	DraftModelShardPaths []string
	DraftRevision        string `json:",omitempty"`
}

type EmbeddingBatchRunner interface {
	EmbeddingBatchLimits() (items, tokens int)
	TokenizeBatch(context.Context, []string) ([][]int, error)
	// Each returned vector is owned by the caller and may be normalized in place.
	EmbeddingBatch(context.Context, []string) ([][]float32, int, error)
}

// IsLlamaCPP reports whether the server is backed by the llama.cpp
// llama-server runner implementation.
func IsLlamaCPP(s LlamaServer) bool {
	_, ok := s.(*llamaServerRunner)
	return ok
}

var storedGGUFHeaders gguf.BlobCache

func storedGGUFBlob(dir, path string) bool {
	return filepath.Dir(path) == dir && manifest.ValidateDigest(filepath.Base(path)) == nil
}

// LoadImportHeader reads one physical file. Profile changes may reference
// the same immutable weights repeatedly, including individual MoE shards.
func LoadImportHeader(path string) (*gguf.Metadata, error) {
	if !storedGGUFBlob(filepath.Join(envconfig.Models(), "blobs"), path) {
		return gguf.ReadFileMetadata(path, 1)
	}
	return storedGGUFHeaders.ReadFileMetadata(path, 1)
}

// LoadModel loads GGUF model metadata from disk. Only immutable local store
// blobs can reuse a validated header. Local imports always read fresh data.
//
// It collects array values for arrays with a size less than or equal to
// maxArraySize. If maxArraySize is 0, the default value of 1024 is used. If
// the maxArraySize is negative, all arrays are collected.
func LoadModel(model string, maxArraySize int, shards ...string) (*gguf.Model, error) {
	dir := filepath.Join(envconfig.Models(), "blobs")
	if !storedGGUFBlob(dir, model) || slices.ContainsFunc(shards, func(p string) bool { return !storedGGUFBlob(dir, p) }) {
		return gguf.ReadModel(model, maxArraySize, shards...)
	}
	return storedGGUFHeaders.ReadModel(model, maxArraySize, shards...)
}

// NewLlamaServer creates a new llama-server runner for the given model.
// All GGUF models are served via the upstream llama-server subprocess.
func NewLlamaServer(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, modelPath string, f *gguf.Model, adapters, projectors []string, opts api.Options, numParallel int, config LlamaServerConfig) (LlamaServer, error) {
	slog.Info("using llama-server for model", "model", modelPath)

	// Verify the requested context size is <= the model training size
	trainCtx := f.KV().ContextLength()
	if opts.NumCtx > 0 && uint64(opts.NumCtx) > trainCtx && trainCtx > 0 {
		if policy, err := api.ResolveGPUExecution(opts); err != nil {
			return nil, err
		} else if policy.Exclusive {
			return nil, fmt.Errorf("gpu_exclusive requested num_ctx=%d above model training context %d; context will not be silently reduced", opts.NumCtx, trainCtx)
		}
		slog.Warn("requested context size too large for model", "num_ctx", opts.NumCtx, "n_ctx_train", trainCtx)
		opts.NumCtx = int(trainCtx)
	}

	kvct := strings.ToLower(envconfig.KvCacheType())
	return NewLlamaServerRunner(gpus, modelPath, f, adapters, projectors, opts, numParallel, kvct, config)
}

// Server status types

type ServerStatus int

const (
	ServerStatusReady ServerStatus = iota
	ServerStatusNoSlotsAvailable
	ServerStatusLaunched
	ServerStatusLoadingModel
	ServerStatusNotResponding
	ServerStatusError
)

func (s ServerStatus) String() string {
	switch s {
	case ServerStatusReady:
		return "llm server ready"
	case ServerStatusNoSlotsAvailable:
		return "llm busy - no slots available"
	case ServerStatusLaunched:
		return "llm server launched"
	case ServerStatusLoadingModel:
		return "llm server loading model"
	case ServerStatusNotResponding:
		return "llm server not responding"
	default:
		return "llm server error"
	}
}

type ServerStatusResponse struct {
	Status   ServerStatus `json:"status"`
	Progress float32      `json:"progress"`
}

// Request/Response types

const (
	// Most token deltas fit in one small buffer; scanners grow for larger frames.
	llamaServerStreamInitialBufferSize = 4 * 1024
	// llamaServerStreamMaxBufferSize bounds a single runner response stream line.
	llamaServerStreamMaxBufferSize = 8 * format.MegaByte
)

type MediaKind string

const (
	MediaKindUnknown MediaKind = ""
	MediaKindImage   MediaKind = "image"
	MediaKindAudio   MediaKind = "audio"
)

type MediaData struct {
	Data []byte `json:"data"`
	ID   int    `json:"id"`
	Kind MediaKind
}

type Message struct {
	Role       string
	Content    string
	Thinking   string
	Media      []MediaData
	ToolCalls  []api.ToolCall
	ToolName   string
	ToolCallID string
}

func MessageFromAPI(msg api.Message) Message {
	media := make([]MediaData, len(msg.Images))
	for i, data := range msg.Images {
		media[i] = NewMediaData(i, data)
	}

	return Message{
		Role:       msg.Role,
		Content:    msg.Content,
		Thinking:   msg.Thinking,
		Media:      media,
		ToolCalls:  msg.ToolCalls,
		ToolName:   msg.ToolName,
		ToolCallID: msg.ToolCallID,
	}
}

type CompletionRequest struct {
	Prompt  string
	Format  json.RawMessage
	Media   []MediaData
	Options *api.Options
	// PreparedPrompt belongs to a single, text-only history sizing pass.
	PreparedPrompt *PreparedCompletionPrompt

	Shift           bool
	Truncate        bool
	PreservedTokens []string // parser tokens to render as text; ignored by non-llama-server runners
	ToolCallTag     string   // raw generic tool parser tag, if any
	LeadingBOS      string   // textual BOS emitted by Go rendering, if any
	// ThinkingClose holds the strings any of which ends the thinking the
	// response begins with, which Format leaves free; none when the response
	// starts in content.
	ThinkingClose []string

	// Logprobs specifies whether to include log probabilities in the response
	Logprobs bool

	// TopLogprobs specifies the number of most likely alternative tokens to return (0-20)
	TopLogprobs int
}

type ChatRequest struct {
	CheckpointSession string // private local session ownership, never serialized to the native model
	Messages          []api.Message
	Tools             api.Tools
	Format            json.RawMessage
	Options           *api.Options
	Think             *api.ThinkValue
	Shift             bool

	// Native preparation key for callers using the count-and-key API.
	PreparedChat string

	mediaReuse *nativeMediaReuse

	Logprobs    bool
	TopLogprobs int
}

// PreparedChat sends the immutable request accepted during native template sizing.
type PreparedChat func(context.Context, func(ChatResponse)) error

type ChatResponse struct {
	SpeculativeDraftTokens    *int                    `json:"speculative_draft_tokens,omitempty"`
	SpeculativeAcceptedTokens *int                    `json:"speculative_accepted_tokens,omitempty"`
	PromptProgress            *api.PromptProgress     `json:"prompt_progress,omitempty"`
	GenerationProgress        *api.GenerationProgress `json:"generation_progress,omitempty"`
	GPUFirst                  json.RawMessage         `json:"gpu_first,omitempty"`
	Message                   api.Message             `json:"message"`
	DoneReason                DoneReason              `json:"done_reason"`
	ToolCallsTruncated        bool                    `json:"tool_calls_truncated,omitempty"`
	Done                      bool                    `json:"done"`
	PromptEvalCount           int                     `json:"prompt_eval_count"`
	PromptEvalCachedCount     *int                    `json:"prompt_eval_cached_count,omitempty"`
	PromptCacheReuse          *api.PromptCacheReuse   `json:"prompt_cache_reuse,omitempty"`
	PromptEvalDuration        time.Duration           `json:"prompt_eval_duration"`
	EvalCount                 int                     `json:"eval_count"`
	EvalDuration              time.Duration           `json:"eval_duration"`
	Logprobs                  []Logprob               `json:"logprobs,omitempty"`
}

// DoneReason represents the reason why a completion response is done
type DoneReason int

const (
	DoneReasonStop DoneReason = iota
	DoneReasonLength
	DoneReasonConnectionClosed
)

func (d DoneReason) String() string {
	switch d {
	case DoneReasonLength:
		return "length"
	case DoneReasonStop:
		return "stop"
	default:
		return ""
	}
}

// TokenLogprob represents log probability information for a single token alternative.
type TokenLogprob struct {
	Bytes   []int   `json:"bytes,omitempty"`
	Token   string  `json:"token"`
	Logprob float64 `json:"logprob"`
}

// Logprob contains log probability information for a generated token.
type Logprob struct {
	TokenLogprob
	TopLogprobs []TokenLogprob `json:"top_logprobs,omitempty"`
}

type CompletionResponse struct {
	SpeculativeDraftTokens    *int                  `json:"speculative_draft_tokens,omitempty"`
	SpeculativeAcceptedTokens *int                  `json:"speculative_accepted_tokens,omitempty"`
	PromptProgress            *api.PromptProgress   `json:"prompt_progress,omitempty"`
	GPUFirst                  json.RawMessage       `json:"gpu_first,omitempty"`
	Content                   string                `json:"content"`
	DoneReason                DoneReason            `json:"done_reason"`
	Done                      bool                  `json:"done"`
	PromptEvalCount           int                   `json:"prompt_eval_count"`
	PromptEvalCachedCount     *int                  `json:"prompt_eval_cached_count,omitempty"`
	PromptCacheReuse          *api.PromptCacheReuse `json:"prompt_cache_reuse,omitempty"`
	PromptEvalDuration        time.Duration         `json:"prompt_eval_duration"`
	EvalCount                 int                   `json:"eval_count"`
	EvalDuration              time.Duration         `json:"eval_duration"`

	// Logprobs contains log probability information if requested
	Logprobs []Logprob `json:"logprobs,omitempty"`
}
