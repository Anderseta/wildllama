package mlxrunner

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/internal/runnerport"
	"github.com/ollama/ollama/internal/streamio"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlx"
	"github.com/ollama/ollama/types/model"
)

// Client wraps an MLX runner subprocess to implement llm.LlamaServer for LLM models.
type Client struct {
	port                int
	modelName           string
	contextLength       atomic.Int64
	softContextLength   int // recommended limit to avoid poor performance
	tensorBytes         uint64
	cpuOnly             bool
	selectedGPU         atomic.Pointer[ml.DeviceID]
	memory              atomic.Pointer[mlxMemoryUsage]
	nextMemoryPoll      atomic.Int64
	embeddingDimensions atomic.Value // []int
	done                chan struct{}
	doneErr             error // valid after done is closed
	client              *http.Client
	status              *llm.StatusWriter
	mu                  sync.Mutex
	cmd                 *exec.Cmd
	closed              bool
	lifetime            context.Context
	stop                context.CancelFunc
}

var ErrRuntimeUnavailable = errors.New("MLX runtime is not available")

// NewClient prepares a new MLX runner client for LLM models.
// The subprocess is not started until Load() is called.
func NewClient(modelName string, softContextLength int) (*Client, error) {
	return NewClientWithRunnerOptions(modelName, api.Runner{NumCtx: softContextLength, NumGPU: -1})
}

// NewClientWithRunnerOptions preserves explicit CPU placement when discovery
// also returns an empty device list for automatically placed models.
func NewClientWithRunnerOptions(modelName string, opts api.Runner) (*Client, error) {
	if err := CheckRuntime(); err != nil {
		return nil, err
	}

	c := &Client{
		modelName:         modelName,
		softContextLength: opts.NumCtx,
		cpuOnly:           opts.NumGPU == 0,
		done:              make(chan struct{}),
		client:            runnerHTTPClient,
	}

	modelManifest, err := manifest.ParseNamedManifest(model.ParseName(modelName))
	if err != nil {
		return nil, err
	}
	var tensorBytes int64
	for _, layer := range modelManifest.TensorLayers() {
		tensorBytes += layer.Size
	}
	c.tensorBytes = uint64(tensorBytes)

	return c, nil
}

// CheckRuntime reports whether an MLX dynamic library was loaded successfully.
func CheckRuntime() error {
	if _, err := mlx.LoadedLibraryPath(); err != nil {
		return fmt.Errorf("%w: %v", ErrRuntimeUnavailable, err)
	}
	return nil
}

// WaitUntilRunning waits for the subprocess to be ready.
func (c *Client) WaitUntilRunning(ctx context.Context) error {
	probeCtx, cancel := context.WithTimeout(ctx, envconfig.LoadTimeout())
	defer cancel()
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-c.done:
			if msg := c.lastError(); msg != "" {
				return fmt.Errorf("mlx runner failed: %s (exit: %v)", msg, c.doneErr)
			}
			if c.doneErr == nil {
				return errors.New("mlx runner exited before it was ready")
			}
			return fmt.Errorf("mlx runner exited unexpectedly: %w", c.doneErr)
		case <-probeCtx.Done():
			if err := ctx.Err(); err != nil {
				return err
			}
			if msg := c.lastError(); msg != "" {
				return fmt.Errorf("timeout waiting for mlx runner: %s", msg)
			}
			return errors.New("timeout waiting for mlx runner to start")
		case <-ticker.C:
			if err := c.Ping(probeCtx); err == nil {
				slog.Info("mlx runner is ready", "port", c.GetPort())
				return nil
			}
		}
	}
}

type CompletionRequest struct {
	Prompt      string
	Media       []llm.MediaData
	Format      json.RawMessage
	Options     api.Options
	Logprobs    bool
	TopLogprobs int
}

type CompletionResponse struct {
	Content    string
	Done       bool
	DoneReason int

	PromptEvalCount       int
	PromptEvalCachedCount *int
	PromptEvalDuration    time.Duration
	EvalCount             int
	EvalDuration          time.Duration

	Logprobs []llm.Logprob

	Error *api.StatusError
}

// Close terminates the subprocess.
func (c *Client) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()

	c.closed = true
	if c.stop != nil {
		c.stop()
	}
	if c.cmd != nil && c.cmd.Process != nil {
		slog.Info("stopping mlx runner subprocess", "pid", c.cmd.Process.Pid)
		if err := c.cmd.Process.Kill(); err != nil && !errors.Is(err, os.ErrProcessDone) {
			return fmt.Errorf("stop mlx runner: %w", err)
		}
		<-c.done
		c.cmd = nil
	} else if c.done != nil && !c.HasExited() {
		// Closed before a successful start. Wake readiness waiters too.
		c.doneErr = errClientClosed
		close(c.done)
	}
	return nil
}

// requestGrammar returns the structural tag the runner decodes under: the
// API's format as a json_schema tag, behind the free thinking the response
// begins with when there is any.
func requestGrammar(req llm.CompletionRequest) json.RawMessage {
	schema := req.Format
	switch string(schema) {
	case ``, `null`, `""`:
		return nil
	case `"json"`:
		// The API documents "json" as producing a JSON object.
		schema = json.RawMessage(`{"type":"object"}`)
	}
	format := `{"type":"json_schema","json_schema":` + string(schema) + `}`
	if len(req.ThinkingClose) > 0 {
		excludes := make([]string, len(req.ThinkingClose))
		closings := make([]string, len(req.ThinkingClose))
		for i, closing := range req.ThinkingClose {
			excludes[i] = jsonString(closing)
			closings[i] = `{"type":"const_string","value":` + excludes[i] + `}`
		}
		closing := closings[0]
		if len(closings) > 1 {
			closing = `{"type":"or","elements":[` + strings.Join(closings, ",") + `]}`
		}
		// The tail is optional so EOS stays legal mid-thinking.
		format = `{"type":"sequence","elements":[{"type":"any_text","excludes":[` + strings.Join(excludes, ",") + `]},` +
			`{"type":"optional","content":{"type":"sequence","elements":[` + closing + `,` + format + `]}}]}`
	}
	return json.RawMessage(`{"type":"structural_tag","format":` + format + `}`)
}

// jsonString quotes s without escaping the HTML characters tags carry.
func jsonString(s string) string {
	var b strings.Builder
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(s)
	return strings.TrimSuffix(b.String(), "\n")
}

// Completion implements llm.LlamaServer.
func (c *Client) Completion(ctx context.Context, req llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
	creq := CompletionRequest{
		Prompt:      req.Prompt,
		Media:       req.Media,
		Format:      requestGrammar(req),
		Logprobs:    req.Logprobs,
		TopLogprobs: req.TopLogprobs,
	}
	if req.Options != nil {
		creq.Options = *req.Options
	}

	body, err := json.Marshal(creq)
	if err != nil {
		return err
	}

	return c.request(ctx, "/v1/completions", "application/json", bytes.NewReader(body), func(ctx context.Context, r io.Reader) error {
		return c.readCompletion(ctx, r, fn)
	})
}

func (c *Client) readCompletion(ctx context.Context, r io.Reader, fn func(llm.CompletionResponse)) error {
	scanner := streamio.NewLineScanner(r, 4096, 8*format.MegaByte)
	for scanner.Scan() {
		if err := ctx.Err(); err != nil {
			return err
		}
		frame := bytes.TrimSpace(scanner.Bytes())
		if len(frame) == 0 {
			continue
		}
		if frame[0] != '{' {
			return errors.New("expected a JSON object in MLX completion stream")
		}
		var raw CompletionResponse
		if err := json.Unmarshal(frame, &raw); err != nil {
			return fmt.Errorf("invalid MLX completion frame: %w", err)
		}

		if raw.Error != nil {
			return *raw.Error
		}

		cresp := llm.CompletionResponse{
			Content:               raw.Content,
			Done:                  raw.Done,
			DoneReason:            llm.DoneReason(raw.DoneReason),
			PromptEvalCount:       raw.PromptEvalCount,
			PromptEvalCachedCount: raw.PromptEvalCachedCount,
			PromptEvalDuration:    raw.PromptEvalDuration,
			EvalCount:             raw.EvalCount,
			EvalDuration:          raw.EvalDuration,
			Logprobs:              raw.Logprobs,
		}

		fn(cresp)
		if cresp.Done {
			return nil
		}
	}

	if err := scanner.Err(); err != nil {
		return c.transportError(ctx, err)
	}
	return c.transportError(ctx, fmt.Errorf("MLX completion ended before its final frame: %w", io.ErrUnexpectedEOF))
}

func (c *Client) transportError(ctx context.Context, err error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if msg := c.lastError(); msg != "" {
		return fmt.Errorf("mlx runner failed: %s: %w", msg, err)
	}
	return err
}

func (c *Client) Chat(ctx context.Context, req llm.ChatRequest, fn func(llm.ChatResponse)) error {
	return errors.New("MLX runner does not support native llama-server chat")
}

func (c *Client) ApplyChatTemplate(ctx context.Context, req llm.ChatRequest) (string, error) {
	return "", errors.New("MLX runner does not support native llama-server chat templates")
}

func (c *Client) ContextLength() int {
	return int(c.contextLength.Load())
}

func (c *Client) reportedContextLength(modelContextLength int) int {
	if c.softContextLength > 0 && (modelContextLength == 0 || c.softContextLength < modelContextLength) {
		return c.softContextLength
	}
	return modelContextLength
}

// Detokenize implements llm.LlamaServer.
func (c *Client) Detokenize(ctx context.Context, tokens []int) (string, error) {
	ids32 := make([]int32, len(tokens))
	for i, t := range tokens {
		if t < math.MinInt32 || t > math.MaxInt32 {
			return "", fmt.Errorf("token at position %d exceeds signed 32-bit range", i)
		}
		ids32[i] = int32(t)
	}
	var buf bytes.Buffer
	if err := json.NewEncoder(&buf).Encode(ids32); err != nil {
		return "", err
	}
	var text string
	err := mlxReply(ctx, c, "/v1/detokenize", "application/json", &buf, 256<<20, &text)
	return text, err
}

func (c *Client) Embedding(ctx context.Context, input string, media [][]byte) ([]float32, int, error) {
	wire := embedWireRequest{Content: input}
	for _, blob := range media {
		wire.Media = append(wire.Media, base64.StdEncoding.EncodeToString(blob))
	}

	var buf bytes.Buffer
	if err := json.NewEncoder(&buf).Encode(wire); err != nil {
		return nil, 0, err
	}
	var er embedWireResponse
	if err := mlxReply(ctx, c, "/v1/embeddings", "application/json", &buf, 64<<20, &er); err != nil {
		return nil, 0, err
	}
	if len(er.Embedding) == 0 || er.PromptEvalCount < 0 {
		return nil, 0, errors.New("invalid MLX embedding response")
	}
	return er.Embedding, er.PromptEvalCount, nil
}

// GetDeviceInfos implements llm.LlamaServer.
func (c *Client) GetDeviceInfos(ctx context.Context) []ml.DeviceInfo {
	return nil
}

// GetPort implements llm.LlamaServer.
func (c *Client) GetPort() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.HasExited() {
		return 0
	}
	return c.port
}

// HasExited implements llm.LlamaServer.
func (c *Client) HasExited() bool {
	select {
	case <-c.done:
		return true
	default:
		return false
	}
}

// MLX runs on local device zero. A single CUDA device can be made device
// zero by filtering the child, whereas Metal has no equivalent filter.
func selectMLXGPU(goos string, gpus []ml.DeviceInfo, system ml.SystemInfo, size uint64, requireFull bool) (*ml.DeviceInfo, error) {
	reserve := envconfig.GpuOverhead()
	var found bool
	var mostFree, mostAvailable uint64
	for _, gpu := range gpus {
		switch {
		case goos == "darwin" && gpu.Library == "Metal":
			if physical := gpu.FilterID; physical != "" && physical != "0" {
				continue
			}
			if index, err := strconv.Atoi(gpu.ID); gpu.FilterID == "" && err == nil && index != 0 {
				continue
			}
		case goos != "darwin" && gpu.Library == "CUDA" && gpu.ID != "":
			// Older discovery records only carried a post-filter ordinal.
			if index, err := strconv.Atoi(gpu.ID); gpu.FilterID == "" && err == nil {
				if visible, set := os.LookupEnv("CUDA_VISIBLE_DEVICES"); set {
					devices := strings.Split(visible, ",")
					if index < 0 || index >= len(devices) {
						continue
					}
					gpu.FilterID = strings.TrimSpace(devices[index])
					if gpu.FilterID == "" || gpu.FilterID == "-1" {
						continue
					}
				}
			}
		default:
			continue
		}
		free := gpu.FreeMemory
		if requireFull && gpu.Integrated && system.HasMemoryInfo() {
			free = min(free, system.FreeMemory)
		}
		available := gpu.FreeAfterReserve(free, reserve)
		if size <= available {
			return &gpu, nil
		}
		if !found || available > mostAvailable {
			mostFree, mostAvailable = free, available
		}
		found = true
	}
	if found {
		if requireFull {
			return nil, llm.ErrLoadRequiredFull
		}
		return nil, fmt.Errorf("model requires %s but only %s are available (after %s reserved)", format.HumanBytes2(size), format.HumanBytes2(mostAvailable), format.HumanBytes2(mostFree-mostAvailable))
	}
	return nil, nil
}

// Load checks whether the model fits in GPU memory and starts the subprocess.
func (c *Client) Load(ctx context.Context, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) ([]ml.DeviceID, error) {
	var gpu *ml.DeviceInfo
	var err error
	if !c.cpuOnly {
		gpu, err = selectMLXGPU(runtime.GOOS, gpus, systemInfo, c.tensorBytes, requireFull)
		if err != nil {
			return nil, err
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	reservation, err := runnerport.Reserve()
	if err != nil {
		return nil, err
	}
	started := false
	defer func() {
		if !started {
			reservation.Release()
		}
	}()
	port := reservation.Number()

	// Get the current executable path
	exe, err := os.Executable()
	if err != nil {
		return nil, fmt.Errorf("unable to lookup executable path: %w", err)
	}
	if eval, err := filepath.EvalSymlinks(exe); err == nil {
		exe = eval
	}

	// Spawn subprocess: ollama runner --model <name> --port <port>
	cmd := exec.Command(exe, "runner", "--model", c.modelName, "--port", strconv.Itoa(port))
	cmd.Env = os.Environ()
	if c.cpuOnly {
		cmd.Args = append(cmd.Args, "--cpu")
	} else if gpu != nil {
		for key, value := range ml.GetDevicesEnv([]ml.DeviceInfo{*gpu}) {
			setEnv(cmd, key, value)
		}
	}
	loadedLibraryPath, err := mlx.LoadedLibraryPath()
	if err != nil {
		return nil, fmt.Errorf("unable to determine loaded MLX library path: %w", err)
	}

	// Keep Metal weights resident between requests until MLX fixes idle eviction.
	if runtime.GOOS == "darwin" {
		if _, ok := os.LookupEnv("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS"); !ok {
			setEnv(cmd, "MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "1000")
		}
	}

	// Set library path environment variable for MLX libraries
	// Linux: LD_LIBRARY_PATH, Windows: PATH
	var libPathEnvVar string
	switch runtime.GOOS {
	case "linux":
		libPathEnvVar = "LD_LIBRARY_PATH"
	case "windows":
		libPathEnvVar = "PATH"
	}

	if libPathEnvVar != "" {
		libraryPaths := mlx.LibraryPathsForLoadedLibrary(loadedLibraryPath)
		pathEnvVal := libraryPathEnv(libraryPaths, os.Getenv(libPathEnvVar))

		found := false
		for i := range cmd.Env {
			envName := cmd.Env[i]
			if runtime.GOOS == "windows" {
				envName = strings.ToUpper(envName)
			}
			if strings.HasPrefix(envName, libPathEnvVar+"=") {
				cmd.Env[i] = libPathEnvVar + "=" + pathEnvVal
				found = true
				break
			}
		}
		if !found {
			cmd.Env = append(cmd.Env, libPathEnvVar+"="+pathEnvVal)
		}
		slog.Debug("mlx subprocess library path", libPathEnvVar, pathEnvVal)
	}

	// Point MLX's JIT compiler at our bundled CUDA runtime headers.
	// MLX resolves headers via $CUDA_PATH/include/*.h (and checks CUDA_HOME first).
	// Always use bundled headers to avoid version mismatches with any
	// system-installed CUDA toolkit.
	if cudaPath, ok := mlx.CUDAToolkitDirForLoadedLibrary(loadedLibraryPath); ok {
		setEnv(cmd, "CUDA_PATH", cudaPath)
		setEnv(cmd, "CUDA_HOME", cudaPath)
		slog.Debug("mlx subprocess CUDA headers", "CUDA_PATH", cudaPath)
	}

	status := llm.NewStatusWriter(os.Stderr)
	// os/exec serializes Write calls when shared, which keeps the status writer
	// from seeing concurrent stdout/stderr fragments.
	cmd.Stdout = status
	cmd.Stderr = status
	cmd.WaitDelay = 2 * time.Second
	cmd.SysProcAttr = llm.LlamaServerSysProcAttr

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.HasExited() {
		return nil, errClientClosed
	}
	if c.cmd != nil {
		return nil, errors.New("mlx runner client is already started")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}

	slog.Info("starting mlx runner subprocess", "model", c.modelName, "port", port)
	if err := reservation.Start(cmd); err != nil {
		return nil, fmt.Errorf("failed to start mlx runner: %w", err)
	}
	if err := llm.AddRunnerToJob(cmd.Process.Pid); err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return nil, fmt.Errorf("assign mlx runner to runner job: %w", err)
	}
	c.cmd, c.status, c.port = cmd, status, port
	started = true
	c.lifetimeLocked()
	stop := c.stop
	// Reap the process before releasing the port for another launch.
	go func() {
		c.doneErr = cmd.Wait()
		stop()
		reservation.Release()
		close(c.done)
	}()

	if gpu != nil {
		c.selectedGPU.Store(&gpu.DeviceID)
		return []ml.DeviceID{gpu.DeviceID}, nil
	}
	return nil, nil
}

// ModelPath implements llm.LlamaServer.
func (c *Client) ModelPath() string {
	return c.modelName
}

// Pid implements llm.LlamaServer.
func (c *Client) Pid() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.cmd != nil && c.cmd.Process != nil {
		return c.cmd.Process.Pid
	}
	return -1
}

type statusResponse struct {
	Status        int
	Progress      int
	ContextLength int
	Memory        uint64
	Device        string `json:",omitempty"`

	// EmbeddingDimensions lists the model's trained matryoshka truncation
	// sizes, when it declares any.
	EmbeddingDimensions []int
}

// EmbeddingDimensions returns the runner's declared matryoshka set, cached
// from the last successful status response. Empty when the runner doesn't
// advertise one.
func (c *Client) EmbeddingDimensions() []int {
	if v := c.embeddingDimensions.Load(); v != nil {
		return slices.Clone(v.([]int))
	}
	return nil
}

// Ping implements llm.LlamaServer.
func (c *Client) Ping(ctx context.Context) error {
	var status struct {
		statusResponse
		Status *int
		Error  *json.RawMessage
	}
	if err := mlxReply(ctx, c, "/v1/status", "", nil, 64<<10, &status); err != nil {
		return err
	}
	if status.Error != nil || status.Status == nil || *status.Status != 0 || status.Progress != 0 && status.Progress != 100 || status.ContextLength < 0 {
		return errors.New("mlx runner is not ready")
	}
	for _, n := range status.EmbeddingDimensions {
		if n <= 0 {
			return errors.New("invalid MLX embedding dimensions")
		}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.HasExited() {
		return errClientClosed
	}
	c.contextLength.Store(int64(c.reportedContextLength(status.ContextLength)))
	usage := mlxMemoryUsage{total: status.Memory, vram: status.Memory}
	if usage.total == 0 {
		// The first status reply can precede the allocator's first refresh.
		// Retain the last usable estimate while memory reporting warms up.
		usage.total = c.tensorBytes
		if prev := c.memory.Load(); prev != nil && prev.total != 0 {
			usage.total = prev.total
		}
		usage.vram = usage.total
	}
	if c.cpuOnly || status.Device == "cpu" {
		usage.vram = 0
	}
	c.memory.Store(&usage)
	c.nextMemoryPoll.Store(time.Now().Add(time.Second).UnixNano())
	c.embeddingDimensions.Store(status.EmbeddingDimensions)

	return nil
}

// Tokenize implements llm.LlamaServer.
func (c *Client) Tokenize(ctx context.Context, content string) ([]int, error) {
	var tokens []int
	err := mlxReply(ctx, c, "/v1/tokenize", "text/plain", strings.NewReader(content), 256<<20, &tokens)
	return tokens, err
}

type mlxMemoryUsage struct {
	total, vram uint64
}

func (c *Client) currentMemory() mlxMemoryUsage {
	if c.HasExited() {
		return mlxMemoryUsage{}
	}
	next := c.nextMemoryPoll.Load()
	if now := time.Now(); now.UnixNano() >= next && c.GetPort() != 0 && c.nextMemoryPoll.CompareAndSwap(next, now.Add(time.Second).UnixNano()) {
		ctx, cancel := context.WithTimeout(context.Background(), time.Second)
		_ = c.Ping(ctx)
		cancel()
	}
	if c.HasExited() {
		return mlxMemoryUsage{}
	}
	if usage := c.memory.Load(); usage != nil {
		return *usage
	}
	if c.cpuOnly {
		return mlxMemoryUsage{total: c.tensorBytes}
	}
	return mlxMemoryUsage{total: c.tensorBytes, vram: c.tensorBytes}
}

// MemorySize implements llm.LlamaServer.
func (c *Client) MemorySize() (total, vram uint64) {
	mem := c.currentMemory()
	return mem.total, mem.vram
}

// VRAMByGPU implements llm.LlamaServer.
func (c *Client) VRAMByGPU(id ml.DeviceID) uint64 {
	if gpu := c.selectedGPU.Load(); gpu != nil && *gpu == id {
		return c.currentMemory().vram
	}
	return 0
}

var _ llm.LlamaServer = (*Client)(nil)

// setEnv sets or replaces an environment variable in cmd.Env.
func setEnv(cmd *exec.Cmd, key, value string) {
	entry := key + "=" + value
	prefix := strings.ToUpper(key + "=")
	for i, e := range cmd.Env {
		if strings.HasPrefix(strings.ToUpper(e), prefix) {
			cmd.Env[i] = entry
			return
		}
	}
	cmd.Env = append(cmd.Env, entry)
}

func libraryPathEnv(preferred []string, existing string) string {
	var paths []string
	seen := map[string]bool{}
	add := func(path string) {
		if path == "" {
			return
		}
		path = filepath.Clean(path)
		key := path
		if runtime.GOOS == "windows" {
			key = strings.ToUpper(key)
		}
		if !seen[key] {
			seen[key] = true
			paths = append(paths, path)
		}
	}

	for _, path := range preferred {
		add(path)
	}
	for _, path := range filepath.SplitList(existing) {
		add(path)
	}

	return strings.Join(paths, string(filepath.ListSeparator))
}
