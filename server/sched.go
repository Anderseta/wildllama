package server

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"maps"
	"math"
	"os"
	"runtime"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/mlxrunner"
	"github.com/ollama/ollama/types/model"
)

type LlmRequest struct {
	assigned        *runnerRef      // immutable once the request acquires a reference
	ctx             context.Context //nolint:containedctx
	model           *Model
	modelKey        string             // set once at admission, before publishing the request
	capabilities    []model.Capability // selected template, scoped to this request
	loopAdapter     os.FileInfo
	opts            api.Options
	sessionDuration *api.Duration
	successCh       chan *runnerRef
	errCh           chan error
	sampledRunners  int // resident count used for this additional model's memory sample
	queuedAt        time.Time
	queueOwned      atomic.Bool
	background      bool
	expireOnReady   *atomic.Bool // shared across startup stages and any retries of this request

	// oomRetryAttempted is set after a llama-server load crash triggers an
	// evict-all-and-retry. Prevents infinite retry on persistent load failures.
	oomRetryAttempted bool

	// numCtxAuto is true when NumCtx came from Ollama's automatic VRAM-tier
	// default rather than explicit request, model, or environment config.
	numCtxAuto bool

	// numBatchAuto is true when NumBatch came from Ollama's default options
	// rather than an explicit request or model option.
	numBatchAuto bool

	// useMMapAuto is true when UseMMap was derived by the scheduler rather than
	// explicitly requested.
	useMMapAuto bool

	// contextShift is a llama-server launch attribute resolved from the
	// request-level shift option before scheduling.
	contextShift bool
	disableJinja bool
	shift        *bool
}

type Scheduler struct {
	lifetime       context.Context //nolint:containedctx // tied to scheduler shutdown, independent of HTTP requests
	stopping       <-chan struct{}
	admissionMu    sync.Mutex         // serializes enqueue with the final queue drain
	pendingWindow  *pendingModelQueue // available to admission only while the consumer is busy
	pendingReqCh   chan *LlmRequest
	finishedReqCh  chan *LlmRequest
	expiredCh      chan *runnerRef
	unloadedCh     chan any
	idleChanged    chan struct{} // coalesced wakeup for the single placement loop
	pendingOwned   atomic.Int64
	pendingBacklog atomic.Int64
	pendingReload  atomic.Pointer[runnerRef] // only the pending loop can require an exact replacement

	// Shutdown must not close a backend while Load is restarting its process
	// or cleaning up split weights. Never held by the resident request path.
	loadMu sync.Mutex
	// loadedMu protects loaded and activeLoading
	loadedMu sync.Mutex

	// activeLoading is the model that we are currently working on loading,
	// including by evicting one or more other models. We can only load
	// one model at a time but new requests to models that already loaded can
	// happen in parallel
	activeLoading     llm.LlamaServer
	activeActivity    *runnerActivityEntry
	activeStatus      *loadedModel
	loaded            map[string]*runnerRef
	closing           chan struct{} // the completion loop still owns a backend outside the registry
	recovering        *runnerRef    // removed from loaded, still waiting for the driver to release VRAM
	loadedSnapshot    atomic.Pointer[loadedRunnerSnapshot]
	preparingActivity atomic.Pointer[runnerActivityEntry]
	imageGate         atomic.Pointer[imageGPUGate]
	runnerLimit       atomic.Uint64
	imageLoads        atomic.Int32 // construction/cleanup may outlive a cancelled HTTP reader

	loadFn          func(req *LlmRequest, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) bool
	newServerFn     func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *gguf.Model, adapters []string, projectors []string, opts api.Options, numParallel int, config llm.LlamaServerConfig) (llm.LlamaServer, error)
	getGpuFn        func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo
	getSystemInfoFn func() ml.SystemInfo
	waitForRecovery time.Duration
}

func (s *Scheduler) stopped() bool {
	select {
	case <-s.stopping:
		return true
	default:
		return false
	}
}

// A request can outlive scheduler shutdown. Interrupt in-flight backend
// operations on either cancellation, without shortening the HTTP lifetime.
func (s *Scheduler) operationContext(parent context.Context) (context.Context, context.CancelFunc) {
	if s.lifetime == nil || s.lifetime.Done() == nil {
		return parent, func() {}
	}
	ctx, cancel := context.WithCancel(parent)
	stop := context.AfterFunc(s.lifetime, cancel)
	if s.stopped() {
		cancel()
	}
	return ctx, func() {
		stop()
		cancel()
	}
}

// loadedModelsForName returns models still owned by loaded runners. The models
// are read-only after resolution, so callers may use them after releasing
// loadedMu even if a runner unloads in the meantime.
func (s *Scheduler) loadedModelsForName(name model.Name, requestedRunner string) []*Model {
	snapshot := s.loadedSnapshot.Load()
	if snapshot == nil {
		// Support a zero-value Scheduler as well. Initialized schedulers always
		// publish a registry, so live model resolution never takes this lock.
		s.loadedMu.Lock()
		snapshot = &loadedRunnerSnapshot{runners: make([]*runnerRef, 0, len(s.loaded))}
		for _, runner := range s.loaded {
			snapshot.runners = append(snapshot.runners, runner)
		}
		s.loadedMu.Unlock()
	}

	var models []*Model
	for _, runner := range snapshot.runners {
		m := runner.model.Load()
		if m == nil || !model.ParseName(m.Name).EqualFold(name) {
			continue
		}
		if requestedRunner == "" {
			// A single manifest has no alternate runner to select. For a list,
			// an explicit lower-preference runner may differ from the default.
			singleManifest := m.Digest != "" && m.ManifestDigest == m.Digest
			if m.runnerSelection != "" && !singleManifest && !manifest.IsTopRunnerPreference(m.Runner) {
				continue
			}
		} else if m.Runner != requestedRunner && m.runnerSelection != requestedRunner {
			continue
		}
		models = append(models, m.manifestModel())
	}
	return models
}

// Default automatic value for number of models we allow per GPU
// Model will still need to fit in VRAM, but loading many small models
// on a large GPU can cause stalling
var defaultModelsPerGPU = 3

var ErrMaxQueue = errors.New("server busy, please try again.  maximum pending requests exceeded")

func InitScheduler(ctx context.Context) *Scheduler {
	maxQueue := envconfig.MaxQueue()
	sched := &Scheduler{
		lifetime:        ctx,
		stopping:        ctx.Done(),
		pendingReqCh:    make(chan *LlmRequest, maxQueue),
		finishedReqCh:   make(chan *LlmRequest, maxQueue),
		expiredCh:       make(chan *runnerRef, maxQueue),
		unloadedCh:      make(chan any, 1),
		idleChanged:     make(chan struct{}, 1),
		loaded:          make(map[string]*runnerRef),
		newServerFn:     llm.NewLlamaServer,
		getGpuFn:        discover.GPUDevices,
		getSystemInfoFn: discover.GetSystemInfo,
		waitForRecovery: 5 * time.Second,
	}
	sched.loadFn = sched.load
	sched.loadedSnapshot.Store(&loadedRunnerSnapshot{})
	return sched
}

// schedulerModelKey returns the scheduler map key for a model.
// GGUF-backed models use ModelPath; safetensors/image models without a
// ModelPath use the selected manifest digest so distinct child manifests don't
// collide.
func schedulerModelKey(m *Model) string {
	if m == nil {
		return ""
	}
	if m.ModelPath != "" {
		if len(m.ModelShardPaths) > 0 {
			// NUL cannot appear in a file path, so it unambiguously separates shard paths.
			n := len(m.ModelPath) + len(m.ModelShardPaths)
			for _, path := range m.ModelShardPaths {
				n += len(path)
			}
			var key strings.Builder
			key.Grow(n)
			key.WriteString(m.ModelPath)
			for _, path := range m.ModelShardPaths {
				key.WriteByte(0)
				key.WriteString(path)
			}
			return key.String()
		}
		return m.ModelPath
	}
	if m.ManifestDigest != "" {
		return "manifest:" + m.ManifestDigest
	}
	if m.Digest != "" {
		return "digest:" + m.Digest
	}
	if m.Name != "" {
		return "name:" + m.Name
	}
	if m.ShortName != "" {
		return "short:" + m.ShortName
	}
	return ""
}

// Model identity is fixed while queued, even when placement retries adjust
// launch options. Keep directly constructed requests usable without admission.
func (req *LlmRequest) routingKey() string {
	if req.modelKey != "" {
		return req.modelKey
	}
	return schedulerModelKey(req.model)
}

func resolveContextShift(shift *bool, m *Model) bool {
	if m != nil && (len(m.ProjectorPaths) != 0 || m.inlineProjector() != "") {
		return false
	}
	if shift != nil {
		return *shift
	}

	return supportsContextShift(m)
}

// A capable runner can enforce a smaller generation budget for a no-shift request.
func launchContextShift(shift *bool, m *Model) bool {
	return resolveContextShift(nil, m) || resolveContextShift(shift, m)
}

func supportsContextShift(m *Model) bool {
	if m == nil {
		return true
	}

	if m.hasFamily("deepseek2") {
		return false
	}

	return true
}

// Direct GGUF imports can omit the primary family in their manifest.
// Check the actual architecture and the legacy family list as well.
func singleSequenceFamily(m *Model) string {
	restricted := func(family string) bool {
		switch family {
		case "mllama", "qwen3vl", "qwen3vlmoe", "qwen35", "qwen35moe", "qwen3next",
			"lfm2", "lfm2moe", "nemotron_h", "nemotron_h_moe", "nemotron_h_omni":
			return true
		}
		return false
	}
	if arch := m.metadata.String("general.architecture"); restricted(arch) {
		return arch
	}
	if restricted(m.Config.ModelFamily) {
		return m.Config.ModelFamily
	}
	if i := slices.IndexFunc(m.Config.ModelFamilies, restricted); i >= 0 {
		return m.Config.ModelFamilies[i]
	}
	return ""
}

func effectiveModelContext(numCtx int, f *gguf.Model) int {
	return effectiveContext(numCtx, modelTrainContext(f))
}

func modelTrainContext(f *gguf.Model) int {
	if f == nil {
		return 0
	}

	return int(f.KV().ContextLength())
}

func effectiveContext(numCtx, trainCtx int) int {
	if trainCtx > 0 && numCtx > trainCtx {
		return trainCtx
	}

	return numCtx
}

// Normalized exclusive requests must fail before the usual context clamp.
// trainContext is immutable after publication, including during retirement.
func (req *LlmRequest) validateExclusiveContext(trainContext int) error {
	if req.opts.GPUExclusive != nil && *req.opts.GPUExclusive && trainContext > 0 && req.opts.NumCtx > trainContext {
		return fmt.Errorf("gpu_exclusive requested num_ctx=%d above model training context %d; context will not be silently reduced", req.opts.NumCtx, trainContext)
	}
	return nil
}

func (s *Scheduler) getRunner(c context.Context, m *Model, opts api.Options, sessionDuration *api.Duration, numCtxAuto bool, numBatchAuto bool, shift *bool) (chan *runnerRef, chan error) {
	return s.getRunnerForModel(c, m, nil, opts, sessionDuration, numCtxAuto, numBatchAuto, shift, false)
}

// Reuse the serving capabilities resolved during request validation. Internal
// image handoff also retains the origin of the resolved mmap choice.
func (s *Scheduler) getRunnerForModel(c context.Context, m *Model, available []model.Capability, opts api.Options, sessionDuration *api.Duration, numCtxAuto bool, numBatchAuto bool, shift *bool, useMMapAuto bool) (chan *runnerRef, chan error) {
	var policy api.GPUExecutionConfig
	var policyErr error
	opts, policy, policyErr = api.NormalizeGPUExecution(opts)
	var loopAdapter os.FileInfo
	if policyErr == nil && opts.RunnerEnv["WILDLLAMA_QWEN4_LOOP"] == "t3" {
		if m.IsMLX() || m.ModelPath == "" {
			policyErr = errors.New("Looped T3 requires a Qwen4 GGUF model")
		} else if info, err := llm.Qwen4LoopFile(); err != nil {
			policyErr = fmt.Errorf("Looped T3 adapter: %w", err)
		} else {
			loopAdapter = info
		}
	}
	// Resolve a native zero-layer override before queue affinity, discovery
	// or eviction. The same request must not reserve a CUDA device first.
	if policyErr == nil && m.isGGUF() && m.ModelPath != "" && llm.CPUOnlyRequested(opts) {
		opts.NumGPU = 0
		if policy.Exclusive || policy.VRAMLimitMiB > 0 {
			policyErr = errors.New("gpu_exclusive and gpu_vram_limit_mib conflict with CPU-only placement (zero GPU layers)")
		}
	}
	if policyErr == nil && !policy.Exclusive && policy.VRAMLimitMiB > 0 && m.IsMLX() {
		policyErr = errors.New("gpu_vram_limit_mib requires a GGUF CUDA runner; MLX is not supported")
	}
	if policyErr == nil && policy.Exclusive {
		switch {
		case m.IsMLX():
			policyErr = errors.New("gpu_exclusive requires a GGUF CUDA runner; MLX is not supported")
		case opts.NumCtx < 4:
			policyErr = errors.New("gpu_exclusive requires num_ctx >= 4; context will not be silently increased")
		}
	}
	interactive, specified := api.RequestPriority(c)
	if policyErr == nil && available == nil && (opts.NumCtx < 2048 || !specified) {
		available = m.Capabilities()
	}
	if policyErr == nil && opts.NumCtx < 2048 && slices.Contains(available, model.CapabilityVision) {
		if policy.Exclusive {
			policyErr = errors.New("gpu_exclusive vision models require num_ctx >= 2048; context will not be silently increased")
		} else {
			opts.NumCtx = 2048
		}
	}
	if policyErr != nil {
		successCh, errCh := make(chan *runnerRef, 1), make(chan error, 1)
		errCh <- policyErr
		return successCh, errCh
	}
	if opts.NumCtx < 4 {
		opts.NumCtx = 4
	}

	contextShift := false
	if m.ModelPath != "" {
		contextShift = launchContextShift(shift, m)
	}

	req := &LlmRequest{
		ctx:             c,
		model:           m,
		capabilities:    available,
		loopAdapter:     loopAdapter,
		opts:            opts,
		sessionDuration: sessionDuration,
		successCh:       make(chan *runnerRef, 1),
		errCh:           make(chan error, 1),
		numCtxAuto:      numCtxAuto,
		numBatchAuto:    numBatchAuto,
		contextShift:    contextShift,
		disableJinja:    m.ModelPath != "" && usesOllamaRenderedChat(m),
		shift:           shift,
		useMMapAuto:     useMMapAuto && opts.UseMMap != nil,
		queuedAt:        time.Now(),
	}
	if !specified {
		interactive = slices.Contains(available, model.CapabilityCompletion)
	}
	req.background = !interactive

	if s.stopped() {
		req.errCh <- context.Canceled
		return req.successCh, req.errCh
	}
	req.modelKey = schedulerModelKey(req.model)
	var runner *runnerRef
	if snapshot := s.loadedSnapshot.Load(); snapshot != nil {
		runner = snapshot.byKey[req.modelKey]
	}
	if c.Err() == nil && runner != nil {
		if err := req.validateExclusiveContext(runner.trainContext); err != nil {
			req.errCh <- err
			return req.successCh, req.errCh
		}
		if s.pendingReload.Load() != runner {
			probeCtx, cancel := s.operationContext(c)
			reload := runner.needsReload(probeCtx, req)
			cancel()
			if !reload && req.useLoadedRunner(runner, s) {
				return req.successCh, req.errCh
			}
		}
	}
	// A simultaneous image job permits only the existing healthy reservation
	// above, never a new model load, profile reload or memory-changing context.
	if gate := s.imageGate.Load(); gate != nil && gate.shared.Load() {
		req.errCh <- errImageResidentOnly
		return req.successCh, req.errCh
	}
	// Shutdown may start during the health check. Never enqueue after the
	// pending loop has drained the queue, even if the HTTP context is live.
	s.admissionMu.Lock()
	defer s.admissionMu.Unlock()
	if s.stopped() {
		req.errCh <- context.Canceled
	} else if err := c.Err(); err != nil {
		req.errCh <- err
	} else {
		// The pending loop may be waiting on a slow model load or eviction.
		// Only scan for cancelled callers under actual queue pressure.
		if !s.reservePendingSlot(req) && !s.reclaimPendingSlotLocked(req) {
			if err := c.Err(); err != nil {
				req.errCh <- err
			} else {
				req.errCh <- ErrMaxQueue
			}
			return req.successCh, req.errCh
		}
		select {
		case <-c.Done():
			s.releasePendingSlot(req)
			req.errCh <- c.Err()
		case s.pendingReqCh <- req:
		default:
			s.releasePendingSlot(req)
			req.errCh <- ErrMaxQueue
		}
	}
	return req.successCh, req.errCh
}

// Returns immediately, spawns go routines for the scheduler which will shutdown when ctx is done
func (s *Scheduler) Run(ctx context.Context) {
	slog.Debug("starting llm scheduler")
	go func() {
		s.processPending(ctx)
	}()

	go func() {
		s.processCompleted(ctx)
	}()
}

func (s *Scheduler) processPending(ctx context.Context) {
	maxRunners := envconfig.MaxRunners()
	s.runnerLimit.Store(uint64(maxRunners))
	queue := &pendingModelQueue{}
	defer s.discardPendingQueue(queue)

	// Once dequeued, a request is no longer covered by the final queue
	// drain. Its caller may still be waiting when scheduler shutdown
	// interrupts a health check, placement or eviction.
	abandon := func(req *LlmRequest) {
		s.rejectPendingRequest(req, context.Canceled)
		// Between attempts load() has released loadMu. Keep shutdown
		// waiting until the detached retry backend has actually closed.
		s.loadMu.Lock()
		s.discardPendingLoading(req)
		s.loadMu.Unlock()
	}

	for {
		pending := s.nextPendingRequest(ctx, queue)
		if pending == nil {
			slog.Debug("shutting down scheduler pending loop")
			return
		}
		if pending.ctx.Err() != nil {
			slog.Debug("pending request cancelled or timed out, skipping scheduling")
			queue.previous = pendingModelAffinity{}
			continue
		}
		logutil.Trace("processing incoming request", "model", pending.model.ModelPath)

	pendingLoop:
		for {
			if ctx.Err() != nil || pending.ctx.Err() != nil {
				abandon(pending)
				break
			}
			var runnerToExpire *runnerRef
			pendingKey := pending.routingKey()
			// Explicit CPU work must not wait on the GPU driver just to
			// discover the default capacity. Defer the device count until
			// the first GPU placement, keeping the CPU-only limit until then.
			placementLimit := maxRunners
			if placementLimit == 0 && pending.opts.NumGPU == 0 {
				placementLimit = uint(defaultModelsPerGPU)
				s.runnerLimit.Store(uint64(placementLimit))
			}
			s.loadedMu.Lock()
			runner := s.loaded[pendingKey]
			loadedCount := len(s.loaded)
			placement := s.loadedSnapshot.Load()
			closing := s.closing
			recovering := s.recovering
			var runnersSnapshot []ml.FilteredRunnerDiscovery
			if runner == nil && pending.opts.NumGPU != 0 {
				runnersSnapshot = make([]ml.FilteredRunnerDiscovery, 0, loadedCount)
				for _, r := range s.loaded {
					runnersSnapshot = append(runnersSnapshot, r)
				}
			}
			s.loadedMu.Unlock()

			if runner != nil {
				// The model may have become resident since admission. Reject
				// invalid requests without evicting a healthy runner.
				if err := pending.validateExclusiveContext(runner.trainContext); err != nil {
					s.rejectPendingRequest(pending, err)
					break
				}
				probeCtx, cancelProbe := context.WithCancel(pending.ctx)
				stop := context.AfterFunc(ctx, cancelProbe)
				reload := runner.needsReload(probeCtx, pending)
				stop()
				cancelProbe()
				if ctx.Err() != nil || pending.ctx.Err() != nil {
					abandon(pending)
					break
				}
				if reload {
					slog.Debug("reloading", "runner", runner)
					runnerToExpire = runner
				} else {
					// Runner is usable, return it
					logutil.Trace("using existing loaded runner", "model", pendingKey)
					if pending.useLoadedRunner(runner, s) || pending.ctx.Err() != nil {
						break
					}
					continue // the runner unloaded between its health check and reservation
				}
			} else if closing != nil {
				// Close can still be saving a checkpoint or releasing host
				// buffers. Wait without holding the registry or losing cancellation.
				select {
				case <-ctx.Done():
				case <-pending.ctx.Done():
				case <-closing:
				}
				continue
			} else if recovering != nil && pending.opts.NumGPU != 0 {
				// A timer or a cancelled caller can leave a GPU retiring without
				// the pending loop waiting on its eviction. Let the driver's
				// existing bounded probe finish before measuring the next load.
				// Resident requests and explicit CPU work need no such wait.
				if !s.waitForUnload(ctx, pending.ctx, recovering) {
					abandon(pending)
					break
				}
				continue
			} else if placementLimit > 0 && uint(loadedCount) >= placementLimit {
				slog.Debug("max runners achieved, unloading one to make room", "runner_count", loadedCount)
				runnerToExpire = s.availableRunnerToUnload(ctx, pending.ctx, loadedCount)
			} else {
				// Either no models are loaded or below envconfig.MaxRunners
				// Get a refreshed GPU list
				gpus := []ml.DeviceInfo{}
				if pending.opts.NumGPU != 0 {
					logutil.Trace("refreshing GPU list", "model", pending.model.ModelPath)
					scanCtx, cancelScan := context.WithCancel(pending.ctx)
					stop := context.AfterFunc(ctx, cancelScan)
					gpus = s.getGpuFn(scanCtx, runnersSnapshot)
					stop()
					cancelScan()
					if ctx.Err() != nil || pending.ctx.Err() != nil {
						// Cancellation can yield partial discovery. Retry with the next
						// live request before committing the automatic runner limit.
						continue
					}
					if maxRunners == 0 {
						maxRunners = uint(defaultModelsPerGPU * max(len(gpus), 1))
						s.runnerLimit.Store(uint64(maxRunners))
						slog.Debug("updating default concurrency", "OLLAMA_MAX_LOADED_MODELS", maxRunners, "gpu_count", len(gpus))
						if uint(loadedCount) >= maxRunners {
							continue // CPU runners may already occupy every slot
						}
					}
				}
				logutil.Trace("refreshing system information", "model", pending.model.ModelPath)
				systemInfo := s.getSystemInfoFn()

				// Update free memory from currently loaded models
				logutil.Trace("updating free space", "gpu_count", len(gpus), "model", pending.model.ModelPath)
				s.updateFreeSpace(ctx, pending.ctx, gpus)
				if ctx.Err() != nil || pending.ctx.Err() != nil {
					abandon(pending)
					break
				}
				// Discovery can overlap an independent expiration. The memory
				// sample and the full-fit requirement must refer to one registry.
				if placement != s.loadedSnapshot.Load() {
					continue
				}

				if loadedCount == 0 {
					// No models loaded. Load the model but prefer the best fit.
					slog.Debug("loading first model", "model", pending.model.ModelPath)
					if s.loadFn(pending, systemInfo, gpus, false) {
						slog.Debug("first model load requested retry", "model", pending.model.ModelPath)
						continue
					}
					break
				}

				// More than one loaded model, so we have to see if the
				// new one fits
				logutil.Trace("loading additional model", "model", pending.model.ModelPath)
				pending.sampledRunners = loadedCount
				needEvict := s.loadFn(pending, systemInfo, gpus, true)
				if !needEvict {
					slog.Debug("new model fits with existing models, loading")
					break
				}

				// OOM retry path: load() crashed post-spawn and we still
				// have other models resident. Evict all of them, wait for
				// every unload, then loop back to retry the load once.
				// load() has already set oomRetryAttempted so a second
				// crash falls through to the fail-fast path.
				if pending.oomRetryAttempted {
					if !s.evictAllAndWait(ctx, pending.ctx, pendingKey) {
						abandon(pending)
						break
					}
					continue
				}

				runnerToExpire = s.availableRunnerToUnload(ctx, pending.ctx, loadedCount)
			}

			if runnerToExpire == nil {
				// While we were performing load calculations, the loaded runner(s) unloaded in parallel
				// so findRunnerToUnload returned no runners.  We'll try again and the loadedCount should be zero
				slog.Debug("runner to expire was nil, retrying")
				continue
			}
			// A reload needs this exact runner. Placement can reconsider any
			// available slot if the selection goes stale before queue handoff.
			placementCount := 0
			if runner == nil {
				placementCount = loadedCount
			} else {
				// Stop new reservations on the old profile while waiting for
				// its last user. Keep other resident models on the fast path.
				s.pendingReload.Store(runner)
			}
			expiration, ok := s.claimExpiration(ctx, pending.ctx, runnerToExpire, placementCount)
			if runner != nil {
				// On success evicting now guards the runner. On cancellation
				// restore reuse without changing the original keep-alive.
				s.pendingReload.Store(nil)
			}
			if !ok {
				abandon(pending)
				break
			}
			if expiration == noExpiration {
				continue
			}
			// Wait for the unload to happen
			slog.Debug("waiting for pending requests to complete and unload to occur", "runner", runnerToExpire)
			if !s.waitForUnload(ctx, pending.ctx, runnerToExpire) {
				abandon(pending)
				break pendingLoop
			}
		}
		// A cancelled profile change can leave the old runner resident.
		// Its replacement must not overtake older work as a cache hit.
		if pending.ctx.Err() != nil {
			queue.previous = pendingModelAffinity{}
		} else {
			// Loading may have resolved automatic context, batch and mmap settings.
			queue.previous = modelAffinity(pending)
		}
	}
}

func (s *Scheduler) processCompleted(ctx context.Context) {
	// Process completed requests, expired timers, and unloading models
	for {
		select {
		case <-ctx.Done():
			slog.Debug("shutting down scheduler completed loop")
			return
		case finished := <-s.finishedReqCh:
			runner := finished.assigned
			if runner == nil {
				continue
			}
			expire := false
			runner.refMu.Lock()
			if runner.unloaded || runner.refCount == 0 {
				runner.refMu.Unlock()
				continue
			}
			runner.refCount--
			if runner.refCount <= 0 {
				runner.notifyIdleLocked()
				select {
				case s.idleChanged <- struct{}{}:
				default:
				}
				if runner.sessionDuration <= 0 {
					slog.Debug("runner with zero duration has gone idle, expiring to unload", "runner", runner)
					if runner.expireTimer != nil {
						runner.expireTimer.Stop()
						runner.expireTimer = nil
					}
					expire = true
				} else if runner.expireTimer == nil {
					slog.Debug("runner with non-zero duration has gone idle, adding timer", "runner", runner, "duration", runner.sessionDuration)
					s.scheduleExpirationLocked(ctx, runner)
					runner.expiresAt = time.Now().Add(runner.sessionDuration)
				} else {
					slog.Debug("runner with non-zero duration has gone idle, resetting timer", "runner", runner, "duration", runner.sessionDuration)
					// An AfterFunc callback may already be queued even after Stop.
					// Give the renewed idle interval a different timer identity.
					runner.expireTimer.Stop()
					s.scheduleExpirationLocked(ctx, runner)
					runner.expiresAt = time.Now().Add(runner.sessionDuration)
				}
			}
			slog.Debug("after processing request finished event", "runner", runner, "refCount", runner.refCount)
			runner.publishStatusLocked()
			runner.refMu.Unlock()
			if expire {
				// This loop also consumes expiredCh. Sending to its own full
				// queue would prevent either event from ever being processed.
				s.unloadExpiredRunner(runner)
			}
		case runner := <-s.expiredCh:
			s.unloadExpiredRunner(runner)
		}
	}
}

func (s *Scheduler) unloadExpiredRunner(runner *runnerRef) {
	slog.Debug("runner expired event received", "runner", runner)
	runner.refMu.Lock()
	if runner.refCount > 0 {
		// Finishing the last reference schedules a new keep-alive timer or
		// immediately unloads an explicitly expired model. Replaying this event
		// would bypass that newer policy and poll throughout generation.
		slog.Debug("ignoring expiration for a busy runner", "runner", runner, "refCount", runner.refCount)
		runner.refMu.Unlock()
		return
	}
	if runner.sessionDuration > 0 && runner.expireTimer != nil && time.Now().Before(runner.expiresAt) {
		slog.Debug("ignoring expiration superseded by a newer keep-alive timer", "runner", runner)
		runner.refMu.Unlock()
		return
	}

	s.loadedMu.Lock()
	slog.Debug("got lock to unload expired event", "runner", runner)
	runnerToUnload := s.loaded[runner.modelKey]
	if runnerToUnload == nil {
		// If runnerToUnload is nil, we already processed an event and
		// unloaded it. This double unload can happen if the initial
		// request is canceled and we're trying to load another model
		// that requires this one to be evicted, or the settings change
		// and require a reload
		s.loadedMu.Unlock()
		runner.refMu.Unlock()
		slog.Debug("duplicate expired event, ignoring", "runner", runner)
	} else if runner != runnerToUnload {
		// A late event belongs to the old instance, even if the PID was reused.
		slog.Debug("orphaned runner shutting down", "orphan", runner, "loaded", runnerToUnload)
		s.loadedMu.Unlock()
		runner.unload()
		runner.refMu.Unlock()
	} else {
		runnersSnapshot := make([]ml.FilteredRunnerDiscovery, 0, len(s.loaded))
		for _, r := range s.loaded {
			runnersSnapshot = append(runnersSnapshot, r)
		}
		// Publishing the new registry removes this runner before the driver
		// returns its memory. Media admission must wait for that interval too.
		s.imageLoads.Add(1)
		s.closing = make(chan struct{})
		delete(s.loaded, runner.modelKey)
		if runner.discreteGPUs {
			s.recovering = runner
		}
		s.publishLoadedSnapshotLocked()
		s.loadedMu.Unlock()

		// Keep refMu as the fence for waitForUnload, but never block the
		// registry on driver discovery, checkpoint I/O or process shutdown.
		waitForRecovery := s.prepareVRAMRecovery(runner, runnersSnapshot)
		runner.unload()
		s.loadedMu.Lock()
		close(s.closing)
		s.closing = nil
		s.loadedMu.Unlock()
		waitForRecovery()
		if runner.discreteGPUs {
			s.loadedMu.Lock()
			s.recovering = nil
			s.loadedMu.Unlock()
		}
		s.imageLoads.Add(-1)
		runner.refMu.Unlock()
		slog.Debug("sending an unloaded event", "runner", runner)
		// The single pending loop rechecks the runner it needs. A wakeup
		// already queued is sufficient, even when several models unload.
		select {
		case s.unloadedCh <- struct{}{}:
		default:
		}
	}
}

// The caller holds runner.refMu, including while publishing the timer pointer.
func (s *Scheduler) scheduleExpirationLocked(ctx context.Context, runner *runnerRef) {
	expiration := &runnerExpiration{}
	expiration.timer = time.AfterFunc(runner.sessionDuration, func() {
		s.expirationTimerFired(ctx, runner, expiration)
	})
	runner.expireTimer = expiration.timer
}

type runnerExpiration struct {
	// The holder exists before AfterFunc starts; publish and read its timer
	// under runner.refMu even when a nanosecond callback runs immediately.
	timer *time.Timer
}

func (s *Scheduler) expirationTimerFired(ctx context.Context, runner *runnerRef, expiration *runnerExpiration) {
	runner.refMu.Lock()
	if runner.expireTimer != expiration.timer || runner.unloaded {
		runner.refMu.Unlock()
		return
	}
	runner.expireTimer = nil
	runner.refMu.Unlock()
	slog.Debug("timer expired, expiring to unload", "runner", runner)
	select {
	case <-ctx.Done():
	case s.expiredCh <- runner:
	}
}

// Complete the pending request and send the runner back to the requester
// Wires up a finished event after the request context is completed
// Updates session duration, and resets expiration timer
func (pending *LlmRequest) useLoadedRunner(runner *runnerRef, s *Scheduler) bool {
	lifetime := s.lifetime
	if lifetime == nil {
		lifetime = pending.ctx
	}
	if !runner.refMu.lockContext(pending.ctx, lifetime) {
		return false
	}
	defer runner.refMu.Unlock()
	// A profile change can be selected while the health probe is in flight.
	if s.stopped() || s.pendingReload.Load() == runner || !runner.matchesRequestLocked(pending) {
		return false
	}
	runner.refCount++
	pending.assigned = runner
	// Several tags or profile revisions can share the same loaded GGUF.
	// Publish the latest compatible selection for /api/ps and media
	// suspension. In-flight requests keep their own immutable Model.
	if pending.model.Name != "" && runner.model.Load() != pending.model {
		runner.model.Store(pending.model)
	}
	runner.lastUsed = time.Now()
	runner.useCount++
	if runner.expireTimer != nil {
		runner.expireTimer.Stop()
		runner.expireTimer = nil
	}
	runner.expiresAt = time.Time{}
	if pending.sessionDuration != nil {
		runner.sessionDuration = pending.sessionDuration.Duration
	}
	runner.publishStatusLocked()
	pending.successCh <- runner
	go s.finishOnCancel(pending)
	return true
}

func (s *Scheduler) finishOnCancel(req *LlmRequest) {
	select {
	case <-s.stopping:
		return
	case <-req.ctx.Done():
	}
	select {
	case <-s.stopping:
	case s.finishedReqCh <- req:
	}
}

func (s *Scheduler) enqueueExpiration(runner *runnerRef) {
	select {
	case <-s.stopping:
	case s.expiredCh <- runner:
	}
}

func (s *Scheduler) discardPendingLoading(req *LlmRequest) {
	s.imageLoads.Add(1)
	defer s.imageLoads.Add(-1)
	wantPath := req.model.ModelPath
	if wantPath == "" {
		wantPath = req.model.ShortName
	}
	s.loadedMu.Lock()
	loading := s.activeLoading
	if loading != nil && loading.ModelPath() == wantPath {
		s.activeLoading, s.activeActivity = nil, nil
		s.activeStatus = nil
		s.publishLoadedSnapshotLocked()
	} else {
		loading = nil
	}
	s.loadedMu.Unlock()
	if loading != nil {
		loading.Close()
	}
}

func (runner *runnerRef) notifyIdleLocked() {
	if runner.idleCh != nil {
		close(runner.idleCh)
		runner.idleCh = nil
	}
}

func (runner *runnerRef) waitForIdle(ctx, requestCtx context.Context) bool {
	for {
		if ctx.Err() != nil || requestCtx.Err() != nil {
			return false
		}
		if !runner.refMu.lockContext(ctx, requestCtx) {
			return false
		}
		if runner.refCount == 0 || runner.unloaded {
			runner.refMu.Unlock()
			return true
		}
		if runner.idleCh == nil {
			runner.idleCh = make(chan struct{})
		}
		idle := runner.idleCh
		runner.refMu.Unlock()
		select {
		case <-ctx.Done():
			return false
		case <-requestCtx.Done():
			return false
		case <-idle:
		}
	}
}

// Waiting requests must not change a busy model's keep-alive policy: the
// request may be cancelled before it needs any of that model's memory.
func (s *Scheduler) expireIdleRunner(ctx, requestCtx context.Context, runner *runnerRef) (enqueued, ok bool) {
	expiration, ok := s.claimIdleExpiration(ctx, requestCtx, runner)
	return expiration != noExpiration, ok
}

type idleExpiration uint8

const (
	noExpiration idleExpiration = iota
	existingExpiration
	claimedExpiration
)

// An existing expiration must be awaited, but only the caller that actually
// scheduled the eviction can claim ownership of a subsequent restoration.
func (s *Scheduler) claimIdleExpiration(ctx, requestCtx context.Context, runner *runnerRef) (idleExpiration, bool) {
	return s.claimExpiration(ctx, requestCtx, runner, 0)
}

// An exact eviction waits for its runner. For placement the caller already
// chose an idle runner and supplies the resident count used for that decision.
func (s *Scheduler) claimExpiration(ctx, requestCtx context.Context, runner *runnerRef, placementCount int) (idleExpiration, bool) {
	for placementCount > 0 || runner.waitForIdle(ctx, requestCtx) {
		if !runner.refMu.lockContext(ctx, requestCtx) {
			return noExpiration, false
		}
		if ctx.Err() != nil || requestCtx.Err() != nil {
			runner.refMu.Unlock()
			return noExpiration, false
		}
		if runner.unloaded {
			runner.refMu.Unlock()
			return noExpiration, true
		}
		if runner.refCount > 0 {
			runner.refMu.Unlock()
			if placementCount > 0 {
				// Reacquired while the expiration queue was full. Another
				// runner may now be idle, so select again instead of waiting.
				return noExpiration, true
			}
			continue
		}
		if runner.evicting {
			runner.refMu.Unlock()
			return existingExpiration, true
		}
		// Don't evict a second model if a different expiration has already
		// freed a slot. Hold the registry only across the nonblocking send,
		// in the same lock order as unloadExpiredRunner.
		queued := false
		if placementCount == 0 || s.loadedMu.TryLock() {
			if placementCount > 0 && (len(s.loaded) != placementCount || s.loaded[runner.modelKey] != runner) {
				s.loadedMu.Unlock()
				runner.refMu.Unlock()
				return noExpiration, true
			}
			select {
			case s.expiredCh <- runner:
				queued = true
			default:
			}
			if placementCount > 0 {
				s.loadedMu.Unlock()
			}
		}
		if queued {
			runner.evicting = true
			if runner.expireTimer != nil {
				runner.expireTimer.Stop()
				runner.expireTimer = nil
			}
			runner.sessionDuration = 0
			runner.publishStatusLocked()
			runner.refMu.Unlock()
			return claimedExpiration, true
		}
		runner.refMu.Unlock()
		select {
		case <-ctx.Done():
			return noExpiration, false
		case <-requestCtx.Done():
			return noExpiration, false
		case <-time.After(10 * time.Millisecond):
		}
	}
	return noExpiration, false
}

// load creates a new model based on req and loads it. If requireFull is true then the model must be loaded fully onto GPUs
// (if any). Returns whether the scheduler needs to evict a model to make this one fit.
func (s *Scheduler) load(req *LlmRequest, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) bool {
	s.loadMu.Lock()
	defer s.loadMu.Unlock()
	if s.stopped() {
		req.errCh <- context.Canceled
		return false
	}
	if req.expireOnReady == nil {
		req.expireOnReady = new(atomic.Bool)
	}
	now := time.Now().UnixMilli()
	s.preparingActivity.Store(&runnerActivityEntry{model: req.model.ShortName, context: req.opts.NumCtx,
		reporter: fixedRuntimeActivity{Phase: "starting", Stage: "preparing_model", PhaseStartedAt: now, UpdatedAt: now, RequestID: api.RequestID(req.ctx)}})
	defer s.preparingActivity.Store(nil)
	s.imageLoads.Add(1)
	defer s.imageLoads.Add(-1)
	loadStarted := time.Now()
	var policy api.GPUExecutionConfig
	var policyErr error
	req.opts, policy, policyErr = api.NormalizeGPUExecution(req.opts)
	deviceOpts := req.opts
	if policyErr == nil && (policy.Exclusive || policy.VRAMLimitMiB > 0) {
		if req.model.IsMLX() {
			policyErr = errors.New("gpu_exclusive and gpu_vram_limit_mib require a GGUF CUDA runner; MLX is not supported")
		} else {
			gpus, deviceOpts, policyErr = selectBudgetCUDADevice(systemInfo, gpus, req.opts)
			if policyErr == nil {
				policyErr = llm.ValidateGPUExecution(deviceOpts, gpus, 0)
			}
		}
	}
	if policyErr != nil {
		// A retry can lose its required device after the preceding eviction.
		// Do not leave its loader installed for the next, unrelated request.
		s.discardPendingLoading(req)
		req.errCh <- policyErr
		return false
	}
	numParallel := max(int(envconfig.NumParallel()), 1)
	if value := req.opts.RunnerEnv["OLLAMA_NUM_PARALLEL"]; value != "" {
		if n, err := strconv.Atoi(value); err == nil && n > 0 && n <= 64 {
			numParallel = n
		}
	}
	available := req.capabilities
	if available == nil {
		available = req.model.Capabilities()
	}
	completion := slices.Contains(available, model.CapabilityCompletion)

	// Start conservatively; explicit noncausal GGUF pooling can opt into batching below.
	if !completion {
		numParallel = 1
	}

	// Some architectures are not safe with num_parallel > 1.
	// ref: https://github.com/ollama/ollama/issues/4165
	if family := singleSequenceFamily(req.model); family != "" && numParallel != 1 {
		numParallel = 1
		slog.Warn("model architecture does not currently support parallel requests", "architecture", family)
	}

	sessionDuration := envconfig.KeepAlive()
	if req.sessionDuration != nil {
		sessionDuration = req.sessionDuration.Duration
	}

	s.loadedMu.Lock()
	// An expiration can win the registry lock just after discovery. Only
	// this loop loads models, so a smaller count means our sample is stale.
	// availableRunnerToUnload will retry without evicting another runner.
	if requireFull && req.sampledRunners > len(s.loaded) {
		s.loadedMu.Unlock()
		return true
	}
	llama := s.activeLoading
	if llama != nil {
		wantPath := req.model.ModelPath
		if wantPath == "" {
			wantPath = req.model.ShortName
		}
		// Only the original request may resume construction after eviction.
		// A different manifest can point to the same weights. loadMu serializes
		// construction, so an incompatible loader here is already orphaned.
		differentModel := s.activeStatus != nil && s.activeStatus.model != nil && s.activeStatus.model != req.model
		if llama.ModelPath() != wantPath || differentModel {
			s.activeLoading, s.activeActivity, s.activeStatus = nil, nil, nil
			s.publishLoadedSnapshotLocked()
			s.loadedMu.Unlock()
			if err := llama.Close(); err != nil {
				req.errCh <- fmt.Errorf("closing abandoned model load: %w", err)
				return false
			}
			if s.stopped() || req.ctx.Err() != nil {
				s.rejectPendingRequest(req, context.Canceled)
				return false
			}
			llama = nil
			s.loadedMu.Lock()
		}
	}
	var f *gguf.Model
	var draft llm.DraftPlan
	loadGpus := gpus
	var launchOpts api.Options

	if llama == nil {
		var err error
		if !req.model.IsMLX() {
			var loadErr error
			f, loadErr = llm.LoadModel(req.model.ModelPath, 1024, req.model.ModelShardPaths...)
			if loadErr != nil {
				slog.Info("failed to load model metadata", "model", req.model.ModelPath, "error", loadErr)
				req.errCh <- loadErr
				s.loadedMu.Unlock()
				return false
			}
			if policy.Exclusive {
				if validationErr := llm.ValidateGPUExecution(deviceOpts, gpus, f.KV().BlockCount()+1); validationErr != nil {
					req.errCh <- validationErr
					s.loadedMu.Unlock()
					return false
				}
				if err := req.validateExclusiveContext(modelTrainContext(f)); err != nil {
					req.errCh <- err
					s.loadedMu.Unlock()
					return false
				}
			}
			if !completion && f.KV().Has("pooling_type") && !f.KV().Bool("attention.causal", true) {
				numParallel = 8
				if value := os.Getenv("OLLAMA_EMBEDDING_MAX_SEQUENCES"); value != "" {
					if n, err := strconv.Atoi(value); err == nil {
						numParallel = max(1, min(32, n))
					}
				}
			}

			config := llamaServerConfigForModel(req.model)
			draft, err = config.PrepareDraftForDevices(f, deviceOpts, gpus, numParallel)
			if err != nil {
				req.errCh <- err
				s.loadedMu.Unlock()
				return false
			}
			predictedCtx := effectiveLlamaServerContext(req.opts.NumCtx, f, numParallel)
			// Account for the required physical batch before compacting onto
			// one device. A previous automatic promotion may have been based
			// on a different set of devices before an eviction.
			placementOpts := deviceOpts
			if completion && req.canFitBatch() {
				placementOpts.NumBatch = llamaServerGenerationBatchDefault
			}
			estimatedBatch, batchMemory := llm.LlamaServerBatch(f, placementOpts, completion)
			placementOpts.NumBatch = estimatedBatch
			estimate := draft.EstimateServerVRAM(req.model.ModelPath, f, placementOpts, numParallel)
			predicted := estimate.Total()
			req.contextShift = launchContextShift(req.shift, req.model)
			req.disableJinja = config.DisableJinja
			config.ContextShift = req.contextShift
			// An exact prior signature is useful before placement as well as
			// preflight. Never borrow observations from a different context,
			// batch, device, draft or mmap policy.
			placementPrediction := saturatingMemorySum(predicted, batchMemory)
			if observed, ok := llm.ObservedServerVRAM(req.model.ModelPath, f, placementOpts, gpus, numParallel, config); ok {
				placementPrediction = observed
			}
			loadGpus, launchOpts = selectLlamaServerPlacement(systemInfo, gpus, placementPrediction, deviceOpts)
			// Check the actual engine before budgeting the batch or evicting a
			// resident model. A main GPU chosen here is not a user pin.
			loadGpus, err = llm.CompanionDevices(f.KV().Architecture(), loadGpus, req.opts)
			if err != nil {
				req.errCh <- err
				s.loadedMu.Unlock()
				return false
			}
			if len(loadGpus) == 0 && len(gpus) != 0 {
				launchOpts.MainGPU = nil
				launchOpts.NumGPU = 0
			}
			availableForBatch := req.applyAutomaticGenerationBatch(completion, predictedCtx, predicted, systemInfo, loadGpus, launchOpts)
			launchOpts.NumBatch = req.opts.NumBatch
			launchOpts.NumBatch, batchMemory = llm.LlamaServerBatch(f, launchOpts, completion)
			// Sliding-window caches can depend on the physical batch. Use the
			// final estimate for both memory mapping and admission.
			if launchOpts.NumBatch != estimatedBatch && (estimate.BatchDependent || !estimate.Valid) {
				estimate = draft.EstimateServerVRAM(req.model.ModelPath, f, launchOpts, numParallel)
				predicted = estimate.Total()
			}
			predictedForLoad := saturatingMemorySum(predicted, batchMemory)
			launchOpts = s.applyLlamaServerMmapDefaults(req, launchOpts, systemInfo, loadGpus, f.KV().BlockCount(), predictedForLoad, availableForBatch)
			if observed, ok := llm.ObservedServerVRAM(req.model.ModelPath, f, launchOpts, loadGpus, numParallel, config); ok {
				predictedForLoad = observed
			}

			// Pre-flight check: estimate whether the model fits in remaining memory.
			// llama-server auto-detects layers based on available VRAM, so if
			// we predict it won't fit, evict before spawning.
			if requireFull && !policy.Exclusive && !explicitPartialGPUOffload(launchOpts, f.KV().BlockCount()) && len(s.loaded) > 0 && len(loadGpus) > 0 {
				freeMemory, gpuFreeMemory, systemLimited := availableMemoryForPlacement(systemInfo, loadGpus, launchOpts)
				// Use 80% of free memory as threshold to leave headroom.
				if predictedForLoad > memoryPercent(freeMemory, 80) {
					slog.Info("llama-server model predicted to exceed available memory, evicting",
						"predicted", format.HumanBytes2(predictedForLoad),
						"predicted_num_ctx", predictedCtx,
						"predicted_kv", format.HumanBytes2(estimate.KV),
						"predicted_recurrent", format.HumanBytes2(estimate.Recurrent),
						"predicted_auxiliary", format.HumanBytes2(estimate.Auxiliary),
						"num_batch", launchOpts.NumBatch,
						"available", format.HumanBytes2(freeMemory),
						"gpu_free", format.HumanBytes2(gpuFreeMemory),
						"system_free", format.HumanBytes2(systemInfo.FreeMemory),
						"system_limited", systemLimited)
					s.loadedMu.Unlock()
					return true
				}
				slog.Info("llama-server model fits alongside existing models",
					"predicted", format.HumanBytes2(predictedForLoad),
					"predicted_num_ctx", predictedCtx,
					"num_batch", launchOpts.NumBatch,
					"available", format.HumanBytes2(freeMemory),
					"gpu_free", format.HumanBytes2(gpuFreeMemory),
					"system_free", format.HumanBytes2(systemInfo.FreeMemory),
					"system_limited", systemLimited)
			}

			if s.stopped() || req.ctx.Err() != nil {
				s.loadedMu.Unlock()
				s.rejectPendingRequest(req, context.Canceled)
				return false
			}
			llama, err = s.newServerFn(systemInfo, loadGpus, req.model.ModelPath, f, req.model.AdapterPaths, req.model.ProjectorPaths, launchOpts, numParallel, config)
			if err != nil {
				// some older models are not compatible with newer versions of llama.cpp
				// show a generalized compatibility error until there is a better way to
				// check for model compatibility
				if errors.Is(err, gguf.ErrUnsupported) || strings.Contains(err.Error(), "failed to load model") {
					err = fmt.Errorf("%v: this model may be incompatible with your version of Ollama. If you previously pulled this model, try updating it by running `ollama pull %s`", err, req.model.ShortName)
				}
			}
		} else {
			if s.stopped() || req.ctx.Err() != nil {
				s.loadedMu.Unlock()
				s.rejectPendingRequest(req, context.Canceled)
				return false
			}
			modelName := req.model.ShortName
			llama, err = mlxrunner.NewClientWithRunnerOptions(modelName, req.opts.Runner)
		}
		if err != nil {
			slog.Info("failed to create server", "model", req.model.ShortName, "error", err)
			req.errCh <- err
			s.loadedMu.Unlock()
			return false
		}

		s.activeLoading = llama
		s.activeActivity = newRunnerActivity(req.model, llama, launchOpts)
		if s.activeActivity != nil {
			s.activeActivity.loadingRequestID = api.RequestID(req.ctx)
		}
		s.activeStatus = &loadedModel{model: req.model, runner: loadedRunnerName(req.model, llama),
			contextLength: req.opts.NumCtx, sessionDuration: sessionDuration, loading: true, llama: llama, expireOnReady: req.expireOnReady}
		s.publishLoadedSnapshotLocked()
	}

	s.loadedMu.Unlock()

	systemTotalMemory := systemInfo.TotalMemory
	systemFreeMemory := systemInfo.FreeMemory
	if systemInfo.CommitLimit > 0 {
		slog.Info("system memory", "total", format.HumanBytes2(systemTotalMemory), "free", format.HumanBytes2(systemFreeMemory), "commit_limit", format.HumanBytes2(systemInfo.CommitLimit), "commit_available", format.HumanBytes2(systemInfo.CommitAvailable))
	} else {
		slog.Info("system memory", "total", format.HumanBytes2(systemTotalMemory), "free", format.HumanBytes2(systemFreeMemory), "free_swap", format.HumanBytes2(systemInfo.FreeSwap))
	}

	gpuReserve := envconfig.GpuOverhead()
	for _, gpu := range loadGpus {
		available := gpu.FreeAfterReserve(gpu.FreeMemory, gpuReserve)
		slog.Info("gpu memory", "id", gpu.ID, "library", gpu.Library,
			"available", format.HumanBytes2(available),
			"free", format.HumanBytes2(gpu.FreeMemory),
			"minimum", format.HumanBytes2(gpu.MinimumMemory()),
			"overhead", format.HumanBytes2(gpuReserve))
	}

	loadCtx, cancelLoad := s.operationContext(req.ctx)
	// Construction can spawn a process and outlive the caller. Skip Load
	// in that case, but still run the normal backend cleanup below.
	var gpuIDs []ml.DeviceID
	err := loadCtx.Err()
	if err == nil {
		gpuIDs, err = llama.Load(loadCtx, systemInfo, loadGpus, requireFull)
	}
	cancelLoad()
	if s.stopped() {
		s.discardPendingLoading(req)
		req.errCh <- context.Canceled
		return false
	}
	if err != nil {
		if errors.Is(err, llm.ErrLoadRequiredFull) {
			if !requireFull {
				// No other models loaded, yet we still don't fit, so report an error
				slog.Info("model is too large for system memory", "requireFull", requireFull)
				llama.Close()
				s.loadedMu.Lock()
				s.activeLoading, s.activeActivity, s.activeStatus = nil, nil, nil
				s.publishLoadedSnapshotLocked()
				s.loadedMu.Unlock()
				req.errCh <- err
				return false
			}
			return true
		}

		slog.Info("Load failed", "model", req.model.ModelPath, "error", err)
		llama.Close()
		s.loadedMu.Lock()
		s.activeLoading, s.activeActivity, s.activeStatus = nil, nil, nil
		s.publishLoadedSnapshotLocked()
		loadedCount := len(s.loaded)
		s.loadedMu.Unlock()
		otherLoaded := loadedCount > 0
		if !req.oomRetryAttempted && llm.IsOutOfMemory(err) {
			if oldNumCtx, effectiveNumCtx, newNumCtx, oldNumBatch, newNumBatch, ok := req.reduceAutoNumCtxForLoadOOM(f, draft, numParallel, completion, systemInfo, loadGpus, launchOpts); ok {
				req.oomRetryAttempted = true
				slog.Warn("llama-server load failed; reducing automatic context and retrying once",
					"model", req.model.ModelPath,
					"old_num_ctx", oldNumCtx,
					"effective_num_ctx", effectiveNumCtx,
					"new_num_ctx", newNumCtx,
					"old_num_batch", oldNumBatch,
					"new_num_batch", newNumBatch,
					"loaded_count", loadedCount,
					"evict_all", otherLoaded,
					"error", err)
				return true
			}
		}
		if otherLoaded && !req.oomRetryAttempted && llm.IsOutOfMemory(err) {
			req.oomRetryAttempted = true
			slog.Warn("llama-server load failed; evicting all other models and retrying once", "model", req.model.ModelPath, "error", err)
			return true
		}

		req.errCh <- err
		return false
	}
	logTemplateSelection(req.model)

	// Determine if we have discrete GPUs which we should monitor VRAM usage on during shutdown
	discreteGPUs := false
iGPUScan:
	for _, devid := range gpuIDs {
		for _, dev := range loadGpus {
			if dev.DeviceID == devid {
				if !dev.Integrated {
					discreteGPUs = true
					break iGPUScan
				}
			}
		}
	}

	totalSize, vramSize := llama.MemorySize()
	trainContext := modelTrainContext(f)
	if effectiveNumCtx := llama.ContextLength(); req.model.ModelPath != "" && effectiveNumCtx > 0 {
		req.opts.NumCtx = effectiveNumCtx
		req.contextShift = launchContextShift(req.shift, req.model)
	}
	runnerName := loadedRunnerName(req.model, llama)
	// A pointer into req would retain the original request, its HTTP context
	// and its channels for the entire lifetime of a resident model.
	runnerOptions := req.opts
	runner := &runnerRef{
		modelPath:       req.model.ModelPath,
		loopAdapter:     req.loopAdapter,
		modelKey:        req.routingKey(),
		llama:           llama,
		Options:         &runnerOptions,
		sessionDuration: sessionDuration,
		gpus:            gpuIDs,
		discreteGPUs:    discreteGPUs,
		runner:          runnerName,
		activity:        newRunnerActivity(req.model, llama, req.opts),
		totalSize:       totalSize,
		vramSize:        vramSize,
		loading:         true,
		pid:             llama.Pid(),
		numCtxAuto:      req.numCtxAuto,
		numBatchAuto:    req.numBatchAuto,
		useMMapAuto:     req.useMMapAuto,
		contextShift:    req.contextShift,
		disableJinja:    req.disableJinja,
		trainContext:    trainContext,
	}
	runner.model.Store(req.model)
	if runner.activity != nil {
		runner.activity.loadingRequestID = api.RequestID(req.ctx)
	}
	runner.numParallel = numParallel
	starting := runner.statusLocked()
	starting.expireOnReady = req.expireOnReady
	runner.status.Store(starting)
	runner.refMu.Lock() // hold lock until running or aborted

	s.loadedMu.Lock()
	if s.stopped() {
		s.loadedMu.Unlock()
		runner.refMu.Unlock()
		s.discardPendingLoading(req)
		req.errCh <- context.Canceled
		return false
	}
	oldRunner := s.loaded[runner.modelKey]
	s.activeLoading = nil
	s.activeActivity = nil
	s.activeStatus = nil
	s.loaded[runner.modelKey] = runner
	s.publishLoadedSnapshotLocked()
	slog.Info("loaded runners", "count", len(s.loaded))
	s.loadedMu.Unlock()
	if oldRunner != nil {
		// Expiration takes refMu before loadedMu. Retire the displaced
		// instance outside the registry lock to preserve that lock order.
		oldRunner.refMu.Lock()
		oldRunner.unload()
		oldRunner.refMu.Unlock()
	}

	go func() {
		waitCtx, cancelWait := s.operationContext(req.ctx)
		err := llama.WaitUntilRunning(waitCtx)
		if err == nil && waitCtx.Err() == nil {
			err = req.checkStartupSidecars()
		}
		if err == nil {
			err = waitCtx.Err()
		}
		cancelWait()
		if s.stopped() {
			err = context.Canceled
		}
		if err != nil {
			runner.evicting = true
			runner.refMu.Unlock()
			slog.Error("error loading llama server", "error", err)
			req.errCh <- err
			slog.Debug("triggering expiration for failed load", "runner", runner)
			s.enqueueExpiration(runner)
			return
		}
		slog.Debug("finished setting up", "runner", runner)
		if runner.pid < 0 {
			runner.pid = llama.Pid()
		}
		runner.refCount++
		req.assigned = runner
		runner.loading = false
		runner.loadDuration = time.Since(loadStarted)
		runner.lastUsed = time.Now()
		runner.useCount++
		// End the startup handoff before checking the flag. A concurrent
		// unload either set it already or will see a ready status and take
		// refMu. The original caller owns the only reference until then.
		runner.publishStatusLocked()
		if req.expireOnReady.Load() {
			runner.markExpiringLocked()
		}
		go s.finishOnCancel(req)
		req.successCh <- runner
		runner.refMu.Unlock()
	}()

	return false
}

// A replay already has a prepared prompt and a known memory constraint.
// Keep both automatic origins for later turns, but do not refit this replay.
func (req *LlmRequest) recoveringPrefill() bool {
	return req.opts.HostKVRecovery || req.opts.OriginalUbatch != nil
}

func (req *LlmRequest) canFitContext() bool {
	return req.numCtxAuto && !req.recoveringPrefill()
}

func (req *LlmRequest) canFitBatch() bool {
	return req.numBatchAuto && !req.recoveringPrefill()
}

func (req *LlmRequest) reduceAutoNumCtxForLoadOOM(f *gguf.Model, draft llm.DraftPlan, numParallel int, completion bool, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, launchOpts api.Options) (oldNumCtx, effectiveNumCtx, newNumCtx, oldNumBatch, newNumBatch int, ok bool) {
	if policy, err := api.ResolveGPUExecution(req.opts); err != nil || policy.Exclusive {
		return 0, 0, 0, 0, 0, false
	}
	if !req.canFitContext() {
		return 0, 0, 0, 0, 0, false
	}

	oldNumCtx = req.opts.NumCtx
	oldNumBatch = req.opts.NumBatch
	effectiveNumCtx = oldNumCtx
	if f != nil {
		if trainCtx := int(f.KV().ContextLength()); trainCtx > 0 && effectiveNumCtx > trainCtx {
			effectiveNumCtx = trainCtx
		}
	}

	newNumCtx, ok = nextLowerAutoNumCtx(effectiveNumCtx)
	if !ok || newNumCtx >= oldNumCtx {
		return 0, 0, 0, 0, 0, false
	}

	req.opts.NumCtx = newNumCtx
	predictedCtx := effectiveLlamaServerContext(req.opts.NumCtx, f, numParallel)
	predictionOpts := launchOpts
	predictionOpts.NumCtx = req.opts.NumCtx
	predictedVRAM := draft.EstimateServerVRAM(req.model.ModelPath, f, predictionOpts, numParallel).Total()
	req.applyAutomaticGenerationBatch(completion, predictedCtx, predictedVRAM, systemInfo, gpus, launchOpts)
	newNumBatch = req.opts.NumBatch
	return oldNumCtx, effectiveNumCtx, newNumCtx, oldNumBatch, newNumBatch, true
}

func explicitPartialGPUOffload(opts api.Options, blockCount uint64) bool {
	// Full offload includes the output layer after the last transformer block.
	return opts.NumGPU > 0 && uint64(opts.NumGPU) <= blockCount
}

func effectiveLlamaServerContext(numCtx int, f *gguf.Model, numParallel int) int {
	context, parallel := effectiveModelContext(numCtx, f), max(numParallel, 1)
	if context > math.MaxInt/parallel {
		return math.MaxInt
	}
	return context * parallel
}

func saturatingMemorySum(a, b uint64) uint64 {
	if b > math.MaxUint64-a {
		return math.MaxUint64
	}
	return a + b
}

// percent is a memory budget percentage between 0 and 100.
func memoryPercent(n, percent uint64) uint64 {
	return n/100*percent + (n%100)*percent/100
}

const (
	llamaServerGenerationBatchDefault     = 512
	llamaServerGenerationBatchConstrained = 256
	llamaServerGenerationBatchMedium      = 1024
	llamaServerGenerationBatchLarge       = 2048

	llamaServerGenerationBatchMediumHeadroomPercent = 75
	llamaServerGenerationBatchLargeHeadroomPercent  = 60
)

// Return the device budget separately: host RAM can back CPU scratch, but
// must never count as device headroom for a subsequent mmap decision.
func (req *LlmRequest) applyAutomaticGenerationBatch(completion bool, effectiveCtx int, predictedVRAM uint64, system ml.SystemInfo, gpus []ml.DeviceInfo, launchOpts api.Options) uint64 {
	availableVRAM := availableMemoryForBatch(system, gpus, launchOpts)
	if !completion || !req.canFitBatch() {
		return availableVRAM
	}

	available := availableVRAM
	if len(gpus) == 0 && (system.HasMemoryInfo() || system.CommitLimit > 0) {
		// CPU-only inference, including fallback after device selection.
		// Unknown telemetry still permits the normal automatic policy.
		available = system.FreeMemory
		if system.CommitLimit > 0 && (!system.HasMemoryInfo() || system.CommitAvailable < available) {
			available = system.CommitAvailable
		}
		if available == 0 {
			req.opts.NumBatch = llamaServerGenerationBatchDefault
			return availableVRAM
		}
	}
	flash := llm.LlamaServerFlashAttentionForOptions(gpus, req.opts)
	req.opts.NumBatch = automaticGenerationBatch(effectiveCtx, req.opts.NumUbatch, predictedVRAM, available, flash, gpus)
	return availableVRAM
}

func automaticGenerationBatch(effectiveCtx, ubatch int, predictedVRAM, availableMemory uint64, flashAttention ml.FlashAttentionType, gpus []ml.DeviceInfo) int {
	if flashAttention == ml.FlashAttentionDisabled && hasCUDADevice(gpus) {
		if constrainedCUDAWithoutFlashAttention(effectiveCtx, availableMemory, gpus) {
			return llamaServerGenerationBatchConstrained
		}
		return llamaServerGenerationBatchDefault
	}

	batch := generationBatchForContext(effectiveCtx)
	if availableMemory == 0 && slices.ContainsFunc(gpus, func(g ml.DeviceInfo) bool { return g.TotalMemory > 0 || g.FreeMemory > 0 }) {
		return llamaServerGenerationBatchDefault
	}
	for batch > llamaServerGenerationBatchDefault && !generationBatchFits(batch, ubatch, predictedVRAM, availableMemory) {
		batch = nextLowerGenerationBatch(batch)
	}
	return batch
}

func hasCUDADevice(gpus []ml.DeviceInfo) bool {
	return hasDeviceLibrary(gpus, "CUDA")
}

func constrainedCUDAWithoutFlashAttention(effectiveCtx int, availableMemory uint64, gpus []ml.DeviceInfo) bool {
	if effectiveCtx <= 4096 {
		return false
	}
	// A profile ceiling or driver reserve can constrain even a large GPU.
	// With multiple devices keep the per-device guard as well.
	const limit = 8 * format.GibiByte
	if availableMemory > 0 && availableMemory <= limit {
		return true
	}
	return slices.ContainsFunc(gpus, func(gpu ml.DeviceInfo) bool {
		if !strings.EqualFold(gpu.Library, "CUDA") {
			return false
		}
		if gpu.TotalMemory == 0 && gpu.FreeMemory == 0 {
			return false // no measurement
		}
		return availableMemory == 0 || gpu.FreeMemory <= limit || (gpu.TotalMemory > 0 && gpu.TotalMemory <= limit)
	})
}

func generationBatchForContext(effectiveCtx int) int {
	switch {
	case effectiveCtx > 32768:
		return llamaServerGenerationBatchLarge
	case effectiveCtx > 4096:
		return llamaServerGenerationBatchMedium
	default:
		return llamaServerGenerationBatchDefault
	}
}

func generationBatchFits(batch, ubatch int, predictedVRAM, availableMemory uint64) bool {
	if availableMemory == 0 {
		return true
	}

	threshold := memoryPercent(availableMemory, 80)
	if predictedVRAM > threshold {
		return false
	}
	if !generationBatchHasHeadroom(batch, predictedVRAM, availableMemory) {
		return false
	}

	// Keep the logical batch headroom, but scratch is allocated per
	// physical microbatch, as in llm.LlamaServerBatch.
	if ubatch > 0 {
		batch = min(batch, ubatch)
	}
	return llm.LlamaServerBatchMemory(batch) <= threshold-predictedVRAM
}

func generationBatchHasHeadroom(batch int, predictedVRAM, availableMemory uint64) bool {
	switch {
	case batch >= llamaServerGenerationBatchLarge:
		return predictedVRAM <= memoryPercent(availableMemory, llamaServerGenerationBatchLargeHeadroomPercent)
	case batch >= llamaServerGenerationBatchMedium:
		return predictedVRAM <= memoryPercent(availableMemory, llamaServerGenerationBatchMediumHeadroomPercent)
	default:
		return true
	}
}

func nextLowerGenerationBatch(batch int) int {
	switch {
	case batch > llamaServerGenerationBatchMedium:
		return llamaServerGenerationBatchMedium
	default:
		return llamaServerGenerationBatchDefault
	}
}

func nextLowerAutoNumCtx(numCtx int) (int, bool) {
	switch {
	case numCtx > 32768:
		return 32768, true
	case numCtx > 4096:
		return 4096, true
	default:
		return 0, false
	}
}

// The native allocator has a single-device limit. Evicting another model
// cannot raise this ceiling. Keep the uncapped telemetry for eviction.
func availableMemoryForBatch(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, opts api.Options) uint64 {
	selected := gpusForPlacement(gpus, opts)
	available, _, _ := availableMemoryForLoad(systemInfo, selected)
	if limit := opts.GPUVRAMLimitMiB; limit != nil && *limit > 0 && hasCUDADevice(selected) {
		ceiling := uint64(*limit) << 20
		if len(selected) == 1 && selected[0].TotalMemory == 0 && selected[0].FreeMemory == 0 && !selected[0].Integrated {
			return ceiling // no telemetry, but the configured upper bound is known
		}
		return min(available, ceiling)
	}
	return available
}

func availableMemoryForLoad(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo) (available, gpuFree uint64, systemLimited bool) {
	// Keep raw driver measurements for diagnostics and the backend. The
	// scheduler's full-fit and batch margins apply to unreserved bytes only.
	reserve := envconfig.GpuOverhead()
	var sharedGPUFree, sharedReserve uint64
	for _, gpu := range gpus {
		free := gpu.FreeMemory
		if gpu.TotalMemory != 0 {
			free = min(free, gpu.TotalMemory)
		}
		gpuFree = saturatingMemorySum(gpuFree, free)
		reserved := min(reserve, free)
		if gpu.Integrated {
			sharedGPUFree = saturatingMemorySum(sharedGPUFree, free)
			sharedReserve = saturatingMemorySum(sharedReserve, reserved)
		} else {
			available = saturatingMemorySum(available, free-reserved)
		}
	}

	// On iGPUs, GPU free memory can be a static or slowly refreshed device
	// baseline. updateFreeSpace has already subtracted known Ollama runner
	// allocations from that baseline. Current system free memory is a separate
	// live measurement that already includes those loaded runners, so use the
	// smaller value for shared-memory GPUs before deducting their reserves.
	if systemInfo.HasMemoryInfo() && systemInfo.FreeMemory < sharedGPUFree {
		sharedGPUFree = systemInfo.FreeMemory
		systemLimited = true
	}
	// Windows can exhaust commit before physical RAM. A reported limit
	// distinguishes zero remaining commit from missing telemetry.
	if systemInfo.CommitLimit > 0 && systemInfo.CommitAvailable < sharedGPUFree {
		sharedGPUFree = systemInfo.CommitAvailable
		systemLimited = true
	}
	available = saturatingMemorySum(available, sharedGPUFree-min(sharedGPUFree, sharedReserve))
	return available, gpuFree, systemLimited
}

func availableMemoryForPlacement(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, opts api.Options) (available, gpuFree uint64, systemLimited bool) {
	return availableMemoryForLoad(systemInfo, gpusForPlacement(gpus, opts))
}

func gpusForPlacement(gpus []ml.DeviceInfo, opts api.Options) []ml.DeviceInfo {
	if opts.MainGPU != nil && *opts.MainGPU >= 0 && *opts.MainGPU < len(gpus) {
		return []ml.DeviceInfo{gpus[*opts.MainGPU]}
	}

	return gpus
}

// The native quota and exclusive modes require exactly one CUDA device even
// with spread enabled or partial layer offload. Resolve the device before
// planning the draft. Keep the user's index in the scheduler's request key.
func selectBudgetCUDADevice(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, opts api.Options) ([]ml.DeviceInfo, api.Options, error) {
	if opts.NumGPU == 0 {
		return nil, opts, errors.New("gpu_exclusive and gpu_vram_limit_mib conflict with num_gpu=0")
	}
	cuda := slices.DeleteFunc(slices.Clone(gpus), func(device ml.DeviceInfo) bool { return !strings.EqualFold(device.Library, "CUDA") })
	if len(cuda) == 0 {
		return nil, opts, errors.New("gpu_exclusive and gpu_vram_limit_mib require an available CUDA device")
	}
	groups := ml.ByLibrary(cuda)
	var gpu ml.DeviceInfo
	if opts.MainGPU != nil {
		var ok bool
		gpu, _, ok = bestExplicitMainGPU(systemInfo, groups, *opts.MainGPU)
		if !ok {
			return nil, opts, errors.New("main_gpu is outside the selected CUDA device group")
		}
	} else {
		if len(cuda) == 1 {
			return cuda, opts, nil
		}
		gpu, _, _ = bestSingleGPUFit(systemInfo, groups, 0)
	}
	selected, launch := singleLlamaServerGPUPlacement(gpu, opts)
	return selected, launch, nil
}

func selectLlamaServerPlacement(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, predictedVRAM uint64, opts api.Options) ([]ml.DeviceInfo, api.Options) {
	launchOpts := opts
	if len(gpus) <= 1 || opts.NumGPU == 0 {
		return gpus, launchOpts
	}

	groups := ml.ByLibrary(gpus)
	if len(groups) == 0 {
		return gpus, launchOpts
	}

	if opts.MainGPU != nil {
		gpu, available, ok := bestExplicitMainGPU(systemInfo, groups, *opts.MainGPU)
		if !ok {
			selected := bestGPUGroupByAvailableMemory(systemInfo, groups)
			slog.Warn("requested main_gpu is outside the selected GPU group; passing value through to llama-server",
				"main_gpu", *opts.MainGPU,
				"gpu_count", len(selected))
			logSelectedGPUGroup(gpus, selected)
			return selected, launchOpts
		}

		selected, launchOpts := singleLlamaServerGPUPlacement(gpu, launchOpts)
		slog.Info("selecting requested single GPU for llama-server model",
			"requested_main_gpu", *opts.MainGPU,
			"main_gpu", *launchOpts.MainGPU,
			"id", gpu.ID,
			"filter_id", gpu.FilterID,
			"library", gpu.Library,
			"name", gpu.Name,
			"description", gpu.Description,
			"integrated", gpu.Integrated,
			"available", format.HumanBytes2(available))
		logSelectedGPUGroup(gpus, selected)
		return selected, launchOpts
	}

	if !envconfig.SchedSpread() && predictedVRAM > 0 {
		gpu, available, ok := bestSingleGPUFit(systemInfo, groups, predictedVRAM)
		if ok {
			selected, launchOpts := singleLlamaServerGPUPlacement(gpu, launchOpts)
			slog.Info("selecting single GPU for llama-server model",
				"main_gpu", *launchOpts.MainGPU,
				"id", gpu.ID,
				"filter_id", gpu.FilterID,
				"library", gpu.Library,
				"name", gpu.Name,
				"description", gpu.Description,
				"integrated", gpu.Integrated,
				"predicted", format.HumanBytes2(predictedVRAM),
				"available", format.HumanBytes2(available))
			logSelectedGPUGroup(gpus, selected)
			return selected, launchOpts
		}
	}

	selected := bestGPUGroupByAvailableMemory(systemInfo, groups)
	logSelectedGPUGroup(gpus, selected)
	return selected, launchOpts
}

func singleLlamaServerGPUPlacement(gpu ml.DeviceInfo, opts api.Options) ([]ml.DeviceInfo, api.Options) {
	mainGPU := 0
	opts.MainGPU = &mainGPU
	return []ml.DeviceInfo{gpu}, opts
}

func bestExplicitMainGPU(systemInfo ml.SystemInfo, groups [][]ml.DeviceInfo, mainGPU int) (gpu ml.DeviceInfo, available uint64, ok bool) {
	if mainGPU < 0 {
		return ml.DeviceInfo{}, 0, false
	}

	for _, group := range groups {
		if mainGPU >= len(group) {
			continue
		}
		candidate := group[mainGPU]
		candidateAvailable := availableMemoryForGPU(systemInfo, candidate)
		if !ok || betterPlacementGPU(candidate, candidateAvailable, gpu, available) {
			gpu = candidate
			available = candidateAvailable
			ok = true
		}
	}

	return gpu, available, ok
}

func bestSingleGPUFit(systemInfo ml.SystemInfo, groups [][]ml.DeviceInfo, predictedVRAM uint64) (gpu ml.DeviceInfo, available uint64, ok bool) {
	for _, group := range groups {
		for _, candidate := range group {
			candidateAvailable := availableMemoryForGPU(systemInfo, candidate)
			if predictedVRAM > memoryPercent(candidateAvailable, 80) {
				continue
			}
			if !ok || betterPlacementGPU(candidate, candidateAvailable, gpu, available) {
				gpu = candidate
				available = candidateAvailable
				ok = true
			}
		}
	}

	return gpu, available, ok
}

func betterPlacementGPU(candidate ml.DeviceInfo, candidateAvailable uint64, current ml.DeviceInfo, currentAvailable uint64) bool {
	if candidate.Integrated != current.Integrated {
		return !candidate.Integrated
	}

	return candidateAvailable > currentAvailable
}

func bestGPUGroupByAvailableMemory(systemInfo ml.SystemInfo, groups [][]ml.DeviceInfo) []ml.DeviceInfo {
	var best []ml.DeviceInfo
	var bestAvailable uint64
	for _, group := range groups {
		available, _, _ := availableMemoryForLoad(systemInfo, group)
		if best == nil || betterPlacementGroup(group, available, best, bestAvailable) {
			best = group
			bestAvailable = available
		}
	}

	return best
}

func betterPlacementGroup(candidate []ml.DeviceInfo, candidateAvailable uint64, current []ml.DeviceInfo, currentAvailable uint64) bool {
	candidateDiscrete := hasDiscreteGPU(candidate)
	currentDiscrete := hasDiscreteGPU(current)
	if candidateDiscrete != currentDiscrete {
		return candidateDiscrete
	}

	return candidateAvailable > currentAvailable
}

func hasDiscreteGPU(gpus []ml.DeviceInfo) bool {
	for _, gpu := range gpus {
		if !gpu.Integrated {
			return true
		}
	}
	return false
}

func availableMemoryForGPU(systemInfo ml.SystemInfo, gpu ml.DeviceInfo) uint64 {
	available, _, _ := availableMemoryForLoad(systemInfo, []ml.DeviceInfo{gpu})
	return available
}

func logSelectedGPUGroup(all, selected []ml.DeviceInfo) {
	if len(selected) == 0 || len(selected) == len(all) {
		return
	}

	slog.Info("selecting GPU backend for llama-server model",
		"library", selected[0].Library,
		"gpu_count", len(selected),
		"available_gpu_count", len(all))
}

func (s *Scheduler) applyLlamaServerMmapDefaults(req *LlmRequest, launchOpts api.Options, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, blockCount, predictedVRAM, availableVRAM uint64) api.Options {
	if req.opts.UseMMap != nil {
		launchOpts.UseMMap = req.opts.UseMMap
		return launchOpts
	}
	if policy, err := api.ResolveGPUExecution(req.opts); err == nil && policy.Exclusive {
		enabled := true
		req.opts.UseMMap = &enabled
		req.useMMapAuto = true
		launchOpts.UseMMap = req.opts.UseMMap
		return launchOpts
	}
	if reason := disableMmapDefaultReason(runtime.GOOS, req.opts, gpus, blockCount, predictedVRAM, availableVRAM); reason != "" {
		useMmap := false
		req.opts.UseMMap = &useMmap
		req.useMMapAuto = true
		slog.Info("disabling mmap for llama-server load by default",
			"model", req.model.ModelPath,
			"reason", reason)
	} else if runtime.GOOS == "linux" {
		s.maybeDisableMmapForHostPressure(req, launchOpts, systemInfo, gpus, blockCount, predictedVRAM, availableVRAM)
	}

	launchOpts.UseMMap = req.opts.UseMMap
	return launchOpts
}

func disableMmapDefaultReason(goos string, opts api.Options, gpus []ml.DeviceInfo, blockCount, predictedVRAM, availableVRAM uint64) string {
	if opts.UseMMap != nil {
		return ""
	}
	if opts.NumGPU == 0 || len(gpus) == 0 || allDevicesLibrary(gpus, "cpu") {
		return "cpu"
	}
	if goos == "windows" && hasDeviceLibrary(gpus, "cuda") {
		return "windows_cuda"
	}
	if hasDeviceLibrary(gpus, "metal") {
		if explicitPartialGPUOffload(opts, blockCount) {
			return "metal_partial_offload"
		}
		if opts.NumGPU < 0 && predictedVRAM > 0 && availableVRAM > 0 && predictedVRAM > availableVRAM {
			return "metal_partial_offload"
		}
	}
	return ""
}

func hasDeviceLibrary(gpus []ml.DeviceInfo, library string) bool {
	for _, gpu := range gpus {
		if strings.EqualFold(gpu.Library, library) {
			return true
		}
	}
	return false
}

func allDevicesLibrary(gpus []ml.DeviceInfo, library string) bool {
	if len(gpus) == 0 {
		return false
	}
	for _, gpu := range gpus {
		if !strings.EqualFold(gpu.Library, library) {
			return false
		}
	}
	return true
}

func (s *Scheduler) maybeDisableMmapForHostPressure(req *LlmRequest, launchOpts api.Options, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, blockCount, predictedVRAM, availableVRAM uint64) {
	modelSize := modelFileSize(req.model.modelPaths()...)
	loadedMmapSize := s.loadedMmapModelSizeLocked()
	placementGpus := gpusForPlacement(gpus, launchOpts)

	if !disableMmapForHostPressure(runtime.GOOS, req.opts, systemInfo, placementGpus, blockCount, modelSize, loadedMmapSize, predictedVRAM, availableVRAM) {
		return
	}

	useMmap := false
	req.opts.UseMMap = &useMmap
	req.useMMapAuto = true
	slog.Info("disabling mmap for llama-server load due to host memory pressure",
		"model", req.model.ModelPath,
		"model_size", format.HumanBytes2(modelSize),
		"loaded_mmap_size", format.HumanBytes2(loadedMmapSize),
		"headroom", format.HumanBytes2(mmapHostPressureHeadroom(systemInfo.TotalMemory)),
		"system_free", format.HumanBytes2(systemInfo.FreeMemory),
		"system_total", format.HumanBytes2(systemInfo.TotalMemory),
		"predicted_vram", format.HumanBytes2(predictedVRAM),
		"available_vram", format.HumanBytes2(availableVRAM),
	)
}

func disableMmapForHostPressure(goos string, opts api.Options, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, blockCount, modelSize, loadedMmapSize, predictedVRAM, availableVRAM uint64) bool {
	if opts.UseMMap != nil || goos != "linux" || modelSize == 0 || !systemInfo.HasMemoryInfo() || !allDiscreteGPUs(gpus) {
		return false
	}

	// Only back off mmap when we still expect the model to fit on discrete GPU.
	// If VRAM is already tight, disabling mmap can make partial CPU offload
	// worse by turning file-backed mappings into anonymous memory.
	if explicitPartialGPUOffload(opts, blockCount) || predictedVRAM == 0 || availableVRAM == 0 || predictedVRAM > memoryPercent(availableVRAM, 80) {
		return false
	}

	pressure := saturatingMemorySum(saturatingMemorySum(modelSize, loadedMmapSize), mmapHostPressureHeadroom(systemInfo.TotalMemory))
	return systemInfo.FreeMemory < pressure
}

func allDiscreteGPUs(gpus []ml.DeviceInfo) bool {
	if len(gpus) == 0 {
		return false
	}
	for _, gpu := range gpus {
		if gpu.Integrated {
			return false
		}
	}
	return true
}

func mmapHostPressureHeadroom(totalMemory uint64) uint64 {
	if totalMemory == 0 {
		return 8 * format.GigaByte
	}
	return max(8*format.GigaByte, totalMemory/10)
}

func modelFileSize(paths ...string) uint64 {
	var size uint64
	for _, path := range paths {
		if path == "" {
			continue
		}
		info, err := os.Stat(path)
		if err != nil || info.Size() < 0 || uint64(info.Size()) > math.MaxUint64-size {
			return 0
		}
		size += uint64(info.Size())
	}
	return size
}

func (s *Scheduler) loadedMmapModelSizeLocked() uint64 {
	var total uint64
	for _, r := range s.loaded {
		if !runnerUsesMmap(r) {
			continue
		}
		if size := modelFileSize(r.model.Load().modelPaths()...); size > 0 {
			total = saturatingMemorySum(total, size)
		} else {
			total = saturatingMemorySum(total, r.totalSize)
		}
	}
	return total
}

func runnerUsesMmap(r *runnerRef) bool {
	if r == nil || r.Options == nil || r.Options.UseMMap == nil {
		return true
	}
	return *r.Options.UseMMap
}

func (s *Scheduler) updateFreeSpace(ctx, requestCtx context.Context, allGpus []ml.DeviceInfo) {
	if len(allGpus) == 0 {
		return
	}
	// A discovery result can contain several observations of one device.
	// Only a known capacity allows a total-minus-usage estimate.
	predMap := make(map[ml.DeviceID]uint64, len(allGpus))
	for _, gpu := range allGpus {
		if gpu.TotalMemory > 0 {
			predMap[gpu.DeviceID] = 0
		}
	}
	s.loadedMu.Lock()
	runners := make([]*runnerRef, 0, len(s.loaded))
	for _, r := range s.loaded {
		runners = append(runners, r)
	}
	s.loadedMu.Unlock()
	if len(runners) == 0 {
		return
	}
	for _, r := range runners {
		if !r.refMu.lockContext(ctx, requestCtx) {
			return
		}
		if r.unloaded {
			// Registry snapshots outlive retirement. A closed runner can still
			// report its last recorded allocation.
			r.refMu.Unlock()
			continue
		}
		if r.llama != nil {
			for id, total := range predMap {
				predMap[id] = saturatingMemorySum(total, r.llama.VRAMByGPU(id))
			}
		} else {
			slog.Warn("unexpected nil runner reference, memory prediction may be incorrect")
		}
		r.refMu.Unlock()
	}

	// Now that we've summed up all the GPU usage predictions across all the loaded runners, update the gpu list
	for i := range allGpus {
		if p, ok := predMap[allGpus[i].DeviceID]; ok && allGpus[i].TotalMemory > 0 {
			slog.Debug("gpu reported", "gpu", allGpus[i].ID, "library", allGpus[i].Library, "available", format.HumanBytes2(allGpus[i].FreeMemory))
			if p > allGpus[i].TotalMemory {
				// Shouldn't happen
				slog.Warn("predicted usage exceeds VRAM", "gpu", allGpus[i].ID, "totalMemory", allGpus[i].TotalMemory, "predicted", p)
				allGpus[i].FreeMemory = 0
			} else if (allGpus[i].TotalMemory - p) < allGpus[i].FreeMemory { // predicted free is smaller than reported free, use it
				// TODO maybe we should just always trust our numbers, since cuda's free memory reporting is laggy
				// and we might unload models we didn't actually need to.  The risk is if some other GPU intensive app is loaded
				// after we start our first runner, then we'll never account for that, so picking the smallest free value seems prudent.
				allGpus[i].FreeMemory = allGpus[i].TotalMemory - p
			}
			slog.Info("updated VRAM based on existing loaded models", "gpu", allGpus[i].ID, "library", allGpus[i].Library, "total", format.HumanBytes2(allGpus[i].TotalMemory), "available", format.HumanBytes2(allGpus[i].FreeMemory))
		}
	}
}

// TODO consolidate sched_types.go
type runnerRef struct {
	activity     *runnerActivityEntry // immutable; readable without the load/unload lock
	health       runnerHealth
	lastUsed     time.Time
	loadDuration time.Duration
	useCount     uint64
	refMu        contextMutex
	refCount     uint // prevent unloading if > 0
	idleCh       chan struct{}
	unloaded     bool
	evicting     bool // admission committed to freeing this runner

	llama        llm.LlamaServer
	pid          int
	loading      bool          // True only during initial load, then false forever
	gpus         []ml.DeviceID // Immutable after provisioning, including through concurrent discovery and unload.
	discreteGPUs bool          // True if all devices are discrete GPUs - used to skip VRAM recovery check for iGPUs
	runner       string
	vramSize     uint64
	totalSize    uint64

	sessionDuration time.Duration
	expireTimer     *time.Timer
	expiresAt       time.Time

	// model is atomic so lookups can read it without contending on refMu.
	model        atomic.Pointer[Model]
	loopAdapter  os.FileInfo
	status       atomic.Pointer[loadedModel]
	modelPath    string
	modelKey     string
	numParallel  int
	numCtxAuto   bool
	numBatchAuto bool
	useMMapAuto  bool
	contextShift bool
	disableJinja bool
	trainContext int
	*api.Options
}

// The refMu must already be held when calling unload
func (runner *runnerRef) unload() {
	if runner.unloaded {
		return
	}
	runner.notifyIdleLocked()
	runner.unloaded = true
	if runner.expireTimer != nil {
		runner.expireTimer.Stop()
		runner.expireTimer = nil
	}
	if runner.llama != nil {
		runner.llama.Close()
	}
	runner.model.Store(nil)
	runner.status.Store(nil)
	runner.Options = nil
	runner.contextShift = false
}

func (runner *runnerRef) needsReload(ctx context.Context, req *LlmRequest) bool {
	slog.Debug("evaluating already loaded", "model", req.routingKey())
	if !runner.refMu.lockContext(ctx, ctx) {
		return true
	}
	if !runner.matchesRequestLocked(req) {
		runner.refMu.Unlock()
		return true
	}

	timeout := 10 * time.Second
	if runner.loading {
		timeout = 2 * time.Minute // Initial load can take a long time for big models on slow systems...
	}
	llama := runner.llama
	runner.refMu.Unlock()
	// A health check is I/O, never a runner critical section. An unload can
	// proceed while it waits; validate again before granting a reference.
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	if !runner.health.check(ctx, llama) || !runner.refMu.lockContext(ctx, ctx) {
		return true
	}
	defer runner.refMu.Unlock()
	return !runner.matchesRequestLocked(req)
}

// Apply the same replay and automatic fitting rules to queue affinity and
// actual reuse. A queued request may not yet know the training limit.
func (req *LlmRequest) canReuseSettings(optsExisting api.Runner, trainContext int, numCtxAuto, numBatchAuto, useMMapAuto bool) bool {
	optsNew := req.opts.Runner
	// A successful RAM recovery can serve the next turn without first repeating
	// the GPU failure. A recovery request must still replace a GPU-KV runner.
	if optsExisting.HostKVRecovery && !optsNew.HostKVRecovery {
		optsExisting.HostKVRecovery = false
	}
	if optsExisting.OriginalUbatch != nil && optsNew.OriginalUbatch == nil {
		optsExisting.NumUbatch = *optsExisting.OriginalUbatch
		optsExisting.OriginalUbatch = nil
	}
	optsNew.NumCtx = effectiveContext(optsNew.NumCtx, trainContext)
	if numCtxAuto && req.canFitContext() {
		optsNew.NumCtx = optsExisting.NumCtx
	}
	if numBatchAuto && req.canFitBatch() {
		optsNew.NumBatch = optsExisting.NumBatch
	}
	if useMMapAuto && optsNew.UseMMap == nil {
		optsNew.UseMMap = optsExisting.UseMMap
	}
	// The stored value is the requested placement, before native fitting.
	// Returning to automatic placement must drop a previous explicit CPU
	// or partial GPU limit. Treat only two auto selections as equivalent.
	if optsExisting.NumGPU < 0 && optsNew.NumGPU < 0 {
		optsExisting.NumGPU = -1
		optsNew.NumGPU = -1
	}
	return sameRunnerSettings(&optsExisting, &optsNew)
}

func sameRunnerOption[T bool | int](a, b *T) bool {
	return a == b || a != nil && b != nil && *a == *b
}

// Reuse checks run under the runner lock before and after a health probe,
// again when acquiring a slot, and also when grouping queued requests.
// Compare values directly, including unset vs explicitly zero options.
// TestSchedulerRunnerFields exercises each api.Runner field independently.
func sameRunnerSettings(a, b *api.Runner) bool {
	return a.NumCtx == b.NumCtx && a.NumBatch == b.NumBatch && a.NumUbatch == b.NumUbatch &&
		a.NumGPU == b.NumGPU && a.NumThread == b.NumThread &&
		a.SpeculativeType == b.SpeculativeType && a.DraftNumPredict == b.DraftNumPredict &&
		a.HostKVRecovery == b.HostKVRecovery &&
		sameRunnerOption(a.OriginalUbatch, b.OriginalUbatch) &&
		sameRunnerOption(a.KVCacheInitialTokens, b.KVCacheInitialTokens) &&
		sameRunnerOption(a.MOERuntime, b.MOERuntime) &&
		sameRunnerOption(a.MoeRAMLimitMiB, b.MoeRAMLimitMiB) &&
		sameRunnerOption(a.MainGPU, b.MainGPU) &&
		sameRunnerOption(a.GPUExclusive, b.GPUExclusive) &&
		sameRunnerOption(a.GPUDiagnostics, b.GPUDiagnostics) &&
		sameRunnerOption(a.GPUVRAMLimitMiB, b.GPUVRAMLimitMiB) &&
		sameRunnerOption(a.UseMMap, b.UseMMap) &&
		(a.RunnerEnv == nil) == (b.RunnerEnv == nil) && maps.Equal(a.RunnerEnv, b.RunnerEnv)
}

// The caller holds refMu. The same validation runs after Ping and directly
// before reservation, closing the health-check/unload race.
func (runner *runnerRef) matchesRequestLocked(req *LlmRequest) bool {
	if runner.unloaded || runner.evicting || runner.Options == nil || runner.llama == nil || req.model == nil {
		return false
	}

	contextShift := req.contextShift
	if req.model.ModelPath != "" {
		contextShift = resolveContextShift(req.shift, req.model)
	}
	if contextShift && !runner.contextShift || runner.disableJinja != req.disableJinja {
		return false
	}

	loaded := runner.model.Load()
	if loaded == nil ||
		loaded.IsMLX() != req.model.IsMLX() ||
		!sameLoopAdapter(runner.loopAdapter, req.loopAdapter) ||
		!slices.Equal(loaded.AdapterPaths, req.model.AdapterPaths) ||
		!slices.Equal(loaded.ProjectorPaths, req.model.ProjectorPaths) ||
		loaded.DraftPath != req.model.DraftPath || !slices.Equal(loaded.DraftShardPaths, req.model.DraftShardPaths) ||
		!sameProfileDraft(loaded.profileDraft, req.model.profileDraft) {
		return false
	}
	if loaded.IsMLX() {
		// MLX captures a soft context limit and CPU mode at client creation.
		// Use the original values before the GGUF auto-placement adjustments.
		return runner.Options.NumCtx == req.opts.NumCtx && (runner.Options.NumGPU == 0) == (req.opts.NumGPU == 0)
	}
	return req.canReuseSettings(runner.Options.Runner, runner.trainContext, runner.numCtxAuto, runner.numBatchAuto, runner.useMMapAuto)
}

// Free memory reporting on GPUs can lag for a while even after the runner
// exits, so we have to keep checking until we see the available memory recover,
// otherwise subsequent model loads will get far less layers loaded or worse
// case, may completely fall back to CPU mode.
// Take the baseline before unloading. Run the returned wait only after
// Close returns, so the backend never receives a probe during shutdown.
func (s *Scheduler) prepareVRAMRecovery(runner *runnerRef, runners []ml.FilteredRunnerDiscovery) func() {
	// CPU, Metal and iGPUs don't need checking, so no waiting required
	if len(runner.gpus) == 0 || !runner.discreteGPUs ||
		(len(runner.gpus) == 1 && runner.gpus[0].Library == "Metal") {
		slog.Debug("no need to wait for VRAM recovery", "runner", runner)
		return func() {}
	}
	start := time.Now()
	parent := s.lifetime
	if parent == nil {
		parent = context.Background()
	}
	devices := runner.gpus
	// KV growth, projector unloads and expert caches change the footprint
	// after startup. Read it once, before the backend can be closed.
	expected := runner.vramSize
	var perDevice []uint64
	if runner.llama != nil {
		if _, live := runner.llama.MemorySize(); live > 0 {
			expected = live
		}
		if len(devices) > 1 {
			perDevice = make([]uint64, len(devices))
			for i, device := range devices {
				perDevice[i] = runner.llama.VRAMByGPU(device)
			}
		}
	}

	// Establish a baseline before we unload
	probe, cancelProbe := context.WithTimeout(parent, s.waitForRecovery)
	gpusBefore := s.getGpuFn(probe, runners)
	cancelProbe()
	remaining := s.waitForRecovery - time.Since(start)
	if remaining <= 0 || parent.Err() != nil {
		return func() {}
	}
	if len(perDevice) > 0 {
		// Discovery may refresh its returned slice in place.
		gpusBefore = slices.Clone(gpusBefore)
	}
	freeMemoryBefore, baselineComplete := gpuFreeMemoryForDevices(gpusBefore, devices)
	freeMemoryNow := freeMemoryBefore

	return func() {
		ctx, cancel := context.WithTimeout(parent, remaining)
		// typical convergence is 0.5-1.5s - If it takes too long to discover and converge, let the scheduler estimate VRAM usage
		defer cancel()
		ticker := time.NewTicker(250 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-ticker.C:
				// Query GPUs, look for free to go back up
				gpusNow := s.getGpuFn(ctx, runners)
				var complete bool
				freeMemoryNow, complete = gpuFreeMemoryForDevices(gpusNow, devices)
				increased := baselineComplete && complete && freeMemoryNow > freeMemoryBefore
				recovered := freeMemoryNow - min(freeMemoryBefore, freeMemoryNow)
				logutil.Trace("gpu VRAM convergence", "recovered_bytes", recovered, "expected_bytes", expected)
				if increased && recovered > memoryPercent(expected, 75) &&
					recoveredOnEachDevice(gpusBefore, gpusNow, devices, perDevice) {
					slog.Debug(fmt.Sprintf("gpu VRAM free memory converged after %0.2f seconds", time.Since(start).Seconds()), "free_before", format.HumanBytes2(freeMemoryBefore), "free_now", format.HumanBytes2(freeMemoryNow), "runner", runner)
					return
				}
			case <-ctx.Done():
				slog.Debug("gpu VRAM usage didn't recover within timeout", "seconds", time.Since(start).Seconds(), "free_before", format.HumanBytes2(freeMemoryBefore), "free_now", format.HumanBytes2(freeMemoryNow), "runner", runner)
				return
			}
		}
	}
}

// Aggregate progress can hide an unreleased allocation on a different
// card. Only impose individual thresholds where the backend has a split.
func recoveredOnEachDevice(before, now []ml.DeviceInfo, devices []ml.DeviceID, expected []uint64) bool {
	for i, bytes := range expected {
		if bytes == 0 {
			continue
		}
		old, ok := gpuFreeMemoryForDevices(before, devices[i:i+1])
		free, found := gpuFreeMemoryForDevices(now, devices[i:i+1])
		if !ok || !found || free <= old || free-old <= memoryPercent(bytes, 75) {
			return false
		}
	}
	return true
}

// An unrelated GPU gaining free memory is not evidence that this runner's
// allocations were released. Missing discovery data must not establish recovery.
func gpuFreeMemoryForDevices(gpus []ml.DeviceInfo, devices []ml.DeviceID) (uint64, bool) {
	var free uint64
	for _, device := range devices {
		found := false
		for _, gpu := range gpus {
			if gpu.DeviceID == device {
				free = saturatingMemorySum(free, gpu.FreeMemory)
				found = true
				break
			}
		}
		if !found {
			return 0, false
		}
	}
	return free, len(devices) > 0
}

// LogValue may run from goroutines that already hold refMu (see the scheduler
// debug logs), so the unload-mutable fields are read only under TryLock and
// omitted when the lock is contended.
func (runner *runnerRef) LogValue() slog.Value {
	if runner == nil {
		return slog.StringValue("nil")
	}
	modelID := runner.modelPath
	if modelID == "" {
		modelID = runner.modelKey
	}
	attrs := []slog.Attr{}
	if runner.refMu.TryLock() {
		if m := runner.model.Load(); m != nil {
			attrs = append(attrs, slog.String("name", m.Name))
		}
		if len(runner.gpus) > 0 {
			attrs = append(attrs,
				slog.Any("inference", slices.Clone(runner.gpus)),
			)
		}
		attrs = append(attrs, slog.Int("pid", runner.pid))
		if runner.Options != nil {
			attrs = append(attrs, slog.Int("num_ctx", runner.Options.NumCtx))
		}
		runner.refMu.Unlock()
	}
	attrs = append(attrs,
		slog.String("size", format.HumanBytes2(runner.totalSize)),
		slog.String("vram", format.HumanBytes2(runner.vramSize)),
		slog.Int("parallel", runner.numParallel),
		slog.String("model", modelID),
	)
	return slog.GroupValue(attrs...)
}

// Implements discover.RunnerDiscovery
func (runner *runnerRef) GetPort() int {
	if runner.llama != nil {
		return runner.llama.GetPort()
	}
	return -1
}

func (runner *runnerRef) GetDeviceInfos(ctx context.Context) []ml.DeviceInfo {
	if runner.llama != nil {
		return runner.llama.GetDeviceInfos(ctx)
	}
	return nil
}

func (runner *runnerRef) GetActiveDeviceIDs() []ml.DeviceID {
	if runner.model.Load() == nil {
		return nil
	}
	return runner.gpus
}

func (runner *runnerRef) HasExited() bool {
	if runner.llama != nil {
		return runner.llama.HasExited()
	}
	return true
}

type ByDurationAndName []*runnerRef

func (a ByDurationAndName) Len() int      { return len(a) }
func (a ByDurationAndName) Swap(i, j int) { a[i], a[j] = a[j], a[i] }
func (a ByDurationAndName) Less(i, j int) bool {
	// Primary sort by session duration (uint64 to handle negatives)
	d1 := uint64(a[i].sessionDuration)
	d2 := uint64(a[j].sessionDuration)
	if d1 != d2 {
		return d1 < d2
	}
	// Secondary sort by model key/path lex order
	n1 := a[i].modelPath
	if n1 == "" {
		n1 = a[i].modelKey
	}
	n2 := a[j].modelPath
	if n2 == "" {
		n2 = a[j].modelKey
	}
	return n1 < n2
}

// TODO - future consideration to pick runners based on size
// type BySize []*runnerRef
// func (a BySize) Len() int           { return len(a) }
// func (a BySize) Swap(i, j int)      { a[i], a[j] = a[j], a[i] }
// func (a BySize) Less(i, j int) bool { return a[i].vramSize < a[j].vramSize }

// evictAllAndWait synchronously expires every currently loaded runner except
// the one being loaded (matched by modelKey) and waits for all unload events
// to drain. Returns false if the context was cancelled mid-wait so the caller
// can exit the scheduling loop. Used by the OOM retry path in processPending.
func (s *Scheduler) evictAllAndWait(ctx, requestCtx context.Context, keepKey string) bool {
	s.loadedMu.Lock()
	runnersToExpire := make([]*runnerRef, 0, len(s.loaded))
	for key, r := range s.loaded {
		if key == keepKey {
			continue
		}
		runnersToExpire = append(runnersToExpire, r)
	}
	s.loadedMu.Unlock()

	if len(runnersToExpire) == 0 {
		return true
	}

	slog.Info("evicting all other loaded models for OOM retry", "count", len(runnersToExpire))
	for _, runner := range runnersToExpire {
		if !runner.waitForIdle(ctx, requestCtx) {
			return false
		}
	}
	for _, runner := range runnersToExpire {
		_, ok := s.expireIdleRunner(ctx, requestCtx, runner)
		if !ok {
			return false
		}
	}
	for _, runner := range runnersToExpire {
		if !s.waitForUnload(ctx, requestCtx, runner) {
			return false
		}
	}
	return true
}

func (s *Scheduler) waitForUnload(ctx, requestCtx context.Context, runner *runnerRef) bool {
	for runner.refMu.lockContext(ctx, requestCtx) {
		// Unload retains refMu until the VRAM recovery check completes.
		done := runner.unloaded
		runner.refMu.Unlock()
		if done {
			return true
		}
		select {
		case <-ctx.Done():
			return false
		case <-requestCtx.Done():
			return false
		case <-s.unloadedCh:
		}
	}
	return false
}

func (s *Scheduler) expireRunnersForRuntimeOOM(model *Model, err error) {
	if !llm.IsOutOfMemory(err) {
		return
	}

	s.loadedMu.Lock()
	if loading := s.activeStatus; loading != nil && loading.expireOnReady != nil {
		loading.expireOnReady.Store(true)
	}
	runners := make([]*runnerRef, 0, len(s.loaded))
	for _, runner := range s.loaded {
		runners = append(runners, runner)
	}
	s.loadedMu.Unlock()

	if len(runners) == 0 {
		return
	}

	slog.Warn("runtime OOM detected; expiring loaded models to clear memory before next request", "model", schedulerModelKey(model), "error", err)
	for _, runner := range runners {
		s.requestExpiration(runner)
	}
}

// Placement may evict any idle model. When all are active, a long stream
// on the preferred victim must not hold up a shorter job on another runner.
// Reloads of one specific model and OOM drains still wait for those exact slots.
func (s *Scheduler) availableRunnerToUnload(ctx, requestCtx context.Context, loadedCount int) *runnerRef {
	for {
		candidate := s.findRunnerToUnload(ctx, requestCtx)
		// A separate expiration during preflight or victim selection may
		// already have freed enough memory, even if this candidate is idle.
		s.loadedMu.Lock()
		changed := len(s.loaded) != loadedCount
		s.loadedMu.Unlock()
		if changed {
			return nil
		}
		if candidate == nil {
			return nil
		}
		var idle <-chan struct{}
		// If every runner is starting, wait for the first completion or
		// failed load instead of blocking on one arbitrary startup mutex.
		status := candidate.status.Load()
		if status == nil || !status.loading || loadedCount == 1 || s.idleChanged == nil {
			if !candidate.refMu.lockContext(ctx, requestCtx) {
				return nil
			}
			if candidate.refCount == 0 || candidate.unloaded {
				candidate.refMu.Unlock()
				return candidate
			}
			if candidate.idleCh == nil {
				candidate.idleCh = make(chan struct{})
			}
			idle = candidate.idleCh
			candidate.refMu.Unlock()
		}
		select {
		case <-ctx.Done():
			return nil
		case <-requestCtx.Done():
			return nil
		case <-idle:
		case <-s.idleChanged:
		case <-s.unloadedCh:
		}
	}
}

// findRunnerToUnload finds a runner to unload to make room for a new model
func (s *Scheduler) findRunnerToUnload(ctx, requestCtx context.Context) *runnerRef {
	s.loadedMu.Lock()
	runnerList := make([]*runnerRef, 0, len(s.loaded))
	var starting *runnerRef
	for _, r := range s.loaded {
		// Startup holds refMu until WaitUntilRunning returns. It cannot
		// provide an idle slot while another runner is already available.
		if status := r.status.Load(); status != nil && status.loading {
			starting = r
			continue
		}
		runnerList = append(runnerList, r)
	}
	s.loadedMu.Unlock()
	if len(runnerList) == 0 {
		return starting
	}

	// In the future we can enhance the algorithm to be smarter about picking the optimal runner to unload
	// e.g., if we have multiple options, will one make room for the request?
	now := time.Now()
	values := make(map[*runnerRef]float64, len(runnerList))
	durations := make(map[*runnerRef]time.Duration, len(runnerList))
	names := make(map[*runnerRef]string, len(runnerList))
	allKnown := true
	for _, runner := range runnerList {
		if !runner.refMu.lockContext(ctx, requestCtx) {
			return nil
		}
		values[runner] = runnerEvictionValue(runner, now)
		durations[runner] = runner.sessionDuration
		names[runner] = runner.modelPath
		if names[runner] == "" {
			names[runner] = runner.modelKey
		}
		runner.refMu.Unlock()
		allKnown = allKnown && values[runner] >= 0
	}
	sort.SliceStable(runnerList, func(i, j int) bool {
		a, b := runnerList[i], runnerList[j]
		if durations[a] != durations[b] {
			return uint64(durations[a]) < uint64(durations[b])
		}
		if allKnown && values[a] != values[b] {
			return values[a] < values[b]
		}
		return names[a] < names[b]
	})

	// First try to find a runner that's already idle
	for _, runner := range runnerList {
		if !runner.refMu.lockContext(ctx, requestCtx) {
			return nil
		}
		rc := runner.refCount
		runner.refMu.Unlock()
		if rc == 0 {
			slog.Debug("found an idle runner to unload", "runner", runner)
			return runner
		}
	}
	// None appear idle, just wait for the one with the shortest duration
	slog.Debug("no idle runners, picking the shortest duration", "runner_count", len(runnerList), "runner", runnerList[0])
	return runnerList[0]
}

func (s *Scheduler) unloadAllRunners() {
	// The scheduler lifetime has been cancelled. Let any in-flight Load
	// finish its own cancellation before taking ownership of what remains.
	s.loadMu.Lock()
	s.loadedMu.Lock()
	loading := s.activeLoading
	s.activeLoading, s.activeActivity, s.activeStatus = nil, nil, nil
	closing := s.closing
	retiring := s.loaded
	s.loaded = make(map[string]*runnerRef)
	s.publishLoadedSnapshotLocked()
	s.loadedMu.Unlock()
	s.loadMu.Unlock()

	if closing != nil {
		<-closing
	}
	if loading != nil {
		slog.Debug("shutting down currently loading runner")
		loading.Close()
	}

	// Expiration takes refMu before loadedMu. Retire outside the registry
	// lock, stopping timers and notifying waiters even for busy runners.
	for model, runner := range retiring {
		slog.Debug("shutting down runner", "model", model)
		runner.refMu.Lock()
		runner.unload()
		runner.refMu.Unlock()
	}
}

func (s *Scheduler) expireRunner(model *Model) {
	modelKey := schedulerModelKey(model)
	var runners []*runnerRef

	s.loadedMu.Lock()
	// Load can still be working on a backend that is visible in /api/ps
	// but has no runnerRef yet. Preserve the same key/name matching rules
	// on both sides of publication, under the same registry lock.
	loading := s.activeStatus
	loadingMatch := loading != nil && loading.model != nil && loading.expireOnReady != nil && schedulerModelKey(loading.model) == modelKey
	if runner, ok := s.loaded[modelKey]; ok {
		runners = append(runners, runner)
	} else if !loadingMatch && model != nil && model.Name != "" {
		loadingMatch = loading != nil && loading.model != nil && loading.expireOnReady != nil && loading.model.Name == model.Name
		for _, runner := range s.loaded {
			if m := runner.model.Load(); m != nil && m.Name == model.Name {
				runners = append(runners, runner)
			}
		}
	}
	if loadingMatch {
		loading.expireOnReady.Store(true)
	}
	s.loadedMu.Unlock()

	for _, runner := range runners {
		s.requestExpiration(runner)
	}
}

func (s *Scheduler) requestExpiration(runner *runnerRef) {
	// WaitUntilRunning holds refMu, potentially for minutes. Leave the
	// expiration with that startup unless it completed during the handoff.
	if status := runner.status.Load(); status != nil && status.expireOnReady != nil {
		status.expireOnReady.Store(true)
		if runner.status.Load() == status {
			return
		}
	}
	runner.refMu.Lock()
	if runner.unloaded || runner.evicting {
		runner.refMu.Unlock()
		return
	}
	runner.markExpiringLocked()
	idle := runner.refCount == 0
	runner.refMu.Unlock()
	if idle {
		s.enqueueExpiration(runner)
	}
}

// Explicit unload and OOM recovery must drain existing references.
// A concurrent health check must not renew the runner's keep-alive.
func (runner *runnerRef) markExpiringLocked() {
	runner.evicting = true
	runner.expiresAt = time.Now()
	if runner.expireTimer != nil {
		runner.expireTimer.Stop()
		runner.expireTimer = nil
	}
	runner.sessionDuration = 0
	runner.publishStatusLocked()
}

// loadedModel is a point-in-time snapshot of a loaded runner's state, safe to
// use without holding any scheduler locks.
type loadedModel struct {
	model           *Model
	runner          string
	size            int64
	sizeVRAM        int64
	contextLength   int
	expiresAt       time.Time
	sessionDuration time.Duration
	loading         bool
	llama           llm.LlamaServer
	expireOnReady   *atomic.Bool // set only on startup snapshots, independent of the HTTP request
}

type loadedRunnerSnapshot struct {
	runners    []*runnerRef
	byKey      map[string]*runnerRef
	loading    *loadedModel
	activities []*runnerActivityEntry
}

func loadedRunnerName(model *Model, runner llm.LlamaServer) string {
	name := model.Runner
	if model.IsMLX() && name == "" {
		return manifest.RunnerMLX
	}
	if llm.IsLlamaCPP(runner) {
		// The loaded process is authoritative even for legacy manifests.
		return manifest.RunnerLlamaCPP
	}
	return name
}

// The caller holds loadedMu; published registries are immutable.
func (s *Scheduler) publishLoadedSnapshotLocked() {
	snapshot := &loadedRunnerSnapshot{runners: make([]*runnerRef, 0, len(s.loaded)), byKey: make(map[string]*runnerRef, len(s.loaded)), loading: s.activeStatus}
	if s.activeActivity != nil {
		value := *s.activeActivity
		snapshot.activities = append(snapshot.activities, &value)
	}
	for key, runner := range s.loaded {
		snapshot.runners = append(snapshot.runners, runner)
		snapshot.byKey[key] = runner
		if runner.activity != nil {
			value := *runner.activity
			value.modelRef = &runner.model
			value.statusRef = &runner.status
			snapshot.activities = append(snapshot.activities, &value)
		}
	}
	s.loadedSnapshot.Store(snapshot)
}

// The caller holds refMu, or has not published this runner yet.
func (runner *runnerRef) publishStatusLocked() {
	runner.status.Store(runner.statusLocked())
}

func (runner *runnerRef) statusLocked() *loadedModel {
	status := &loadedModel{
		model: runner.model.Load(), runner: runner.runner, size: int64(runner.totalSize),
		sizeVRAM: int64(runner.vramSize), expiresAt: runner.expiresAt,
		sessionDuration: runner.sessionDuration, loading: runner.loading, llama: runner.llama,
	}
	if runner.Options != nil {
		status.contextLength = runner.Options.NumCtx
	}
	return status
}

// loadedModels returns a snapshot of the currently loaded models for status
// reporting without exposing the scheduler's internal runner bookkeeping.
func (s *Scheduler) loadedModels() []loadedModel {
	registry := s.loadedSnapshot.Load()
	if registry == nil {
		return nil
	}
	models := make([]loadedModel, 0, len(registry.runners))
	if registry.loading != nil {
		models = append(models, registry.loading.current())
	}
	for _, r := range registry.runners {
		status := r.status.Load()
		m := r.model.Load()
		if m == nil || status == nil {
			// Unloaded after the snapshot above was taken
			continue
		}
		lm := *status
		lm.model = m
		models = append(models, lm.current())
	}
	return models
}

func (status loadedModel) current() loadedModel {
	// Both backends expose local memory/context snapshots, without HTTP or
	// scheduler locks. Memory may grow while the native process is loading.
	if status.llama != nil {
		status.contextLength = status.llama.ContextLength()
		total, vram := status.llama.MemorySize()
		status.size, status.sizeVRAM = int64(total), int64(vram)
	}
	if status.expiresAt.IsZero() {
		if status.expireOnReady != nil && status.expireOnReady.Load() {
			status.sessionDuration = 0
		}
		status.expiresAt = time.Now().Add(status.sessionDuration)
	}
	return status
}
