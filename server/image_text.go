package server

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

var errImageResidentOnly = &api.StatusError{StatusCode: 503, Status: "503 Service Unavailable", ErrorMessage: "An image job is sharing the GPU. Only unchanged, already resident text models can run; retry after the image job finishes."}

type imageTextState struct {
	model                    *Model
	options                  api.Options
	duration                 time.Duration
	numCtxAuto, numBatchAuto bool
	useMMapAuto              bool
	shift                    bool
}

func imageOptionCopy[T any](p *T) *T {
	if p == nil {
		return nil
	}
	return new(*p)
}

// This is an internal resume, not a new API request. A JSON round-trip
// drops the host KV placement and original microbatch after OOM recovery.
func snapshotImageOptions(o api.Options) api.Options {
	o.RunnerEnv = maps.Clone(o.RunnerEnv)
	o.Stop = slices.Clone(o.Stop)
	o.OriginalUbatch = imageOptionCopy(o.OriginalUbatch)
	o.KVCacheInitialTokens = imageOptionCopy(o.KVCacheInitialTokens)
	o.MOERuntime = imageOptionCopy(o.MOERuntime)
	o.GPUExclusive = imageOptionCopy(o.GPUExclusive)
	o.GPUDiagnostics = imageOptionCopy(o.GPUDiagnostics)
	o.GPUVRAMLimitMiB = imageOptionCopy(o.GPUVRAMLimitMiB)
	o.MoeRAMLimitMiB = imageOptionCopy(o.MoeRAMLimitMiB)
	o.MainGPU = imageOptionCopy(o.MainGPU)
	o.UseMMap = imageOptionCopy(o.UseMMap)
	o.BackendSampling = imageOptionCopy(o.BackendSampling)
	o.SpeculativeAdaptive = imageOptionCopy(o.SpeculativeAdaptive)
	o.ReasoningBudget = imageOptionCopy(o.ReasoningBudget)
	return o
}

type imageTextBackend interface {
	Suspend(context.Context) ([]imageTextState, error)
	Restore(context.Context, []imageTextState) []string
	FreeVRAM(context.Context) (uint64, error)
}

type schedulerImageText struct{ server *Server }

func (b *schedulerImageText) Suspend(ctx context.Context) ([]imageTextState, error) {
	if b.server.sched == nil {
		return nil, nil
	}
	scheduler := b.server.sched
	ctx, cancel := scheduler.operationContext(ctx)
	defer cancel()
	// Cancellation releases the HTTP reader before native Load/Close necessarily
	// finishes. Wait for construction, unpublished loaders and cleanup as well.
	if err := waitForImageTextLoaders(ctx, scheduler); err != nil {
		return nil, err
	}
	registry := scheduler.loadedSnapshot.Load()
	if registry == nil {
		return nil, nil
	}
	var saved []imageTextState
	var retiring []*runnerRef
	for _, runner := range registry.runners {
		if !runner.waitForIdle(ctx, ctx) {
			return saved, ctx.Err()
		}
		if !runner.refMu.lockContext(ctx, ctx) {
			return saved, ctx.Err()
		}
		if runner.unloaded || runner.model.Load() == nil || runner.Options == nil {
			runner.refMu.Unlock()
			continue
		}
		state := imageTextState{model: runner.model.Load(), options: snapshotImageOptions(*runner.Options), duration: runner.sessionDuration,
			numCtxAuto: runner.numCtxAuto, numBatchAuto: runner.numBatchAuto, useMMapAuto: runner.useMMapAuto, shift: runner.contextShift}
		if native, ok := runner.llama.(interface{ SaveImageHandoff(context.Context) }); ok && state.duration != 0 && !runner.evicting {
			native.SaveImageHandoff(ctx)
		}
		runner.refMu.Unlock()
		expiration, ok := scheduler.claimIdleExpiration(ctx, ctx, runner)
		if !ok {
			return saved, ctx.Err()
		}
		if expiration == claimedExpiration {
			saved = append(saved, state)
		}
		if expiration != noExpiration {
			retiring = append(retiring, runner)
		}
	}
	// A PID can be reused or unavailable. Only wait for the original instance.
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()
	for {
		remaining := false
		current := scheduler.loadedSnapshot.Load()
		if current != nil {
			for _, runner := range retiring {
				if current.byKey[runner.modelKey] == runner {
					remaining = true
					break
				}
			}
		}
		if !remaining && scheduler.imageLoads.Load() == 0 {
			return saved, nil
		}
		select {
		case <-ctx.Done():
			return saved, ctx.Err()
		case <-ticker.C:
		}
	}
}

func waitForImageTextLoaders(ctx context.Context, scheduler *Scheduler) error {
	ticker := time.NewTicker(25 * time.Millisecond)
	defer ticker.Stop()
	for {
		registry := scheduler.loadedSnapshot.Load()
		loading := registry != nil && registry.loading != nil
		if registry != nil {
			for _, runner := range registry.runners {
				if status := runner.status.Load(); status != nil && status.loading {
					loading = true
					break
				}
			}
		}
		if scheduler.imageLoads.Load() == 0 && !loading && scheduler.loadedSnapshot.Load() == registry {
			return ctx.Err()
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:
		}
	}
}

// A download, profile edit or deletion can finish while media owns the GPU.
// Restore only the original selection. A sibling may change independently.
func (state imageTextState) restoreModel() (*Model, error) {
	m := state.model
	if m == nil {
		return nil, errors.New("missing suspended model")
	}
	if m.selectedDigest() != "" {
		current, err := manifest.ParseNamedManifestForRunner(model.ParseName(m.Name), m.runnerSelection)
		if err != nil {
			return nil, fmt.Errorf("cannot resolve suspended model: %w", err)
		}
		if !manifest.SameDigest(current.SelectedDigest(), m.selectedDigest()) || current.SelectedRunner() != m.Runner {
			return nil, errors.New("model changed during media generation, load the new profile on the next request")
		}
	}
	// A local draft may have been updated or removed while text was idle.
	return resolveProfileDrafter(m, state.options)
}

func (b *schedulerImageText) Restore(ctx context.Context, states []imageTextState) []string {
	if b.server.sched == nil {
		return nil
	}
	ctx, stop := b.server.sched.operationContext(ctx)
	defer stop()
	var failures []string
	for _, state := range states {
		// An explicit keep_alive=0 means the original caller wanted no idle
		// residency. The next normal text request still loads it on demand.
		if state.duration == 0 {
			continue
		}
		if err := ctx.Err(); err != nil {
			failures = append(failures, err.Error())
			break
		}
		model, err := state.restoreModel()
		if err != nil {
			if state.model != nil {
				err = fmt.Errorf("%s: %w", state.model.Name, err)
			}
			failures = append(failures, err.Error())
			continue
		}
		loadCtx, cancel := context.WithCancel(ctx)
		keep := &api.Duration{Duration: state.duration}
		shift := state.shift
		success, failed := b.server.sched.getRunnerWithMmapOrigin(loadCtx, model, state.options, keep, state.numCtxAuto, state.numBatchAuto, &shift, state.useMMapAuto)
		select {
		case <-success:
		case err := <-failed:
			if err != nil {
				failures = append(failures, fmt.Sprintf("%s: %v", state.model.Name, err))
			}
		case <-loadCtx.Done():
			failures = append(failures, fmt.Sprintf("%s: %v", state.model.Name, loadCtx.Err()))
		}
		cancel()
		if ctx.Err() != nil {
			break
		}
	}
	return failures
}

func (b *schedulerImageText) FreeVRAM(ctx context.Context) (uint64, error) {
	if b.server.sched != nil {
		if err := waitForImageTextLoaders(ctx, b.server.sched); err != nil {
			return 0, err
		}
	}
	// Fresh driver observation is independent of text's per-runner quota. It
	// includes other programs and is not a reservation or process hard limit.
	devices := discover.GPUDevices(ctx, nil)
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	device, found := imageCUDADevice(devices)
	if !found {
		return 0, errors.New("no CUDA device with observable free VRAM is available")
	}
	return device.FreeMemory, nil
}

// WildImage always opens cuda0 in its inherited visibility mask. The text
// scheduler can reorder devices, or renumber the remaining ones after it
// filters an incompatible card. Use the original backend ordinal when known.
func imageCUDADevice(devices []ml.DeviceInfo) (ml.DeviceInfo, bool) {
	var fallback ml.DeviceInfo
	found := false
	for _, device := range devices {
		if !strings.EqualFold(device.Library, "CUDA") {
			continue
		}
		name := strings.ToUpper(device.Name)
		if name == "CUDA0" {
			return device, true
		}
		if ordinal, ok := strings.CutPrefix(name, "CUDA"); ok && ordinal != "" && strings.Trim(ordinal, "0123456789") == "" {
			continue
		}
		if !found || device.FreeMemory < fallback.FreeMemory {
			fallback, found = device, true
		}
	}
	return fallback, found
}
