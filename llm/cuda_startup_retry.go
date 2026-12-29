package llm

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"runtime"
	"strings"

	"github.com/ollama/ollama/internal/cudaload"
)

const cudaModuleLoadingEnv = cudaload.ModuleLoadingEnv

func cudaModuleLoadingExplicit(extraEnvs map[string]string) bool {
	for key, value := range extraEnvs {
		if strings.EqualFold(key, cudaModuleLoadingEnv) && strings.TrimSpace(value) != "" {
			return true
		}
	}
	return cudaload.HasExplicitModuleLoading(os.Environ())
}

func (s *llamaServerRunner) shouldRetryCUDAEagerModuleLoading(ctx context.Context, loadErr error, goos string) bool {
	if goos != "windows" || loadErr == nil || ctx.Err() != nil || s.loadReady || s.cudaModuleLoadingRetried ||
		errors.Is(loadErr, context.Canceled) || errors.Is(loadErr, context.DeadlineExceeded) || cudaModuleLoadingExplicit(s.launch.extraEnvs) {
		return false
	}
	usesCUDA := false
	for _, device := range s.launch.gpus {
		usesCUDA = usesCUDA || strings.EqualFold(device.Library, "CUDA")
	}
	message := loadErr.Error()
	lower := strings.ToLower(message)
	if strings.Contains(lower, "cuda error") || strings.Contains(lower, "cudaerror") {
		return usesCUDA && cudaload.IsSharedObjectInitFailure(message)
	}
	return usesCUDA && cudaload.IsSharedObjectInitFailure(s.lastErrMsg())
}

// The restart callback is the same startProcess used by normal startup. Keeping
// that boundary explicit lets the lifecycle be exercised with a fake child,
// without loading a model or a CUDA library in tests.
func (s *llamaServerRunner) retryWithCUDAEagerModuleLoading(ctx context.Context, loadErr error, restart func() error) (bool, error) {
	if !s.shouldRetryCUDAEagerModuleLoading(ctx, loadErr, runtime.GOOS) {
		return false, nil
	}
	s.cudaModuleLoadingRetried = true
	slog.Warn("llama-server CUDA module initialization failed; retrying startup once with eager module loading",
		"model", s.modelPath, "error", loadErr)
	if err := s.stopProcess(); err != nil {
		return false, fmt.Errorf("llama-server startup failed before CUDA_MODULE_LOADING=EAGER retry: %w; stopping failed child: %v", loadErr, err)
	}
	s.resetLoadAccounting()
	if err := ctx.Err(); err != nil {
		return false, fmt.Errorf("CUDA_MODULE_LOADING=EAGER startup retry cancelled before restart: %w", err)
	}
	// Child-local only. Preserve model, context, sampling, layer/fit settings,
	// GPU selection and all other environment entries; never mutate the parent.
	env := cloneStringMap(s.launch.extraEnvs)
	for key := range env {
		if strings.EqualFold(key, cudaModuleLoadingEnv) {
			delete(env, key)
		}
	}
	env[cudaModuleLoadingEnv] = "EAGER"
	// RuntimeMemory reads the launch configuration while loading.
	s.memoryMu.Lock()
	s.launch.extraEnvs = env
	s.memoryMu.Unlock()
	if err := ctx.Err(); err != nil {
		return false, fmt.Errorf("CUDA_MODULE_LOADING=EAGER startup retry cancelled before restart: %w", err)
	}
	if err := restart(); err != nil {
		return false, fmt.Errorf("llama-server startup failed before CUDA_MODULE_LOADING=EAGER retry: %w; starting replacement child: %v", loadErr, err)
	}
	return true, nil
}

func (s *llamaServerRunner) waitUntilRunningWithStartupRetries(ctx context.Context, wait func(context.Context) error, restart func() error) error {
	lastRetry := ""
	for {
		err := wait(ctx)
		if ctx.Err() != nil {
			return fmt.Errorf("llama-server startup cancelled: %w", ctx.Err())
		}
		// A stale probe or terminal shutdown takes precedence over any
		// retryable diagnostic still buffered from the previous child.
		if _, _, _, closed := s.processSnapshot(); closed || errors.Is(err, errRunnerClosed) {
			return errRunnerClosed
		}
		if err == nil {
			s.loadReady = true
			return nil
		}
		// EAGER is one startup workaround, not an escalating recovery loop. In
		// particular its failure cannot trigger a new CPU/projector fallback.
		if lastRetry == "CUDA_MODULE_LOADING=EAGER" {
			return fmt.Errorf("llama-server startup failed after CUDA_MODULE_LOADING=EAGER retry: %w", err)
		}
		retried, retryErr := s.retryWithCUDAEagerModuleLoading(ctx, err, restart)
		if retryErr != nil {
			return retryErr
		}
		if retried {
			lastRetry = "CUDA_MODULE_LOADING=EAGER"
			continue
		}
		// Preserve the pre-existing projector-OOM workaround. Each workaround
		// has its own once flag, so startup attempts remain bounded.
		retried, retryErr = s.retryWithMMProjCPUOffload(ctx, err, restart)
		if retryErr != nil {
			return retryErr
		}
		if retried {
			lastRetry = "projector CPU offload"
			continue
		}
		if lastRetry != "" {
			return fmt.Errorf("llama-server startup failed after %s retry: %w", lastRetry, err)
		}
		return err
	}
}
