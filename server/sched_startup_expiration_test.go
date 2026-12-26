package server

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
	"github.com/stretchr/testify/require"
)

func TestSchedulerExpirationDuringStartup(t *testing.T) {
	for _, tc := range []struct {
		stage, target string
		wantExpiry    bool
	}{
		{"load", "key", true},
		{"load", "name", true},
		{"load", "oom", true},
		{"load", "unrelated", false},
		{"ready", "key", true},
		{"ready", "oom", true},
	} {
		t.Run(tc.stage+"/"+tc.target, func(t *testing.T) {
			ctx, stop := context.WithCancel(t.Context())
			s, backend, req := loadingStatusFixture(t, tc.stage == "load")
			done := make(chan struct{})
			go func() {
				defer close(done)
				s.processCompleted(ctx)
			}()
			t.Cleanup(func() {
				backend.unblock()
				backend.cancel()
				stop()
				<-done
				s.unloadAllRunners()
			})
			expired := make(chan struct{})
			go func() {
				defer close(expired)
				switch tc.target {
				case "key":
					s.expireRunner(&Model{ModelPath: backend.modelPath})
				case "name":
					s.expireRunner(&Model{Name: req.model.Name, ModelPath: "replaced"})
				case "oom":
					s.expireRunnersForRuntimeOOM(&Model{}, errors.New("out of memory"))
				case "unrelated":
					s.expireRunner(&Model{Name: "other", ModelPath: "other"})
				}
			}()
			select {
			case <-expired:
			case <-time.After(time.Second):
				backend.unblock()
				<-expired
				t.Fatal("unload blocked behind readiness")
			}
			status := s.loadedModels()
			require.Len(t, status, 1)
			require.True(t, status[0].loading)
			require.Equal(t, tc.wantExpiry, status[0].sessionDuration == 0)
			backend.unblock()
			var runner *runnerRef
			select {
			case runner = <-req.successCh:
			case err := <-req.errCh:
				t.Fatal(err)
			case <-time.After(time.Second):
				t.Fatal("unload interrupted the original request")
			}
			require.False(t, backend.closed.Load())
			require.Equal(t, tc.wantExpiry, runner.needsReload(ctx, req), "a draining runner must reject new references")
			backend.cancel()
			if tc.wantExpiry {
				select {
				case <-s.unloadedCh:
					require.True(t, backend.closed.Load())
					require.Empty(t, s.loadedModels())
				case <-time.After(time.Second):
					t.Fatal("the runner outlived its last request despite explicit expiration")
				}
			} else {
				require.Eventually(t, func() bool {
					status := runner.status.Load()
					return status != nil && !status.expiresAt.IsZero() && status.sessionDuration == time.Hour
				}, time.Second, time.Millisecond)
			}
		})
	}
}

type expiringRetryRunner struct {
	*mockLlm
	expire func()
}

func (r *expiringRetryRunner) Load(context.Context, ml.SystemInfo, []ml.DeviceInfo, bool) ([]ml.DeviceID, error) {
	if r.expire != nil {
		r.expire()
		r.expire = nil
		return nil, r.loadErr
	}
	return nil, nil
}

func TestSchedulerExpirationSurvivesLoadRetry(t *testing.T) {
	t.Setenv("OLLAMA_GPU_OVERHEAD", "17179869184") // CPU-only retries have no device budget
	for _, cause := range []error{llm.ErrLoadRequiredFull, errors.New("out of memory")} {
		t.Run(cause.Error(), func(t *testing.T) {
			ctx, stop := context.WithCancel(t.Context())
			defer stop()
			s := InitScheduler(ctx)
			defer s.unloadAllRunners()
			scenario := newScenarioRequestWithContext(t, ctx, "retry", 1, &api.Duration{Duration: time.Hour}, nil, 8192)
			defer scenario.ctxDone()
			req := scenario.req
			req.numCtxAuto, req.opts.NumCtx, req.opts.NumGPU = true, 8192, 0
			first := &expiringRetryRunner{mockLlm: scenario.srv, expire: func() { s.expireRunner(req.model) }}
			first.modelPath, first.loadErr = req.model.ModelPath, cause
			created := 0
			s.newServerFn = func(_ ml.SystemInfo, _ []ml.DeviceInfo, path string, _ *gguf.Model, _, _ []string, opts api.Options, _ int, _ llm.LlamaServerConfig) (llm.LlamaServer, error) {
				created++
				if created == 1 {
					return first, nil
				}
				return &mockLlm{modelPath: path, contextLength: opts.NumCtx}, nil
			}
			require.True(t, s.load(req, ml.SystemInfo{}, nil, true))
			require.False(t, s.load(req, ml.SystemInfo{}, nil, false))
			select {
			case runner := <-req.successCh:
				require.Zero(t, runner.status.Load().sessionDuration)
				require.True(t, runner.needsReload(ctx, req))
			case err := <-req.errCh:
				t.Fatal(err)
			case <-time.After(time.Second):
				t.Fatal("no retry result")
			}
			if errors.Is(cause, llm.ErrLoadRequiredFull) {
				require.Equal(t, 1, created, "full-fit retry resumes the same backend")
			} else {
				require.Equal(t, 2, created, "OOM retry constructs a replacement")
				require.True(t, first.closeCalled.Load())
			}
		})
	}
}
