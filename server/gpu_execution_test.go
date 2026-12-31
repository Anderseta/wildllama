package server

import (
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/types/model"
)

func TestSchedulerNativeCPUPlacementBeforeDiscovery(t *testing.T) {
	t.Setenv("OLLAMA_MAX_QUEUE", "3")
	t.Setenv("LLAMA_ARG_N_GPU_LAYERS", "0")
	for _, tc := range []struct {
		name, format string
		layers       int
		env          map[string]string
		want         int
	}{
		{"inherited", "gguf", -1, nil, 0},
		{"cleared", "gguf", -1, map[string]string{"LLAMA_ARG_N_GPU_LAYERS": ""}, -1},
		{"explicit", "gguf", 12, nil, 12},
		{"profile", "gguf", -1, map[string]string{"LLAMA_ARG_N_GPU_LAYERS": "0"}, 0},
		{"mlx", "safetensors", -1, nil, -1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := InitScheduler(t.Context())
			opts := api.DefaultOptions()
			opts.NumGPU, opts.RunnerEnv = tc.layers, tc.env
			m := &Model{ModelPath: "fixture", Config: model.ConfigV2{ModelFormat: tc.format}}
			_, failure := s.getRunner(t.Context(), m, opts, nil, false, false, nil)
			select {
			case queued := <-s.pendingReqCh:
				if queued.opts.NumGPU != tc.want {
					t.Fatalf("queued num_gpu %d, want %d", queued.opts.NumGPU, tc.want)
				}
			case err := <-failure:
				t.Fatal(err)
			default:
				t.Fatal("request not queued")
			}
		})
	}
}

func TestGPUExclusiveSchedulingPreservesContextAndMmap(t *testing.T) {
	opts := api.DefaultOptions()
	enabled := true
	opts.GPUExclusive = &enabled
	opts.NumCtx = 131072
	req := &LlmRequest{opts: opts, numCtxAuto: true}
	if _, _, _, _, _, retry := req.reduceAutoNumCtxForLoadOOM(nil, llm.DraftPlan{}, 1, true, ml.SystemInfo{}, nil, opts); retry {
		t.Fatal("GPU-exclusive OOM reduced context")
	}
	if req.opts.NumCtx != 131072 {
		t.Fatal("context changed")
	}
	s := &Scheduler{}
	got := s.applyLlamaServerMmapDefaults(req, opts, ml.SystemInfo{}, nil, 0, 0, 0)
	if got.UseMMap == nil || !*got.UseMMap {
		t.Fatal("strict GPU mode disabled demand-paged weights")
	}
	if req.opts.NumCtx != 131072 {
		t.Fatal("mmap setup changed context")
	}
}

func TestGPUExclusiveDiscoveryRejectsCPUWithoutLaunching(t *testing.T) {
	opts := api.DefaultOptions()
	enabled := true
	opts.GPUExclusive = &enabled
	request := &LlmRequest{ctx: t.Context(), model: &Model{}, opts: opts, errCh: make(chan error, 1)}
	if (&Scheduler{}).load(request, ml.SystemInfo{}, nil, false) {
		t.Fatal("requested retry instead of rejecting missing CUDA")
	}
	select {
	case err := <-request.errCh:
		if err == nil {
			t.Fatal("missing CUDA was not an error")
		}
	default:
		t.Fatal("no rejection was delivered")
	}
}
