package server

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

type kvTestRunner struct {
	llm.LlamaServer
	run func(llm.ChatRequest, func(llm.ChatResponse)) error
}

func (r *kvTestRunner) Chat(_ context.Context, req llm.ChatRequest, send func(llm.ChatResponse)) error {
	return r.run(req, send)
}

func TestHostKVReplayStopsAtFirstModelOutput(t *testing.T) {
	failure := errors.New("out of memory")
	for _, test := range []struct {
		name   string
		frame  llm.ChatResponse
		replay bool
	}{
		{"prefill", llm.ChatResponse{PromptProgress: &api.PromptProgress{Processed: 12}}, true},
		{"content", llm.ChatResponse{Message: api.Message{Content: "partial"}}, false},
		{"tool", llm.ChatResponse{Message: api.Message{ToolCalls: []api.ToolCall{{}}}}, false},
		{"thinking", llm.ChatResponse{Message: api.Message{Thinking: "partial"}}, false},
		{"generation", llm.ChatResponse{PromptProgress: &api.PromptProgress{}, GenerationProgress: &api.GenerationProgress{}}, false},
		{"sampled", llm.ChatResponse{PromptProgress: &api.PromptProgress{}, EvalCount: 1}, false},
		{"probabilities", llm.ChatResponse{PromptProgress: &api.PromptProgress{}, Logprobs: []llm.Logprob{{}}}, false},
		{"done", llm.ChatResponse{Done: true}, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			reloads, secondCalls := 0, 0
			var retry recoverHostKV = func(_ context.Context, _ llm.LlamaServer, err error) (llm.LlamaServer, error) {
				if err != failure {
					t.Fatal(err)
				}
				reloads++
				return &kvTestRunner{run: func(req llm.ChatRequest, send func(llm.ChatResponse)) error {
					secondCalls++
					if req.PreparedChat != "" || len(req.Messages) != 1 || req.Messages[0].Content != "test" {
						t.Fatal("retry lost request or reused a stale native key")
					}
					return failure
				}}, nil
			}
			err := retry.chat(t.Context(), nil, llm.ChatRequest{Messages: []api.Message{{Role: "user", Content: "test"}}, PreparedChat: "old"}, func(_ context.Context, send func(llm.ChatResponse)) error { send(test.frame); return failure }, func(llm.ChatResponse) {})
			if err != failure || reloads != secondCalls || (reloads == 1) != test.replay {
				t.Fatalf("unexpected replay: reloads=%d calls=%d err=%v", reloads, secondCalls, err)
			}
		})
	}
}

func TestHostKVChecksPhysicalAndCommitHeadroom(t *testing.T) {
	mem := api.RuntimeMemory{GPU: api.RuntimeMemoryBuffers{KVBytes: 4 << 20, RecurrentBytes: 64 << 20}, KVCommitted: &api.RuntimeKVCommitment{CapacityBytes: 2 << 30}}
	for _, limit := range []string{"0", "2047", "invalid", "2048"} {
		if hostKVFits(mem, ml.SystemInfo{FreeMemory: 8 << 30}, limit) != (limit == "2048") {
			t.Fatalf("wrong KV RAM limit admission: %q", limit)
		}
	}
	for _, test := range []struct {
		free, commit uint64
		want         bool
	}{{6 << 30, 6 << 30, true}, {1 << 30, 6 << 30, false}, {6 << 30, 1 << 30, false}, {6 << 30, 0, false}} {
		if hostKVFits(mem, ml.SystemInfo{FreeMemory: test.free, CommitLimit: 8 << 30, CommitAvailable: test.commit}, "") != test.want {
			t.Fatalf("free=%d commit=%d", test.free, test.commit)
		}
	}
}

func TestPrefillRecoveryUsesSmallerWorkspaceWhenWholeCacheCannotFit(t *testing.T) {
	opts := api.DefaultOptions()
	opts.NumCtx, opts.NumBatch, opts.NumUbatch = 204800, 512, 256
	mem := api.RuntimeMemory{KVGrowthObserved: true, KVCommitted: &api.RuntimeKVCommitment{GPUBytes: 2 << 30, HostBytes: 126 << 20, CapacityBytes: 6400 << 20}}
	system := ml.SystemInfo{FreeMemory: 15 << 30, CommitLimit: 32 << 30, CommitAvailable: 420 << 20}
	for _, message := range []string{
		"KV growth: cannot commit 59904 cells within GPU and host memory budgets",
		"Out of memory while expanding KV cache within GPU and host memory budgets.",
		"chat stream ended without a completion marker: CUDA error: out of memory",
		"Compute error.\nggml_cuda_alloc_buffer: allocating 512.00 MiB on device 0: cudaMalloc failed: out of memory",
	} {
		next, ok := prefillMemoryRecovery(opts, errors.New(message), mem, system, "", llm.PrefillState{Microbatch: 256})
		if !ok || next.NumCtx != opts.NumCtx || next.NumBatch != 512 || next.NumUbatch != 64 || next.HostKVRecovery || *next.OriginalUbatch != 256 {
			t.Fatalf("%s: invalid bounded recovery %+v", message, next.Runner)
		}
		if _, again := prefillMemoryRecovery(next, errors.New(message), mem, system, "", llm.PrefillState{Microbatch: 64, Reduced: true}); again {
			t.Fatal("same failed fallback must not repeat")
		}
		model := &Model{}
		r := &runnerRef{Options: &next, llama: &kvTestRunner{}}
		r.model.Store(model)
		req := &LlmRequest{model: model, opts: opts}
		if !r.matchesRequestLocked(req) {
			t.Fatal("ordinary follow-up lost the recovered cache")
		}
		req.opts.NumUbatch = 128
		if r.matchesRequestLocked(req) {
			t.Fatal("different profile reused fallback")
		}
	}
	for _, message := range []string{"model compute failed: Compute error.", "cudaMalloc failed: invalid argument"} {
		if _, ok := prefillMemoryRecovery(opts, errors.New(message), mem, system, "", llm.PrefillState{Microbatch: 256}); ok {
			t.Fatalf("unrelated compute error replayed: %s", message)
		}
	}
}

func TestPrefillRecoveryPreservesLivePlacementAcrossTurns(t *testing.T) {
	opts := api.DefaultOptions()
	opts.NumCtx, opts.NumBatch, opts.NumUbatch = 65536, 512, 0
	mem := api.RuntimeMemory{GPU: api.RuntimeMemoryBuffers{KVBytes: 1 << 30}, KVCapacityBytes: 2 << 30}
	system := ml.SystemInfo{FreeMemory: 12 << 30}
	kv := errors.New("KV growth: cannot commit 10240 cells within GPU and host memory budgets")
	const warning = "KV growth: keeping 128 MiB for measured transient allocations\n"
	withWarning := llm.PrefillState{Microbatch: 512}
	if _, ok := prefillMemoryRecovery(opts, errors.New(warning+"cudaMalloc failed: invalid argument"), mem, system, "", withWarning); ok {
		t.Fatal("margin warning was mistaken for a KV failure")
	}
	denial := errors.New(warning + "ggml_cuda_memory_reservation: GPU 0 allocation denied: request 2.00 MiB")
	if next, ok := prefillMemoryRecovery(opts, denial, mem, system, "", withWarning); !ok || !next.HostKVRecovery {
		t.Fatal("denied KV reservation lost the host recovery path")
	}
	for _, message := range []string{
		"GPU memory budget exhausted while growing compute pool",
		"GPU memory budget exhausted while growing CUDA VMM compute pool",
		warning + "CUDA compute pool exhausted its device and host memory budgets",
		warning + "ggml_cuda_alloc_buffer: allocating 512.00 MiB on device 0: cudaMalloc failed: out of memory",
	} {
		err := errors.New(message)
		for _, onHost := range []bool{true, false} {
			live := llm.PrefillState{Microbatch: 512, HostKV: onHost}
			next, ok := prefillMemoryRecovery(opts, err, mem, system, "", live)
			if !ok || next.HostKVRecovery != onHost || next.NumUbatch != 64 || next.NumCtx != opts.NumCtx || next.OriginalUbatch == nil || *next.OriginalUbatch != 0 {
				t.Fatalf("compute fallback changed placement or context: %s %+v", message, next.Runner)
			}
			live.Microbatch, live.Reduced = 64, true
			if _, ok := prefillMemoryRecovery(opts, err, mem, system, "", live); ok {
				t.Fatal("follow-up with original profile retried an identical layout")
			}
		}
	}
	live := llm.PrefillState{Microbatch: 64, Reduced: true}
	if _, ok := prefillMemoryRecovery(opts, kv, mem, system, "1024", live); ok {
		t.Fatal("recovery exceeded host limit")
	}
	next, ok := prefillMemoryRecovery(opts, kv, mem, system, "2048", live)
	if !ok || !next.HostKVRecovery || next.NumUbatch != 64 || next.OriginalUbatch == nil || *next.OriginalUbatch != 0 {
		t.Fatalf("KV fallback lost previous microbatch reduction: %+v", next.Runner)
	}
	model := &Model{}
	r := &runnerRef{Options: &next, llama: &kvTestRunner{}}
	r.model.Store(model)
	if !r.matchesRequestLocked(&LlmRequest{model: model, opts: opts}) {
		t.Fatal("unchanged profile did not reuse combined recovery")
	}
	live.HostKV = true
	if _, ok := prefillMemoryRecovery(opts, kv, mem, system, "2048", live); ok {
		t.Fatal("exhausted both recovery options")
	}
}

func TestHostKVPlacementIsReusedUntilUnload(t *testing.T) {
	opts := api.DefaultOptions()
	m := &Model{}
	r := &runnerRef{Options: &opts, llama: &kvTestRunner{}}
	r.model.Store(m)
	req := &LlmRequest{model: m, opts: opts}
	req.opts.HostKVRecovery = true
	if r.matchesRequestLocked(req) {
		t.Fatal("recovery reused the same GPU KV")
	}
	opts.HostKVRecovery = true
	req.opts.HostKVRecovery = false
	if !r.matchesRequestLocked(req) {
		t.Fatal("ordinary follow-up discarded host KV placement")
	}
	req.opts.NumBatch++
	if r.matchesRequestLocked(req) {
		t.Fatal("a profile change must still reload")
	}
}

type recoveringKVRunner struct {
	kvTestRunner
	context int
}

func (r *recoveringKVRunner) ContextLength() int { return r.context }
func (r *recoveringKVRunner) RuntimeMemory() api.RuntimeMemory {
	return api.RuntimeMemory{KVCapacityBytes: 2 << 30, GPU: api.RuntimeMemoryBuffers{KVBytes: 1 << 30}}
}
func (*recoveringKVRunner) PrefillState() llm.PrefillState {
	return llm.PrefillState{Batch: 256, Microbatch: 256}
}

func TestRecoveryKeepsAutomaticContextForNextTurn(t *testing.T) {
	t.Setenv("WILDLLAMA_KV_HOST_MIB", "2048")
	t.Setenv("OLLAMA_CONTEXT_LENGTH", "0")
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	s := &Server{sched: InitScheduler(ctx)}
	s.sched.getSystemInfoFn = func() ml.SystemInfo { return ml.SystemInfo{FreeMemory: 8 << 30} }
	opts := api.DefaultOptions()
	opts.NumCtx = 65536
	m := &Model{}
	// The first load already reduced an automatic context to fit.
	current := &recoveringKVRunner{context: 32768}
	failure := errors.New("KV growth: cannot commit 10240 cells within GPU and host memory budgets")
	recover := s.hostKVRecovery(m, &opts, nil, nil, func() {}, nil)
	done := make(chan error, 1)
	go func() {
		_, err := recover(ctx, current, failure)
		done <- err
	}()
	select {
	case req := <-s.sched.pendingReqCh:
		if req.opts.NumBatch != 256 || !req.numBatchAuto {
			t.Errorf("recovery lost the constrained automatic batch: batch=%d auto=%t", req.opts.NumBatch, req.numBatchAuto)
		}
		req.applyAutomaticGenerationBatch(true, 32768, 1<<30, ml.SystemInfo{FreeMemory: 16 << 30}, nil, req.opts)
		if req.opts.NumBatch != 256 {
			t.Errorf("recovery enlarged a constrained batch after memory exhaustion: %d", req.opts.NumBatch)
		}
		if !req.opts.HostKVRecovery || req.opts.NumCtx != current.context {
			t.Fatalf("incorrect replay context: %+v", req.opts.Runner)
		}
		loaded := &runnerRef{llama: &recoveringKVRunner{context: current.context}, Options: &req.opts, numCtxAuto: req.numCtxAuto, numBatchAuto: req.numBatchAuto}
		loaded.model.Store(m)
		req.successCh <- loaded
		if err := <-done; err != nil {
			t.Fatal(err)
		}
		next := &LlmRequest{model: m, opts: opts, numCtxAuto: true, numBatchAuto: true}
		if !loaded.matchesRequestLocked(next) {
			t.Error("next turn discarded the recovered automatic context")
		}
		next.numBatchAuto = false
		if loaded.matchesRequestLocked(next) {
			t.Error("an explicit larger batch reused the recovered batch")
		}
		next.numBatchAuto = true
		next.numCtxAuto = false
		if loaded.matchesRequestLocked(next) {
			t.Error("an explicit larger context reused the recovered context")
		}
		next.opts.HostKVRecovery, next.numCtxAuto = true, true
		if loaded.matchesRequestLocked(next) {
			t.Error("recovery reused a different context than the one used to prepare the prompt")
		}
		if _, _, _, _, _, ok := req.reduceAutoNumCtxForLoadOOM(nil, llm.DraftPlan{}, 1, true, ml.SystemInfo{}, nil, req.opts); ok {
			t.Error("recovery truncated an already prepared prompt")
		}
	case err := <-done:
		t.Fatal("recovery failed to request a reload", err)
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
}
