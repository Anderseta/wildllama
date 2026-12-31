package server

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
)

// Last resort for layouts that cannot grow in place. Replay only a prefill without output.
type recoverHostKV func(context.Context, llm.LlamaServer, error) (llm.LlamaServer, error)

func hostKVFits(mem api.RuntimeMemory, system ml.SystemInfo, limit string) bool {
	capacity := mem.KVCapacityBytes
	if kv := mem.KVCommitted; kv != nil {
		if kv.GPUBytes == 0 && kv.HostBytes > 0 {
			return false // the target already uses RAM; a draft can still report GPU KV
		}
		capacity = max(capacity, kv.CapacityBytes)
	}
	if capacity == 0 || mem.GPU.KVBytes == 0 && (mem.KVCommitted == nil || mem.KVCommitted.GPUBytes == 0) {
		return false
	}
	if limit != "" {
		mib, err := strconv.ParseUint(limit, 10, 32)
		if err != nil || capacity > mib<<20 {
			return false
		}
	}
	// Check physical and commit headroom without counting swap as free RAM.
	available := system.FreeMemory
	if system.CommitLimit > 0 {
		available = min(available, system.CommitAvailable)
	}
	required := saturatingMemorySum(capacity, mem.GPU.RecurrentBytes)
	required = saturatingMemorySum(required, mem.GPU.ComputeBytes)
	return available > saturatingMemorySum(required, 768<<20)
}

func (s *Server) hostKVRecovery(m *Model, opts *api.Options, keepAlive *api.Duration, shift *bool, release context.CancelFunc, requestOpts map[string]any) recoverHostKV {
	return func(ctx context.Context, current llm.LlamaServer, err error) (llm.LlamaServer, error) {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if !llm.IsOutOfMemory(err) {
			return nil, err
		}
		policy, policyErr := api.ResolveGPUExecution(*opts)
		reporter, ok := current.(interface {
			llm.RuntimeMemoryReporter
			PrefillState() llm.PrefillState
		})
		limit, specified := opts.RunnerEnv["WILDLLAMA_KV_HOST_MIB"]
		if !specified {
			limit = os.Getenv("WILDLLAMA_KV_HOST_MIB")
		}
		if policyErr != nil || policy.Exclusive || !ok {
			return nil, err
		}
		live := reporter.PrefillState()
		fallback, changed := prefillMemoryRecovery(*opts, err, reporter.RuntimeMemory(), s.sched.getSystemInfoFn(), limit, live)
		if !changed {
			return nil, err
		}
		if effective := current.ContextLength(); effective > 0 {
			fallback.NumCtx = effective
		}
		numCtxAuto := usesAutomaticNumCtx(m, requestOpts)
		numBatchAuto := usesAutomaticNumBatch(m, requestOpts) && !shouldApplyEmbeddingBatchDefault(m, requestOpts)
		if numBatchAuto && live.Batch > 0 {
			// The original request still holds the default, even when the
			// scheduler constrained the actual launch to a smaller batch.
			fallback.NumBatch = min(fallback.NumBatch, live.Batch)
		}
		release() // the scheduler can now reclaim this request's original GPU runner
		slog.Info("recovering prefill after memory exhaustion", "model", m.Name, "context", fallback.NumCtx, "host_kv", fallback.HostKVRecovery, "batch", fallback.NumBatch, "microbatch", fallback.NumUbatch)
		// Keep the fitted window on this replay and its automatic origin for
		// later turns. Otherwise the next turn reloads the failed placement.
		next, _, _, loadErr := s.acquireInferenceRunner(ctx, m, nil, fallback, keepAlive, numCtxAuto, numBatchAuto, shift)
		if loadErr != nil {
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			return nil, fmt.Errorf("falha ao recarregar o modelo após falta de memória (%v): %w", err, loadErr)
		}
		// An ordinary follow-up may already be using this fallback.
		if next == current {
			return nil, err
		}
		return next, nil
	}
}

func prefillMemoryRecovery(opts api.Options, err error, mem api.RuntimeMemory, system ml.SystemInfo, limit string, live llm.PrefillState) (api.Options, bool) {
	if opts.HostKVRecovery || opts.OriginalUbatch != nil || !llm.IsOutOfMemory(err) {
		return opts, false
	}
	msg := strings.ToLower(err.Error())
	// ggml_cuda_alloc_buffer reports cudaMalloc's own error after exhausting
	// the workspace fallback. Other cudaMalloc errors are not evidence of OOM.
	cuda := strings.Contains(msg, "cuda error: out of memory") ||
		strings.Contains(msg, "cudamalloc failed: out of memory") ||
		strings.Contains(msg, "cuda compute pool exhausted") ||
		strings.Contains(msg, "gpu memory budget exhausted while growing compute pool") ||
		strings.Contains(msg, "gpu memory budget exhausted while growing cuda vmm compute pool")
	// A reserve warning by itself is informational. Only a denied reservation
	// or explicit KV failure warrants moving the full cache to host memory.
	kv := strings.Contains(msg, "kv growth: cannot commit ") || strings.Contains(msg, "out of memory while expanding kv") ||
		!cuda && strings.Contains(msg, "kv growth: keeping ") && strings.Contains(msg, "allocation denied:")
	if !kv && !cuda {
		return opts, false
	}
	// Preserve the previous turn's recovery when a different resource runs
	// out. Never release the runner just to request the same layout again.
	if kv && !live.HostKV && hostKVFits(mem, system, limit) {
		if live.Reduced {
			original := opts.NumUbatch
			opts.OriginalUbatch = &original
			opts.NumUbatch = live.Microbatch
		}
		opts.HostKVRecovery = true
		return opts, true
	}
	// The host-only cache reserves the full context. When that would not fit,
	// keep the incremental GPU/RAM placement and free prompt workspace instead.
	if live.Reduced || live.Microbatch <= 64 || mem.KVCommitted == nil && !mem.KVGrowthObserved && mem.GPU.KVBytes == 0 && !live.HostKV {
		return opts, false
	}
	opts.HostKVRecovery = live.HostKV
	original := opts.NumUbatch
	opts.OriginalUbatch = &original
	opts.NumUbatch = 64
	return opts, true
}

func (recover recoverHostKV) completion(ctx context.Context, runner *llm.LlamaServer, req llm.CompletionRequest, send func(llm.CompletionResponse)) error {
	output := false
	err := (*runner).Completion(ctx, req, func(r llm.CompletionResponse) {
		output = output || r.PromptProgress == nil || r.Content != "" || r.Done || r.EvalCount > 0 || len(r.Logprobs) > 0
		send(r)
	})
	if err == nil || output {
		return err
	}
	next, err := recover(ctx, *runner, err)
	if err != nil {
		return err
	}
	*runner = next // final tokenization must use the new instance
	return next.Completion(ctx, req, send)
}

func (recover recoverHostKV) chat(ctx context.Context, runner llm.LlamaServer, req llm.ChatRequest, prepared llm.PreparedChat, send func(llm.ChatResponse)) error {
	output := false
	observe := func(r llm.ChatResponse) {
		output = output || r.PromptProgress == nil || r.Message.Content != "" || r.Message.Thinking != "" || len(r.Message.ToolCalls) > 0 || r.Done || r.EvalCount > 0 || len(r.Logprobs) > 0 || r.GenerationProgress != nil
		send(r)
	}
	var err error
	if prepared != nil {
		err = prepared(ctx, observe)
	} else {
		err = runner.Chat(ctx, req, observe)
	}
	if err == nil || output {
		return err
	}
	next, err := recover(ctx, runner, err)
	if err != nil {
		return err
	}
	req.PreparedChat = "" // the old runner owned the preparation key
	return next.Chat(ctx, req, send)
}
