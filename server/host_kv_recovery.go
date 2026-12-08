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

func (s *Server) hostKVRecovery(m *Model, opts *api.Options, keepAlive *api.Duration, shift *bool, release context.CancelFunc) recoverHostKV {
	return func(ctx context.Context, current llm.LlamaServer, err error) (llm.LlamaServer, error) {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if !llm.IsOutOfMemory(err) || !(strings.Contains(err.Error(), "KV growth: cannot commit ") || strings.Contains(err.Error(), "KV growth: keeping ")) {
			return nil, err
		}
		policy, policyErr := api.ResolveGPUExecution(*opts)
		reporter, ok := current.(llm.RuntimeMemoryReporter)
		limit, specified := opts.RunnerEnv["WILDLLAMA_KV_HOST_MIB"]
		if !specified {
			limit = os.Getenv("WILDLLAMA_KV_HOST_MIB")
		}
		if policyErr != nil || policy.Exclusive || opts.HostKVRecovery || !ok || !hostKVFits(reporter.RuntimeMemory(), s.sched.getSystemInfoFn(), limit) {
			return nil, err
		}
		fallback := *opts
		fallback.NumCtx = current.ContextLength()
		fallback.HostKVRecovery = true
		release() // the scheduler can now reclaim this request's original GPU runner
		slog.Info("reloading model with KV in host RAM after CUDA prefill exhaustion", "model", m.Name, "context", fallback.NumCtx)
		next, _, _, loadErr := s.acquireInferenceRunner(ctx, m, fallback, keepAlive, false, false, shift)
		if loadErr != nil {
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			return nil, fmt.Errorf("falha ao recarregar o cache KV na RAM: %w", loadErr)
		}
		return next, nil
	}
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
