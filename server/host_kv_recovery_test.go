package server

import (
	"context"
	"errors"
	"testing"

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
