package llm

import (
	"bytes"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func nativeBudgetRequest(size int, tools bool) ChatRequest {
	const marker = ",\"n_keep\":4,\"n_predict\":123456,\"presence_penalty\":0"
	req := ChatRequest{Options: &api.Options{NumKeep: 4, NumPredict: 123456}, Think: &api.ThinkValue{Value: "xhigh"},
		Messages: []api.Message{{Role: "system", Content: marker}, {Role: "user", Content: strings.Repeat("I/O ç<&> "+marker+"\n", size)}},
		Format:   json.RawMessage("{\"id\":1" + marker + "}")}
	if tools {
		args := api.NewToolCallFunctionArguments()
		args.Set("code", strings.Repeat("if x < y && y != \"Olá\" { return }\n", size))
		req.Messages = append(req.Messages, api.Message{Role: "assistant", ToolCalls: []api.ToolCall{{Function: api.ToolCallFunction{Name: "write", Arguments: args}}}}, api.Message{Role: "tool", Content: "ok"})
	}
	return req
}

func BenchmarkNativeBudgetCapping(b *testing.B) {
	for _, tc := range []struct {
		name  string
		size  int
		tools bool
	}{{"short", 1, false}, {"long", 6000, false}, {"code", 2400, true}} {
		b.Run(tc.name, func(b *testing.B) {
			runner := &llamaServerRunner{client: &http.Client{Transport: tokenBatchReply("{\"token_count\":64000,\"prepared\":true}")}, options: api.Options{Runner: api.Runner{NumCtx: 65536}}, launch: llamaServerLaunchConfig{config: LlamaServerConfig{ContextShift: true}}}
			req := nativeBudgetRequest(tc.size, tc.tools)
			b.ReportAllocs()
			for b.Loop() {
				n, submit, err := runner.PrepareChatSnapshot(b.Context(), req, "test_preparation_key", 65536)
				if err != nil || submit == nil || n != 64000 {
					b.Fatal(n, err)
				}
			}
		})
	}
}

func TestNativeBudgetSnapshotIdentity(t *testing.T) {
	r := &llamaServerRunner{options: api.Options{Runner: api.Runner{NumCtx: 65536}}, launch: llamaServerLaunchConfig{config: LlamaServerConfig{ContextShift: true}}}
	for _, size := range []int{0, 120, 2600} {
		req := nativeBudgetRequest(size, true)
		req.Messages[1].Images = []api.ImageData{bytes.Repeat([]byte{0, 1, 2}, 2048)}
		data, err := r.llamaServerChatRequest(req, true)
		if err != nil {
			t.Fatal(err)
		}
		data.CountTokens = true
		counted, err := encodeLlamaServerChatRequest(data)
		if err != nil {
			t.Fatal(err)
		}
		original := bytes.Clone(counted.Bytes())
		for _, cap := range []int{0, 1, 27, 1024, 65535} {
			wire := cappedPreparedBody(counted.Bytes(), req.Options.NumPredict, cap)
			data.NPredict = cap
			data.CountTokens = false
			expected, err := encodeLlamaServerChatRequest(data)
			if err != nil || wire.size() != expected.Len() || !bytes.Equal(bytes.Join(wire[:], nil), expected.Bytes()) || !bytes.Equal(counted.Bytes(), original) {
				t.Fatalf("size=%d cap=%d changed request: %v", size, cap, err)
			}
		}
		mismatch, empty := cappedPreparedBody(counted.Bytes(), 555, 3), cappedPreparedBody(nil, 0, 0)
		if !mismatch.empty() || !empty.empty() {
			t.Error("accepted mismatched wire")
		}
	}
}
