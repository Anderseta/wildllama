package llm

import (
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"golang.org/x/sync/semaphore"
)

func TestPrefillStateFollowsNativeLaunch(t *testing.T) {
	launch := llamaServerLaunchConfig{opts: api.DefaultOptions()}
	launch.opts.NumBatch = 0
	launch.opts.RunnerEnv = map[string]string{"LLAMA_ARG_BATCH": "2048", "LLAMA_ARG_UBATCH": "256"}
	r := &llamaServerRunner{launch: launch}
	if got := r.PrefillState(); got != (PrefillState{Microbatch: 256}) {
		t.Fatalf("native environment lost: %+v", got)
	}
	r.launch.opts.NumBatch = 32
	r.launch.opts.NumUbatch = 64
	r.launch.opts.HostKVRecovery = true
	r.launch.opts.OriginalUbatch = new(int)
	if got := r.PrefillState(); got != (PrefillState{Microbatch: 32, HostKV: true, Reduced: true}) {
		t.Fatalf("launch limits lost: %+v", got)
	}
	r.launch.decision = true
	if r.PrefillState().Microbatch != 0 {
		t.Fatal("whole-prompt model cannot shrink the microbatch")
	}
}

func TestRuntimeMemoryErrorsAreFramedAndRequestScoped(t *testing.T) {
	status := NewStatusWriter(io.Discard)
	runner := &llamaServerRunner{status: status}
	before := status.memoryFailureVersion()
	_, _ = status.Write([]byte("ggml_cuda_memory_reservation: GPU 0 allocation de"))
	_, _ = status.Write([]byte("nied: request 2.00 MiB, driver free 0.00 MiB\n"))
	var failure api.StatusError
	if err := runner.runtimeStreamError("Compute error.", before, 500); !errors.As(err, &failure) || failure.StatusCode != 507 || !strings.Contains(failure.ErrorMessage, "2.00 MiB") {
		t.Fatalf("memory failure was hidden: %v", err)
	}
	current := status.memoryFailureVersion()
	for _, test := range []struct {
		message string
		status  int
	}{{"Compute error.", 422}, {"invalid grammar", 500}} {
		if err := runner.runtimeStreamError(test.message, current, 500); !errors.As(err, &failure) || failure.StatusCode != test.status {
			t.Fatalf("old OOM contaminated a new request: %v", err)
		}
	}
}

func TestRuntimeLoadResetClearsFailedChildDiagnostics(t *testing.T) {
	for _, old := range []string{"KV growth: keeping 128 MiB", "host spill denied: old process"} {
		s := cudaRetryTestRunner()
		s.launch.modelLayers = 33
		_, _ = io.WriteString(s.output, "load_tensors: offloaded 1/2 layers to GPU\n"+old+"\n")
		s.resetLoadAccounting()
		if got := s.RuntimeMemory(); got.LayersObserved || got.TotalLayers != 33 {
			t.Fatalf("replacement inherited old layer count: %+v", got)
		}
		start := s.status.memoryFailureVersion()
		if strings.HasPrefix(old, "KV growth: keeping ") {
			_, _ = io.WriteString(s.output, "ggml_cuda_memory_reservation: GPU 0 allocation denied: request 1 MiB\n")
		}
		_, _ = io.WriteString(s.output, "KV growth: cannot commit 42 cells\n")
		if msg := s.status.memoryFailureSince(start); strings.Contains(msg, old) || !strings.Contains(msg, "42 cells") {
			t.Fatalf("replacement mixed memory diagnostics: %q", msg)
		}
	}
}

func TestKVReserveDenialIncludesOnlyAdjacentMargin(t *testing.T) {
	const margin = "KV growth: keeping 0.00 MiB for measured transient allocations and 128.00 MiB of device headroom"
	const denial = "ggml_cuda_memory_reservation: GPU 0 allocation denied: request 2.00 MiB, driver free 128.00 MiB, headroom 64.00 MiB"
	for _, gap := range []string{"", "ordinary log line\n", strings.Repeat("x", 33000) + "\n"} {
		status := NewStatusWriter(io.Discard)
		before := status.memoryFailureVersion()
		_, _ = io.WriteString(status, margin[:12])
		_, _ = io.WriteString(status, margin[12:]+"\r\n"+gap+denial+"\r\n")
		want := denial
		if gap == "" {
			want = margin + "\n" + denial
		}
		if got := status.memoryFailureSince(before); got != want {
			t.Fatalf("gap length %d: got %q, want %q", len(gap), got, want)
		}
	}
}

func TestSpeculativeKVFailureUsesNativeMemoryDiagnostic(t *testing.T) {
	w := NewStatusWriter(io.Discard)
	start := w.memoryFailureVersion()
	_, _ = io.WriteString(w, "ggml_cuda_memory_reservation: GPU 0 allocation denied: request 2.00 MiB\nKV growth: cannot commit 37120 cells within available CUDA memory/quota; logical context remains 57344\n")
	err := (&llamaServerRunner{status: w}).runtimeStreamError("decode() failed: failed to process speculative batch", start, 500)
	if !IsOutOfMemory(err) || !strings.Contains(err.Error(), "cannot commit 37120") || !strings.Contains(err.Error(), "2.00 MiB") {
		t.Fatal(err)
	}
}

func TestHybridKVDenialExplainsCommitHeadroomToClient(t *testing.T) {
	w := NewStatusWriter(io.Discard)
	start := w.memoryFailureVersion()
	const denial = "host spill denied: request 2097152 bytes, charged 132120576, profile limit 8589934592, available for allocation 450887680, reserve 536870912 bytes"
	const final = "Out of memory while expanding KV cache within GPU and host memory budgets."
	_, _ = io.WriteString(w, denial+"\n")
	if w.memoryFailureSince(start) != "" {
		t.Fatal("optional probe triggered recovery")
	}
	_, _ = io.WriteString(w, "KV growth: cannot commit 59904 cells within GPU and host memory budgets; logical context remains 204800\nsrv send_error: "+final+"\n")
	err := (&llamaServerRunner{status: w}).runtimeStreamError(final, start, 500)
	if !IsOutOfMemory(err) || !strings.Contains(err.Error(), denial) || !strings.Contains(err.Error(), "59904") {
		t.Fatal(err)
	}
}

func TestLlamaServerMemoryErrorFramesAbortChatAndCompletion(t *testing.T) {
	for _, chat := range []bool{false, true} {
		t.Run(fmt.Sprint("chat=", chat), func(t *testing.T) {
			status := NewStatusWriter(io.Discard)
			calls := 0
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/health" {
					fmt.Fprint(w, `{"status":"ok"}`)
					return
				}
				calls++
				_, _ = status.Write([]byte("ggml_cuda_memory_reservation: GPU 0 allocation denied: request 2.00 MiB, driver free 0.00 MiB\n"))
				w.Header().Set("Content-Type", "text/event-stream")
				fmt.Fprintln(w, `data: {"error":{"code":500,"message":"Compute error.","type":"server_error"}}`)
			}))
			defer srv.Close()
			var port int
			parts := strings.Split(srv.URL, ":")
			fmt.Sscanf(parts[len(parts)-1], "%d", &port)
			runner := &llamaServerRunner{port: port, cmd: fakeRunningCmd(), sem: semaphore.NewWeighted(1), status: status, options: api.DefaultOptions()}
			opts := api.DefaultOptions()
			var err error
			if chat {
				err = runner.Chat(t.Context(), ChatRequest{Messages: []api.Message{{Role: "user", Content: "test"}}, Options: &opts}, func(ChatResponse) { t.Error("error frame produced a successful response") })
			} else {
				err = runner.Completion(t.Context(), CompletionRequest{Prompt: "test", Options: &opts}, func(CompletionResponse) { t.Error("error frame produced a successful response") })
			}
			var failure api.StatusError
			if !errors.As(err, &failure) || failure.StatusCode != 507 || !IsOutOfMemory(err) || calls != 1 {
				t.Fatalf("unexpected completion: calls=%d error=%v", calls, err)
			}
		})
	}
}

type failedRoundTrip struct {
	status *StatusWriter
	fresh  bool
}

func (tr failedRoundTrip) RoundTrip(r *http.Request) (*http.Response, error) {
	if r.Body != nil {
		r.Body.Close()
	}
	if r.URL.Path == "/health" {
		return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader("{\"status\":\"ok\"}"))}, nil
	}
	if tr.fresh {
		_, _ = io.WriteString(tr.status, "CUDA error: out of memory on current request\n")
	}
	return nil, io.ErrUnexpectedEOF
}

func TestLlamaServerRequestFailureExcludesOldOOM(t *testing.T) {
	for _, endpoint := range []string{"chat", "completion", "decision"} {
		for _, fresh := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/fresh=%t", endpoint, fresh), func(t *testing.T) {
				status := NewStatusWriter(io.Discard)
				_, _ = io.WriteString(status, "CUDA error: out of memory on prior request\n")
				runner := &llamaServerRunner{status: status, client: &http.Client{Transport: failedRoundTrip{status, fresh}}, sem: semaphore.NewWeighted(1), options: api.DefaultOptions()}
				var err error
				switch endpoint {
				case "chat":
					err = runner.Chat(t.Context(), ChatRequest{}, func(ChatResponse) {})
				case "completion":
					err = runner.Completion(t.Context(), CompletionRequest{Prompt: "hello"}, func(CompletionResponse) {})
				case "decision":
					_, _, err = runner.SystemOne(t.Context(), []byte("{}"), []byte("{}"), nil)
				}
				if err == nil || IsOutOfMemory(err) != fresh || strings.Contains(err.Error(), "prior request") || !strings.Contains(err.Error(), "unexpected EOF") {
					t.Fatalf("unexpected error: %v", err)
				}
			})
		}
	}
}
