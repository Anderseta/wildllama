package llm

import (
	"context"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestLoadStatusFlappingCannotBypassStallTimeout(t *testing.T) {
	t.Setenv("OLLAMA_LOAD_TIMEOUT", "650ms")
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		n := calls.Add(1)
		switch {
		case n > 5:
			fmt.Fprint(w, `{"status":"ok"}`)
		case n%2 == 0:
			fmt.Fprint(w, `{"status":"error"}`)
		default:
			fmt.Fprint(w, `{"status":"loading model"}`)
		}
	}))
	defer srv.Close()
	runner := &llamaServerRunner{port: srv.Listener.Addr().(*net.TCPAddr).Port}
	ctx, cancel := context.WithTimeout(t.Context(), 4*time.Second)
	defer cancel()
	if err := runner.WaitUntilRunning(ctx); err == nil || !strings.Contains(err.Error(), "timed out") || ctx.Err() != nil {
		t.Fatalf("alternating health responses reset the stall timer, calls=%d error=%v", calls.Load(), err)
	}
}

func TestClosedRunnerCannotPublishInFlightReadiness(t *testing.T) {
	runner := &llamaServerRunner{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		if err := runner.Close(); err != nil {
			t.Error(err)
		}
		fmt.Fprint(w, `{"status":"ok"}`)
	}))
	defer srv.Close()
	runner.port = srv.Listener.Addr().(*net.TCPAddr).Port
	ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()
	if err := runner.WaitUntilRunning(ctx); err == nil || ctx.Err() != nil {
		t.Fatalf("closed runner still accepted readiness or hung until timeout: %v", err)
	}
}

func TestWaitUntilRunningUsesStatusMessageWhenDoneErrIsNil(t *testing.T) {
	done := make(chan struct{})
	close(done)

	status := &StatusWriter{}
	status.SetLastError("llama_init_from_model: failed to initialize the context: failed to initialize Metal backend")

	s := &llamaServerRunner{
		done:   done,
		status: status,
	}

	err := s.WaitUntilRunning(context.Background())
	if err == nil {
		t.Fatal("expected error")
	}
	if strings.Contains(err.Error(), "%!w(<nil>)") {
		t.Fatalf("unexpected wrapped nil error: %q", err)
	}
	if !strings.Contains(err.Error(), s.status.LastError()) {
		t.Fatalf("error %q does not include status message %q", err, s.status.LastError())
	}
}
