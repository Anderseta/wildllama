package server

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestServeReleasesListenerOnStartupError(t *testing.T) {
	old := slog.Default()
	t.Cleanup(func() { slog.SetDefault(old) })
	root := filepath.Join(t.TempDir(), "not-a-directory")
	require.NoError(t, os.WriteFile(root, []byte("fixture"), 0600))
	t.Setenv("OLLAMA_MODELS", root)
	t.Setenv("OLLAMA_NO_CLOUD", "1")
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	require.NoError(t, err)
	defer ln.Close()
	require.Error(t, Serve(ln))
	require.ErrorIs(t, ln.Close(), net.ErrClosed, "startup failure left the port bound")
}

func TestHTTPServerStopsRequestsAndAllowsAnotherListener(t *testing.T) {
	for _, cause := range []string{"accept error", "stop"} {
		t.Run(cause, func(t *testing.T) {
			ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
			defer cancel()
			ln, err := net.Listen("tcp", "127.0.0.1:0")
			require.NoError(t, err)
			defer ln.Close()
			started, stopped := make(chan struct{}), make(chan struct{})
			served := make(chan error, 1)
			go func() {
				served <- serveHTTP(ctx, ln, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					close(started)
					<-r.Context().Done()
					close(stopped)
				}))
			}()
			finished := make(chan struct{})
			go func() {
				defer close(finished)
				client := &http.Client{Timeout: 4 * time.Second}
				res, err := client.Get("http://" + ln.Addr().String() + "/api/test")
				if err == nil {
					io.Copy(io.Discard, res.Body)
					res.Body.Close()
				}
			}()
			select {
			case <-started:
			case <-ctx.Done():
				t.Fatal("listener never accepted request")
			}
			if cause == "stop" {
				cancel()
			} else {
				require.NoError(t, ln.Close())
			}
			select {
			case err := <-served:
				if cause == "stop" {
					require.NoError(t, err)
				} else {
					require.ErrorIs(t, err, net.ErrClosed)
				}
			case <-time.After(2 * time.Second):
				t.Fatal("listener did not return")
			}
			for _, ch := range []chan struct{}{stopped, finished} {
				select {
				case <-ch:
				case <-time.After(time.Second):
					t.Fatal("connection outlived its listener")
				}
			}
		})
	}
}

func TestGateReopenDoesNotReviveWaitersOrReleaseNextTicket(t *testing.T) {
	gate := newImageGPUGate()
	release, err := gate.exclusive(t.Context(), "owner")
	require.NoError(t, err)
	waiting := make(chan error, 2)
	go func() { _, err := gate.reader(t.Context()); waiting <- err }()
	go func() { _, err := gate.exclusive(t.Context(), "queued"); waiting <- err }()
	require.Eventually(t, func() bool {
		gate.mu.Lock()
		defer gate.mu.Unlock()
		return gate.waitingReaders == 1 && len(gate.writers) == 1
	}, time.Second, time.Millisecond)
	gate.mu.Lock()
	gate.shutdownLocked()
	gate.reopenLocked()
	gate.mu.Unlock()
	for range 2 {
		select {
		case err := <-waiting:
			require.ErrorIs(t, err, context.Canceled)
		case <-time.After(time.Second):
			t.Fatal("old waiter never saw shutdown")
		}
	}
	next, err := gate.exclusive(t.Context(), "owner")
	require.NoError(t, err)
	defer next()
	release()
	require.NoError(t, gate.coexist("owner"))
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	_, err = gate.exclusive(ctx, "owner")
	require.Error(t, err)
	require.False(t, errors.Is(err, context.Canceled), "active owner re-entered its own queue")
	require.True(t, gate.shared.Load())
}
