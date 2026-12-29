package mlxrunner

import (
	"context"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"testing/iotest"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/stretchr/testify/require"
)

func wireClient(t *testing.T, run http.HandlerFunc) *Client {
	t.Helper()
	srv := httptest.NewServer(run)
	t.Cleanup(srv.Close)
	c := &Client{client: srv.Client(), port: srv.Listener.Addr().(*net.TCPAddr).Port, done: make(chan struct{})}
	t.Cleanup(func() { require.NoError(t, c.Close()) })
	return c
}

func TestMLXCompletionSendsPromptOnlyOnce(t *testing.T) {
	var calls atomic.Int32
	c := wireClient(t, func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		if r.URL.Path != "/v1/completions" {
			http.Redirect(w, r, "/v1/completions", http.StatusPermanentRedirect)
			return
		}
		wire, err := io.ReadAll(r.Body)
		if err != nil || !strings.Contains(string(wire), "fixture prompt") {
			t.Error("missing prompt")
		}
		io.WriteString(w, "{\"Done\":true}\n")
	})
	c.client = runnerHTTPClient
	require.NoError(t, c.Completion(t.Context(), llm.CompletionRequest{Prompt: "fixture prompt"}, func(llm.CompletionResponse) {}))
	require.Equal(t, int32(1), calls.Load())
}

func TestMLXRejectsPartialAndRedirectedReplies(t *testing.T) {
	for _, redirect := range []bool{false, true} {
		var hits atomic.Int32
		c := wireClient(t, func(w http.ResponseWriter, r *http.Request) {
			if hits.Add(1) == 1 {
				if redirect {
					http.Redirect(w, r, "/other", http.StatusTemporaryRedirect)
					return
				}
				w.Header().Set("Content-Range", "bytes 0-2/20")
			}
			io.WriteString(w, "[1]")
		})
		c.client = runnerHTTPClient
		_, err := c.Tokenize(t.Context(), "fixture")
		require.Error(t, err)
		require.Equal(t, int32(1), hits.Load())
	}
}

func TestMLXInvalidStatusDoesNotOverrideMemory(t *testing.T) {
	for _, wire := range []string{"null", "{}", "{\"Status\":0,\"error\":\"bad\"}", "{\"Status\":0} {}", "{\"Status\":5}", "{\"Status\":0,\"Progress\":10}", "{\"Status\":0,\"ContextLength\":-1}", "{\"Status\":0,\"EmbeddingDimensions\":[0]}", "{\"Status\":0}" + strings.Repeat(" ", 65536)} {
		c := wireClient(t, func(w http.ResponseWriter, _ *http.Request) { io.WriteString(w, wire) })
		c.contextLength.Store(900)
		c.memory.Store(&mlxMemoryUsage{total: 23, vram: 15})
		require.Error(t, c.Ping(t.Context()))
		require.Equal(t, 900, c.ContextLength())
		require.Equal(t, uint64(23), c.memory.Load().total)
	}
}

func TestMLXClosedClientStopsPendingReadAndDoesNotReusePort(t *testing.T) {
	started := make(chan struct{})
	var hits atomic.Int32
	c := wireClient(t, func(w http.ResponseWriter, r *http.Request) {
		if hits.Add(1) == 1 {
			close(started)
			<-r.Context().Done()
		}
	})
	ctx, cancel := context.WithTimeout(t.Context(), 4*time.Second)
	defer cancel()
	result := make(chan error, 1)
	go func() { result <- c.Ping(ctx) }()
	select {
	case <-started:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	require.NoError(t, c.Close())
	select {
	case err := <-result:
		require.Error(t, err)
	case <-time.After(time.Second):
		t.Fatal("blocked status poll after close")
	}
	require.Error(t, c.Ping(t.Context()))
	require.Error(t, c.Completion(t.Context(), llm.CompletionRequest{}, func(llm.CompletionResponse) {}))
	require.Equal(t, int32(1), hits.Load())
	total, vram := c.MemorySize()
	require.Zero(t, total)
	require.Zero(t, vram)
}

func TestMLXChecksCompleteReplies(t *testing.T) {
	var calls atomic.Int32
	c := wireClient(t, func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		switch r.URL.Path {
		case "/v1/tokenize":
			io.WriteString(w, "[42] []")
		case "/v1/detokenize":
			io.WriteString(w, "null")
		case "/v1/embeddings":
			io.WriteString(w, "{\"embedding\":[]}")
		case "/v1/score":
			io.WriteString(w, "null")
		default:
			w.WriteHeader(http.StatusBadGateway)
			io.WriteString(w, strings.Repeat("z", 150<<10))
		}
	})
	_, err := c.Tokenize(t.Context(), "hello")
	require.Error(t, err)
	_, err = c.Detokenize(t.Context(), []int{1})
	require.Error(t, err)
	_, _, err = c.Embedding(t.Context(), "sample", nil)
	require.Error(t, err)
	_, err = c.Score(t.Context(), llm.ScoreRequest{})
	require.Error(t, err)
	err = c.Completion(t.Context(), llm.CompletionRequest{}, func(llm.CompletionResponse) {})
	var httpErr api.StatusError
	require.True(t, errors.As(err, &httpErr))
	require.Equal(t, http.StatusBadGateway, httpErr.StatusCode)
	require.Less(t, len(httpErr.ErrorMessage), 70<<10)
	overflow := int64(1)<<32 + 3
	if int64(int(overflow)) != overflow {
		return
	}
	_, err = c.Detokenize(t.Context(), []int{int(overflow)})
	require.Error(t, err)
	require.Equal(t, int32(5), calls.Load())
}

func TestMLXStreamRequiresCompleteLastFrame(t *testing.T) {
	const terminal = `{"Content":"ok","Done":true}`
	for _, tc := range []struct {
		frame                 string
		interrupted, wantDone bool
	}{
		{terminal, true, false},
		{terminal + "\r", true, false},
		{terminal + "\n", true, true},
		{terminal, false, true},
	} {
		var src io.Reader = strings.NewReader(tc.frame)
		if tc.interrupted {
			src = io.MultiReader(src, iotest.ErrReader(io.ErrUnexpectedEOF))
		}
		var got bool
		err := new(Client).readCompletion(t.Context(), src, func(r llm.CompletionResponse) { got = r.Done })
		if got != tc.wantDone || (err == nil) != tc.wantDone {
			t.Errorf("frame %q interrupted=%v done=%t err=%v", tc.frame, tc.interrupted, got, err)
		}
	}
}

func TestMLXStreamStopsBeforeBufferedNextFrame(t *testing.T) {
	c := wireClient(t, func(w http.ResponseWriter, r *http.Request) {
		io.WriteString(w, "{\"Content\":\"partial\"}\n{\"Done\":true}\n")
	})
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	calls := 0
	err := c.Completion(ctx, llm.CompletionRequest{}, func(llm.CompletionResponse) {
		calls++
		cancel()
	})
	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, 1, calls)
}
