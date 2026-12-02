package mlxrunner

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/llm"
)

func TestMLXCompletionRequiresIntactStream(t *testing.T) {
	long := strings.Repeat("x", 96<<10)
	for _, tc := range []struct {
		name, wire, content string
		wantEOF, wantError  bool
	}{
		{"long token metadata frame", `{"Content":"` + long + `","Done":true}`, long, false, false},
		{"missing terminal", `{"Content":"partial"}`, "partial", true, true},
		{"empty", "", "", true, true},
		{"null data before terminal", "null\n{\"Done\":true}", "", false, true},
		{"heartbeat before terminal", " \n{\"Done\":true}", "", false, false},
		{"damaged frame then terminal", "{\"Content\":\"first\"}\n{broken}\n{\"Done\":true}", "first", false, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, tc.wire) }))
			defer srv.Close()
			c := &Client{client: srv.Client(), port: srv.Listener.Addr().(*net.TCPAddr).Port}
			var content strings.Builder
			var done bool
			err := c.Completion(t.Context(), llm.CompletionRequest{}, func(r llm.CompletionResponse) { content.WriteString(r.Content); done = r.Done })
			if (err != nil) != tc.wantError || (tc.wantEOF && !errors.Is(err, io.ErrUnexpectedEOF)) || done == tc.wantError || content.String() != tc.content {
				t.Fatalf("done=%v, content length=%d, error=%v", done, content.Len(), err)
			}
		})
	}
}

func TestMLXReadinessDeadlineInterruptsHealthCheck(t *testing.T) {
	t.Setenv("OLLAMA_LOAD_TIMEOUT", "250ms")
	entered := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		close(entered)
		<-r.Context().Done()
	}))
	defer srv.Close()
	c := &Client{client: srv.Client(), port: srv.Listener.Addr().(*net.TCPAddr).Port, done: make(chan struct{})}
	parent, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()
	err := c.WaitUntilRunning(parent)
	select {
	case <-entered:
	default:
		t.Fatal("readiness check was never issued")
	}
	if err == nil || parent.Err() != nil || !strings.Contains(err.Error(), "timeout waiting") {
		t.Fatalf("load timeout reached only via parent: %v (parent %v)", err, parent.Err())
	}
}

func TestRequestGrammar(t *testing.T) {
	schema := `{"type":"object","properties":{"answer":{"type":"string"}}}`
	tag := `{"type":"structural_tag","format":{"type":"json_schema","json_schema":` + schema + `}}`
	for _, tt := range []struct {
		name string
		req  llm.CompletionRequest
		want string
	}{
		{name: "unset"},
		{name: "null", req: llm.CompletionRequest{Format: json.RawMessage(`null`)}},
		{name: "empty", req: llm.CompletionRequest{Format: json.RawMessage(`""`)}},
		{
			name: "json",
			req:  llm.CompletionRequest{Format: json.RawMessage(`"json"`)},
			want: `{"type":"structural_tag","format":{"type":"json_schema","json_schema":{"type":"object"}}}`,
		},
		{name: "schema", req: llm.CompletionRequest{Format: json.RawMessage(schema)}, want: tag},
		{
			name: "schema after thinking",
			req:  llm.CompletionRequest{Format: json.RawMessage(schema), ThinkingClose: []string{"</think>"}},
			want: `{"type":"structural_tag","format":{"type":"sequence","elements":[{"type":"any_text","excludes":["</think>"]},` +
				`{"type":"optional","content":{"type":"sequence","elements":[{"type":"const_string","value":"</think>"},` +
				`{"type":"json_schema","json_schema":` + schema + `}]}}]}}`,
		},
		{
			name: "schema after thinking with two closings",
			req:  llm.CompletionRequest{Format: json.RawMessage(schema), ThinkingClose: []string{"<|final|>", "<|final|>json"}},
			want: `{"type":"structural_tag","format":{"type":"sequence","elements":[{"type":"any_text","excludes":["<|final|>","<|final|>json"]},` +
				`{"type":"optional","content":{"type":"sequence","elements":[{"type":"or","elements":[{"type":"const_string","value":"<|final|>"},{"type":"const_string","value":"<|final|>json"}]},` +
				`{"type":"json_schema","json_schema":` + schema + `}]}}]}}`,
		},
		{name: "thinking without a format", req: llm.CompletionRequest{ThinkingClose: []string{"</think>"}}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := string(requestGrammar(tt.req)); got != tt.want {
				t.Fatalf("requestGrammar = %s, want %s", got, tt.want)
			}
		})
	}
}
