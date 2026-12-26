package cmd

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/api"
)

func textStreamCommand(t *testing.T, handler http.HandlerFunc) *cobra.Command {
	t.Helper()
	server := httptest.NewServer(handler)
	t.Cleanup(server.Close)
	t.Setenv("OLLAMA_HOST", server.URL)
	t.Setenv("OLLAMA_AUTH", "false")
	cmd := &cobra.Command{}
	cmd.SetContext(t.Context())
	cmd.Flags().Bool("verbose", false, "")
	return cmd
}

func TestTextStreamParentCancellation(t *testing.T) {
	for _, name := range []string{"generate", "chat"} {
		t.Run(name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			cmd := textStreamCommand(t, func(w http.ResponseWriter, r *http.Request) {
				_, _ = io.Copy(io.Discard, r.Body)
				w.Header().Set("Content-Type", "application/x-ndjson")
				io.WriteString(w, "{}\n")
				w.(http.Flusher).Flush()
				cancel()
				<-r.Context().Done()
			})
			cmd.SetContext(ctx)
			var err error
			if name == "generate" {
				err = generate(cmd, runOptions{})
			} else {
				_, err = chat(cmd, runOptions{})
			}
			if !errors.Is(err, context.Canceled) {
				t.Fatalf("command cancellation returned %v", err)
			}
		})
	}
}

func TestTextStreamRedirectedJSON(t *testing.T) {
	want := `{"message":"` + strings.Repeat("a long response ", 10) + `"}`
	cmd := textStreamCommand(t, func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/api/show":
			io.WriteString(w, `{"capabilities":["completion"]}`)
		case "/api/generate":
			w.Header().Set("Content-Type", "application/x-ndjson")
			json.NewEncoder(w).Encode(api.GenerateResponse{Response: want[:70]})
			json.NewEncoder(w).Encode(api.GenerateResponse{Response: want[70:], Done: true})
		default:
			http.NotFound(w, r)
		}
	})
	cmd.Flags().String("format", "json", "")
	cmd.Flags().String("think", "", "")
	cmd.Flags().String("keepalive", "", "")
	for _, flag := range []string{"hidethinking", "insecure", "nowordwrap"} {
		cmd.Flags().Bool(flag, false, "")
	}
	var err error
	var out string
	diagnostics := captureStderr(t, func() {
		out = captureStdout(t, func() { err = RunHandler(cmd, []string{"test", "hello"}) })
	})
	if err != nil || strings.TrimSpace(out) != want || strings.Contains(diagnostics, "\x1b") {
		t.Fatalf("redirected JSON = %q, stderr = %q, error = %v", out, diagnostics, err)
	}
}

func TestTextStreamChatFinalMetadata(t *testing.T) {
	cmd := textStreamCommand(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/x-ndjson")
		io.WriteString(w, `{"message":{"role":"assistant","content":"hello "}}
{"message":{"content":"world"}}
{"done":true}
`)
	})
	got, err := chat(cmd, runOptions{})
	if err != nil || got == nil || got.Role != "assistant" || got.Content != "hello world" {
		t.Fatalf("assistant = %+v, error = %v", got, err)
	}
}

func TestTextStreamChatHistory(t *testing.T) {
	initial := api.Message{Role: "system", Content: "be concise"}
	opts := runOptions{Model: "test", Messages: make([]api.Message, 1, 4)}
	opts.Messages[0] = initial
	cmd := textStreamCommand(t, func(w http.ResponseWriter, r *http.Request) {
		var req api.ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil || len(req.Messages) != 2 || !reflect.DeepEqual(req.Messages[0], initial) {
			t.Errorf("request = %+v, error = %v", req, err)
			http.Error(w, "invalid messages", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/x-ndjson")
		switch req.Messages[1].Content {
		case "retry":
			io.WriteString(w, `{"error":"upstream error"}`)
		case "partial":
			io.WriteString(w, `{"message":{"content":"incomplete"}}`)
		case "success":
			io.WriteString(w, `{"message":{"content":"complete"},"done":true}`)
		default:
			http.NotFound(w, r)
		}
	})
	for _, test := range []struct {
		input   string
		wantErr error
	}{
		{"retry", nil},
		{"partial", io.ErrUnexpectedEOF},
		{"success", nil},
	} {
		prompt := api.Message{Role: "user", Content: test.input}
		err := chatTurn(cmd, &opts, prompt)
		if !errors.Is(err, test.wantErr) {
			t.Fatalf("%s error = %v, want %v", test.input, err, test.wantErr)
		}
		want := []api.Message{initial}
		if test.input == "success" {
			want = append(want, prompt, api.Message{Role: "assistant", Content: "complete"})
		}
		if got := NewCreateRequest("saved", opts).Messages; !reflect.DeepEqual(got, want) {
			t.Fatalf("%s saved messages = %+v, want %+v", test.input, got, want)
		}
	}
}

func TestTextStreamThinking(t *testing.T) {
	for _, endpoint := range []string{"generate", "chat"} {
		t.Run(endpoint, func(t *testing.T) {
			cmd := textStreamCommand(t, func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/x-ndjson")
				if endpoint == "chat" {
					io.WriteString(w, `{"message":{"thinking":"one"}}
{"message":{"thinking":" two"}}
`)
				} else {
					io.WriteString(w, `{"thinking":"one"}
{"thinking":" two"}
`)
				}
				io.WriteString(w, `{"done":true,"done_reason":"length"}`)
			})
			for _, hidden := range []bool{true, false} {
				opts := runOptions{HideThinking: hidden}
				var err error
				out := captureStdout(t, func() {
					if endpoint == "chat" {
						_, err = chat(cmd, opts)
					} else {
						err = generate(cmd, opts)
					}
				})
				want := "Thinking...\none two\n...done thinking.\n\n"
				if hidden {
					want = ""
				}
				if err != nil || out != want {
					t.Errorf("hidden = %v, output = %q, error = %v", hidden, out, err)
				}
			}
		})
	}
}
