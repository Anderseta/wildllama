package server

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/middleware"
	"github.com/ollama/ollama/types/model"
)

func loadedThinkingFixture(t testing.TB) *Server {
	t.Helper()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_GO_TEMPLATE", "0")
	source, err := os.ReadFile("../model/renderers/testdata/qwen38_chat_template.jinja")
	if err != nil {
		t.Fatal(err)
	}
	writeShowManifestVariant(t, "MixedModel", manifest.RunnerLlamaCPP, manifest.FormatGGUF, model.ConfigV2{ModelFormat: manifest.FormatGGUF}, map[string]any{
		"general.architecture": "qwen35", "tokenizer.chat_template": string(source),
	})
	m, err := loadExistingModelForRunner("mixedmodel", "")
	if err != nil {
		t.Fatal(err)
	}
	return &Server{sched: &Scheduler{loaded: map[string]*runnerRef{"ready": withModel(&runnerRef{}, m)}}}
}

func TestThinkingLookupRechecksResidentTag(t *testing.T) {
	s := loadedThinkingFixture(t)
	for _, name := range []string{"mixedmodel", "MixedModel:local", " MIXEDMODEL "} {
		if m := s.lookupThinking(name); !m.Valid() || !m.Supports("xhigh") {
			t.Fatalf("lost named effort via %q: %#v", name, m)
		}
	}
	writeShowManifestVariant(t, "MixedModel", manifest.RunnerLlamaCPP, manifest.FormatGGUF, model.ConfigV2{ModelFormat: manifest.FormatGGUF}, map[string]any{
		"general.architecture": "qwen35", "tokenizer.chat_template": "{% for message in messages %}{{message.content}}{% endfor %}",
	})
	if m := s.lookupThinking("mixedmodel"); m.Valid() && m.Supports("xhigh") {
		t.Fatalf("kept previous tag's controls: %#v", m)
	}
}

func TestNativeChatSharedCompatibilityHistory(t *testing.T) {
	gin.SetMode(gin.TestMode)
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	t.Setenv("OLLAMA_GO_TEMPLATE", "0")
	content := strings.Repeat("Ação <tag> \\ teste ", 512)
	mock := mockRunner{ChatFn: func(_ context.Context, req llm.ChatRequest, fn func(llm.ChatResponse)) error {
		fn(llm.ChatResponse{Message: api.Message{Role: "assistant", Content: "ack"}, Done: true, DoneReason: llm.DoneReasonStop})
		return nil
	}}
	s := newServerWithMockRunner(t, &mock)
	createMinimalGGUFModel(t, s, "local-test", map[string]any{"tokenizer.chat_template": "{% for message in messages %}{{message.content}}{% endfor %}"}, "", nil)
	for _, tc := range []struct {
		name, body string
		convert    gin.HandlerFunc
	}{
		{"chat", `{"model":"local-test","messages":[{"role":"user","content":%q}]}`, middleware.ChatMiddleware(s.lookupThinking)},
		{"responses", `{"model":"local-test","input":%q}`, middleware.ResponsesMiddleware(s.lookupThinking)},
		{"anthropic", `{"model":"local-test","max_tokens":10,"messages":[{"role":"user","content":%q}]}`, middleware.AnthropicMessagesMiddleware(s.lookupThinking)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mock.ChatRequest = llm.ChatRequest{}
			r := gin.New()
			r.POST("/", middleware.ShareChatPayload, tc.convert, s.ChatHandler)
			req := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(fmt.Sprintf(tc.body, content)))
			req.Header.Set("Content-Type", "application/json")
			w := httptest.NewRecorder()
			r.ServeHTTP(w, req)
			msgs := mock.ChatRequest.Messages
			if w.Code != http.StatusOK || len(msgs) != 1 || msgs[0].Role != "user" || msgs[0].Content != content {
				t.Fatalf("HTTP %d, %d messages, unexpected model input: %.180s", w.Code, len(msgs), w.Body.String())
			}
		})
	}
}

func TestChatDeliverySingleCallHistory(t *testing.T) {
	history := []api.Message{{ToolCalls: []api.ToolCall{{ID: "a"}, {ID: "b"}}}, {ToolCallID: "c"}}
	for _, id := range []string{"", "  ", "a", "b", "c", "new"} {
		original := []api.ToolCall{{ID: id, Function: api.ToolCallFunction{Name: "edit"}}}
		got := ensureToolCallIDs(original, history)
		if len(got) != 1 || got[0].Function.Name != "edit" || original[0].ID != id {
			t.Fatal("mutated input")
		}
		if id == "new" {
			if got[0].ID != id || &original[0] != &got[0] {
				t.Fatalf("did not preserve %q, got %q", id, got[0].ID)
			}
		} else if !strings.HasPrefix(got[0].ID, "call_") || got[0].ID == id {
			t.Fatalf("failed to replace %q", id)
		}
	}
}

func TestChatDeliveryBatchHistory(t *testing.T) {
	history := []api.Message{
		{ToolCalls: []api.ToolCall{{ID: "a"}, {ID: "b"}}},
		{ToolCallID: "c"}, {ToolCallID: "a"},
	}
	calls := []api.ToolCall{{ID: "fresh"}, {ID: "new"}}
	if got := ensureToolCallIDs(calls, history); &got[0] != &calls[0] {
		t.Fatal("copied batch with valid IDs")
	}
	original := []string{"", "a", "fresh", "b", "fresh", "c", " ", "new"}
	calls = make([]api.ToolCall, len(original))
	for i, id := range original {
		calls[i].ID = id
	}
	got := ensureToolCallIDs(calls, history)
	seen := map[string]bool{"a": true, "b": true, "c": true}
	if len(got) != len(original) || got[2].ID != "fresh" || got[7].ID != "new" {
		t.Fatal("lost unique call or changed order")
	}
	for i, id := range original {
		if calls[i].ID != id || seen[got[i].ID] || strings.TrimSpace(got[i].ID) == "" {
			t.Fatalf("ambiguous or mutated call at %d", i)
		}
		seen[got[i].ID] = true
	}
}

func BenchmarkChatDeliveryBatchHistory(b *testing.B) {
	var history []api.Message
	for i := range 1024 {
		id := fmt.Sprintf("call_%08d", i)
		history = append(history, api.Message{ToolCalls: []api.ToolCall{{ID: id}}}, api.Message{ToolCallID: id})
	}
	for _, tc := range []struct {
		name  string
		calls []api.ToolCall
	}{
		{"unique", []api.ToolCall{{ID: "call_20000001"}, {ID: "call_20000002"}}},
		{"missing", []api.ToolCall{{}, {}}},
		{"conflict", []api.ToolCall{{ID: "call_00000101"}, {ID: "call_00000000"}}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				got := ensureToolCallIDs(tc.calls, history)
				if got[0].ID == "" || got[0].ID == got[1].ID {
					b.Fatal("bad batch")
				}
			}
		})
	}
}

func BenchmarkChatDeliverySingleCall(b *testing.B) {
	for _, pairs := range []int{0, 64, 1024} {
		b.Run(fmt.Sprint(pairs), func(b *testing.B) {
			var history []api.Message
			for i := range pairs {
				id := fmt.Sprintf("call_%012d", i)
				history = append(history, api.Message{ToolCalls: []api.ToolCall{{ID: id}}}, api.Message{ToolCallID: id})
			}
			calls := []api.ToolCall{{ID: "call_200000000000"}}
			b.ReportAllocs()
			for b.Loop() {
				if ensureToolCallIDs(calls, history)[0].ID != calls[0].ID {
					b.Fatal("fresh ID changed")
				}
			}
		})
	}
}

func BenchmarkThinkingModelLookup(b *testing.B) {
	s := loadedThinkingFixture(b)
	old := func(name string) *model.Thinking {
		ref, err := parseAndValidateModelRef(name)
		if err != nil || ref.Source == modelSourceCloud {
			return nil
		}
		n, err := getExistingName(ref.Name)
		if err != nil {
			return nil
		}
		m, err := GetModel(n.String())
		if err != nil {
			return nil
		}
		return m.genericThinking(nil)
	}
	for _, tc := range []struct {
		name   string
		lookup func(string) *model.Thinking
	}{{"separate", old}, {"resident", s.lookupThinking}} {
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				m := tc.lookup("mixedmodel")
				if !m.Valid() || !m.Supports("xhigh") {
					b.Fatal("lost reasoning control")
				}
			}
		})
	}
}
