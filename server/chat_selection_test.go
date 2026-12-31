package server

import (
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/middleware"
	"github.com/ollama/ollama/types/model"
)

func TestChatSelectionRevalidatesNamedEffort(t *testing.T) {
	s := loadedThinkingFixture(t)
	// Simulate a cold model, where resolving the same descriptor twice
	// would open the GGUF and its sidecars twice.
	s.sched = nil
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	name := model.ParseName("mixedmodel")
	if controls := s.resolveChatThinking(c, "mixedmodel"); !controls.Supports("xhigh") {
		t.Fatal("lost the named effort")
	}
	first, selection, err := s.chatModel(c, name, "")
	if err != nil || selection == nil || first != selection.model || !selection.thinking.Supports("xhigh") {
		t.Fatalf("missing verified selection: %v", err)
	}
	if _, cached, err := s.chatModel(c, name, ""); err != nil || cached != nil {
		t.Fatalf("selection must be single use: %v", err)
	}
	s.resolveChatThinking(c, "mixedmodel")
	if _, cached, err := s.chatModel(c, name, manifest.RunnerLlamaCPP); err != nil || cached != nil {
		t.Fatalf("explicit runner reused implicit selection: %v", err)
	}
	s.resolveChatThinking(c, "mixedmodel")
	writeShowManifestVariant(t, "MixedModel", manifest.RunnerLlamaCPP, manifest.FormatGGUF, model.ConfigV2{ModelFormat: manifest.FormatGGUF}, map[string]any{
		"general.architecture": "qwen35", "tokenizer.chat_template": "{% for message in messages %}{{message.content}}{% endfor %}",
	})
	fresh, cached, err := s.chatModel(c, name, "")
	if err != nil || cached != nil || first.Digest == fresh.Digest {
		t.Fatalf("stale selection survived tag replacement: %v", err)
	}
}

func TestChatSelectionCompatibilityProtocols(t *testing.T) {
	s := loadedThinkingFixture(t)
	for _, tc := range []struct {
		name, fields string
		adapter      func(...middleware.ThinkingLookup) gin.HandlerFunc
	}{
		{"chat", `"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"xhigh"`, middleware.ChatMiddleware},
		{"responses", `"input":"hi","reasoning":{"effort":"xhigh"}`, middleware.ResponsesMiddleware},
		{"messages", `"messages":[{"role":"user","content":"hi"}],"max_tokens":64,"output_config":{"effort":"xhigh"}`, middleware.AnthropicMessagesMiddleware},
	} {
		t.Run(tc.name, func(t *testing.T) {
			router := gin.New()
			called := false
			router.POST("/", middleware.ShareChatPayload, s.chatAdapter(tc.adapter), func(c *gin.Context) {
				_, selected, err := s.chatModel(c, model.ParseName("mixedmodel"), "")
				if err != nil || selected == nil || !selected.thinking.Supports("xhigh") {
					t.Fatalf("selection lost: %v", err)
				}
				called = true
			})
			w := httptest.NewRecorder()
			router.ServeHTTP(w, httptest.NewRequest("POST", "/", strings.NewReader(`{"model":"mixedmodel",`+tc.fields+`}`)))
			if !called || w.Code != 200 {
				t.Fatalf("handler not called: %d %s", w.Code, w.Body)
			}
		})
	}
}

func BenchmarkChatSelection(b *testing.B) {
	for _, mode := range []string{"cold", "resident"} {
		b.Run(mode, func(b *testing.B) {
			s := loadedThinkingFixture(b)
			if mode == "cold" {
				s.sched = nil
			}
			c, _ := gin.CreateTestContext(httptest.NewRecorder())
			name := model.ParseName("mixedmodel")
			b.ReportAllocs()
			for b.Loop() {
				controls := s.resolveChatThinking(c, "mixedmodel")
				m, cached, err := s.chatModel(c, name, "")
				if err != nil || !controls.Supports("xhigh") {
					b.Fatalf("resolution failed: %v", err)
				}
				effort := controls
				if cached == nil {
					effort = m.genericThinking(m.Capabilities())
				} else {
					effort = cached.thinking
				}
				if !effort.Supports("xhigh") {
					b.Fatal("lost effort")
				}
			}
		})
	}
}
