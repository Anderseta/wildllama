package middleware

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

func TestThinkingCompatibilityScope(t *testing.T) {
	gin.SetMode(gin.TestMode)
	lookup := func(name string) *model.Thinking {
		if name == "generic" {
			return &model.Thinking{Values: []any{false, "medium", "xhigh"}, Default: "medium"}
		}
		return nil
	}
	const chat = `"messages":[{"role":"user","content":"hi"}]`
	const responses = `"input":"hi"`
	const messages = chat + `,"max_tokens":64`
	for _, tt := range []struct {
		name                    string
		middleware              func(...ThinkingLookup) gin.HandlerFunc
		extra                   string
		wantGeneric, wantLegacy any
		legacyError             bool
		wantLookups             int
	}{
		{"chat omitted", ChatMiddleware, chat, nil, nil, false, 0},
		{"chat empty", ChatMiddleware, chat + `,"reasoning_effort":""`, nil, nil, false, 0},
		{"chat xhigh", ChatMiddleware, chat + `,"reasoning_effort":"xhigh"`, "xhigh", "max", false, 1},
		{"chat minimal", ChatMiddleware, chat + `,"reasoning_effort":"minimal"`, "minimal", "low", false, 1},
		{"chat future", ChatMiddleware, chat + `,"reasoning_effort":"future"`, "future", nil, true, 1},
		{"chat off", ChatMiddleware, chat + `,"reasoning_effort":"none"`, false, false, false, 0},
		{"chat nested precedence", ChatMiddleware, chat + `,"reasoning_effort":"low","reasoning":{"effort":"xhigh"}`, "xhigh", "max", false, 1},
		{"chat empty nested precedence", ChatMiddleware, chat + `,"reasoning_effort":"future","reasoning":{}`, nil, nil, false, 0},
		{"chat nested off precedence", ChatMiddleware, chat + `,"reasoning_effort":"future","reasoning":{"effort":"none"}`, false, false, false, 0},
		{"responses omitted", ResponsesMiddleware, responses, nil, nil, false, 0},
		{"responses empty", ResponsesMiddleware, responses + `,"reasoning":{"effort":""}`, nil, nil, false, 0},
		{"responses xhigh", ResponsesMiddleware, responses + `,"reasoning":{"effort":"xhigh"}`, "xhigh", "max", false, 1},
		{"responses future", ResponsesMiddleware, responses + `,"reasoning":{"effort":"future"}`, "future", nil, true, 1},
		{"responses off", ResponsesMiddleware, responses + `,"reasoning":{"effort":"none"}`, false, false, false, 0},
		{"responses native precedence", ResponsesMiddleware, responses + `,"think":false,"reasoning":{"effort":"xhigh"}`, false, false, false, 0},
		{"responses native enabled", ResponsesMiddleware, responses + `,"think":true,"reasoning":{"effort":"future"}`, true, true, false, 0},
		{"responses native string", ResponsesMiddleware, responses + `,"think":"future","reasoning":{"effort":"none"}`, "future", nil, true, 1},
		{"responses native empty", ResponsesMiddleware, responses + `,"think":""`, "", nil, true, 1},
		{"responses native none", ResponsesMiddleware, responses + `,"think":"none"`, "none", nil, true, 1},
		{"anthropic omitted", AnthropicMessagesMiddleware, messages, nil, nil, false, 0},
		{"anthropic empty", AnthropicMessagesMiddleware, messages + `,"output_config":{"effort":""}`, nil, nil, false, 0},
		{"anthropic adaptive", AnthropicMessagesMiddleware, messages + `,"thinking":{"type":"adaptive"},"output_config":{"effort":"xhigh"}`, "xhigh", "high", false, 1},
		{"anthropic adaptive without effort", AnthropicMessagesMiddleware, messages + `,"thinking":{"type":"adaptive"}`, nil, nil, false, 0},
		{"anthropic unknown", AnthropicMessagesMiddleware, messages + `,"output_config":{"effort":"future"}`, "future", nil, false, 1},
		{"anthropic unknown type", AnthropicMessagesMiddleware, messages + `,"thinking":{"type":"other"},"output_config":{"effort":"xhigh"}`, "xhigh", "high", false, 1},
		{"anthropic none", AnthropicMessagesMiddleware, messages + `,"output_config":{"effort":"none"}`, "none", nil, false, 1},
		{"anthropic on precedence", AnthropicMessagesMiddleware, messages + `,"thinking":{"type":"enabled"},"output_config":{"effort":"future"}`, true, true, false, 0},
		{"anthropic off precedence", AnthropicMessagesMiddleware, messages + `,"thinking":{"type":"disabled"},"output_config":{"effort":"xhigh"}`, false, false, false, 0},
	} {
		for _, name := range []string{"generic", "legacy"} {
			t.Run(tt.name+"/"+name, func(t *testing.T) {
				var captured api.ChatRequest
				calls := 0
				countedLookup := func(modelName string) *model.Thinking {
					calls++
					if modelName != name {
						t.Fatalf("looked up %q, want %q", modelName, name)
					}
					return lookup(modelName)
				}
				router := gin.New()
				router.POST("/", tt.middleware(countedLookup), func(c *gin.Context) {
					if err := json.NewDecoder(c.Request.Body).Decode(&captured); err != nil {
						t.Fatal(err)
					}
					c.Status(http.StatusOK)
				})
				req := httptest.NewRequest(http.MethodPost, "/", strings.NewReader(`{"model":"`+name+`",`+tt.extra+`}`))
				req.Header.Set("Content-Type", "application/json")
				rec := httptest.NewRecorder()
				router.ServeHTTP(rec, req)
				if calls != tt.wantLookups {
					t.Fatalf("model metadata lookups = %d, want %d", calls, tt.wantLookups)
				}
				if name == "legacy" && tt.legacyError {
					if rec.Code != http.StatusBadRequest {
						t.Fatalf("status %d: %s", rec.Code, rec.Body.String())
					}
					return
				}
				if rec.Code != http.StatusOK {
					t.Fatalf("status %d: %s", rec.Code, rec.Body.String())
				}
				want := tt.wantGeneric
				if name == "legacy" {
					want = tt.wantLegacy
				}
				var got any
				if captured.Think != nil {
					got = captured.Think.Value
				}
				if got != want {
					t.Fatalf("think=%#v, want %#v", got, want)
				}
			})
		}
	}
}
