package middleware

import (
	"bytes"
	"encoding/json"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
)

func TestShareChatPayload(t *testing.T) {
	text := strings.Repeat("Ação <f> 👋\n", 800)
	tools := api.NewToolCallFunctionArguments()
	tools.Set("number", json.Number("12345678901234567890"))
	for _, msg := range []api.Message{
		{Role: "USER", Content: "curto"},
		{Role: "Tool", Content: text, ToolName: "ordem", ToolCallID: "a"},
		{Role: "AsSiStAnt", Thinking: text, Content: "ok", ToolCalls: []api.ToolCall{{ID: "a", Function: api.ToolCallFunction{Name: "ordem", Arguments: tools}}}},
		{Role: "user", Images: []api.ImageData{bytes.Repeat([]byte{1, 2, 3}, 3000), {}, nil}},
		{Role: "user", Content: text + "\xff"},
	} {
		req := &api.ChatRequest{Model: "local", Messages: []api.Message{{Role: "system", Content: "sys"}, msg}, Options: map[string]any{"seed": 2, "stop": []string{"\n"}}}
		original, err := json.Marshal(req)
		if err != nil {
			t.Fatal(err)
		}
		var want api.ChatRequest
		if err := json.Unmarshal(original, &want); err != nil {
			t.Fatal(err)
		}
		c, _ := gin.CreateTestContext(httptest.NewRecorder())
		c.Request = httptest.NewRequest("POST", "/", nil)
		ShareChatPayload(c)
		if err := writeChatBody(c, req); err != nil {
			t.Fatal(err)
		}
		var got api.ChatRequest
		if err := BindInferenceJSON(c, &got); err != nil {
			t.Fatal(err)
		}
		if shareableChatHistory(req.Messages) && (got.Messages[1].Content != "" || got.Messages[1].Thinking != "" || len(got.Messages[1].Images) > 0) {
			t.Fatal("copied payload")
		}
		if err := RestoreChatPayload(c, got.Messages); err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("converted payload for %s differs from JSON round trip", msg.Role)
		}
		if again, err := json.Marshal(req); err != nil || !bytes.Equal(again, original) {
			t.Fatal("modified web search input", err)
		}
	}
}

func TestShareChatPayloadAvoidsTinyMessages(t *testing.T) {
	messages := make([]api.Message, 2048)
	for i := range messages {
		messages[i].Content = "ok"
	}
	if shareableChatHistory(messages) {
		t.Fatal("copying the history would cost more than the content")
	}
}

func TestShareChatPayloadRejectsReplacement(t *testing.T) {
	for _, replaced := range []bool{true, false} {
		c, _ := gin.CreateTestContext(httptest.NewRecorder())
		c.Request = httptest.NewRequest("POST", "/", nil)
		ShareChatPayload(c)
		req := &api.ChatRequest{Messages: []api.Message{{Content: strings.Repeat("a", 4096)}}}
		if err := writeChatBody(c, req); err != nil {
			t.Fatal(err)
		}
		var dst []api.Message
		if replaced {
			c.Request = httptest.NewRequest("POST", "/", nil)
			dst = make([]api.Message, 1)
		}
		if err := RestoreChatPayload(c, dst); err == nil {
			t.Fatal("accepted mismatched header")
		}
	}
}

func BenchmarkChatPayload(b *testing.B) {
	gin.SetMode(gin.TestMode)
	history := make([]api.Message, 100)
	for i := range history {
		history[i] = api.Message{Role: "tool", ToolName: "read", Content: strings.Repeat("texto / teste\n", 360)}
	}
	for _, tc := range []struct {
		name     string
		messages []api.Message
	}{
		{"short", []api.Message{{Role: "user", Content: "hi"}}},
		{"tools", history},
		{"image", []api.Message{{Role: "user", Content: "hi", Images: []api.ImageData{make([]byte, 512<<10)}}}},
	} {
		for _, pass := range []bool{false, true} {
			mode := "json"
			if pass {
				mode = "shared"
			}
			b.Run(tc.name+"/"+mode, func(b *testing.B) {
				c, _ := gin.CreateTestContext(httptest.NewRecorder())
				c.Request = httptest.NewRequest("POST", "/", nil)
				req := &api.ChatRequest{Model: "test", Messages: tc.messages}
				b.ReportAllocs()
				for b.Loop() {
					if pass {
						// The benchmark reuses the context without dispatching Gin.
						c.Set(chatPayloadKey, true)
					}
					if err := writeChatBody(c, req); err != nil {
						b.Fatal(err)
					}
					var dst api.ChatRequest
					if err := BindInferenceJSON(c, &dst); err != nil {
						b.Fatal(err)
					}
					if pass {
						if err := RestoreChatPayload(c, dst.Messages); err != nil {
							b.Fatal(err)
						}
					}
					if len(dst.Messages) != len(tc.messages) || len(dst.Messages[0].Images) != len(tc.messages[0].Images) || dst.Messages[0].Content != tc.messages[0].Content {
						b.Fatal("lost payload")
					}
				}
			})
		}
	}
}
