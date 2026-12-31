package middleware

import (
	"bytes"
	"encoding/json"
	"math"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
)

func historyCall(value any) api.ToolCall {
	call := api.ToolCall{ID: "identificador", Function: api.ToolCallFunction{Index: 3, Name: "edit"}}
	args := &call.Function.Arguments
	args.Set("z", nil)
	args.Set("conteúdo", value)
	args.Set("overwrite", false)
	args.Set("a", float64(42))
	return call
}

func TestShareChatPayloadCalls(t *testing.T) {
	for _, tc := range []struct {
		value any
		share bool
	}{
		{"olá <&> \" \n \u2028", true},
		{math.Copysign(0, -1), true},
		{float64(-(1 << 53) + 1), true},
		{float64(1 << 53), false},
		{float64(0.25), false},
		{json.Number("12345678901234567890"), true},
		{json.Number("1.1234567890123456789"), true},
		{json.Number("1e-888"), true},
		{json.Number(""), false},
		{json.Number("-0"), true},
		{int64(-1 << 53), true},
		{int64(1<<53 - 1), false},
		{uint64(1 << 62), false},
		{uint64(1 << 63), true},
		{[]any{map[string]any{"id": true, "empty": []any{}, "other": map[string]any{}}}, true},
		{[]any(nil), false},
		{map[string]any(nil), false},
		{[]any{[]any{[]any{[]any{[]any{"x"}}}}}, false},
		{[]any{map[string]any{"id": json.Number("9007199254740993")}}, true},
		{"\xff", false},
	} {
		req := &api.ChatRequest{Messages: []api.Message{
			{Role: "user", Content: strings.Repeat("texto", 1200)},
			{Role: "ASSISTANT", ToolCalls: []api.ToolCall{historyCall(tc.value), {}}},
			{Role: "tool", ToolCallID: "identificador", Content: "ok"},
			{Role: "assistant", ToolCalls: []api.ToolCall{historyCall("second")}},
		}}
		wire, err := json.Marshal(req)
		if err != nil {
			t.Fatal(err)
		}
		var want api.ChatRequest
		if err := json.Unmarshal(wire, &want); err != nil {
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
		if (len(got.Messages[1].ToolCalls) == 0) != tc.share || len(got.Messages[3].ToolCalls) != 0 {
			t.Fatalf("unexpected transfer for %#v", tc.value)
		}
		if err := RestoreChatPayload(c, got.Messages); err != nil {
			t.Fatal(err)
		}
		a, _ := json.Marshal(got)
		b, _ := json.Marshal(want)
		if !bytes.Equal(a, b) || !reflect.DeepEqual(got, want) {
			t.Fatalf("changed arguments for %#v", tc.value)
		}
		got.Messages[1].ToolCalls[0].Function.Arguments.Set("a", true)
		if value, _ := got.Messages[1].ToolCalls[0].Function.Arguments.Get("conteúdo"); tc.share {
			if items, ok := value.([]any); ok {
				items[0].(map[string]any)["id"] = false
				items[0] = nil
			}
		}
		got.Messages[3].ToolCalls[0].ID = "changed"
		after, _ := json.Marshal(req)
		if !bytes.Equal(after, wire) {
			t.Fatal("handler changed follow-up input")
		}
	}
}

func TestShareChatPayloadInvalidCall(t *testing.T) {
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	c.Request = httptest.NewRequest("POST", "/", nil)
	ShareChatPayload(c)
	for _, v := range []any{math.NaN(), json.Number("1 2"), json.Number("true"), json.Number("02")} {
		req := &api.ChatRequest{Messages: []api.Message{{Role: "assistant", ToolCalls: []api.ToolCall{historyCall(v)}}}}
		if err := writeChatBody(c, req); err == nil {
			t.Fatalf("lost invalid argument error for %#v", v)
		}
	}
}

func BenchmarkConvertedToolHistory(b *testing.B) {
	gin.SetMode(gin.TestMode)
	for _, tc := range []struct {
		name   string
		calls  int
		value  any
		result string
	}{
		{"short", 1, "x", "ok"},
		{"offsets", 64, float64(234), "ok"},
		{"patches", 16, strings.Repeat("code <a> & \"x\"\n", 1024), strings.Repeat("resultado", 512)},
		{"nested", 16, []any{map[string]any{"a": false}}, "ok"},
		{"precise", 16, json.Number("12345678901234567890"), "ok"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			c, _ := gin.CreateTestContext(httptest.NewRecorder())
			c.Request = httptest.NewRequest("POST", "/", nil)
			req := &api.ChatRequest{}
			for range tc.calls {
				req.Messages = append(req.Messages, api.Message{Role: "assistant", ToolCalls: []api.ToolCall{historyCall(tc.value)}}, api.Message{Role: "tool", Content: tc.result, ToolCallID: "identificador"})
			}
			b.ReportAllocs()
			for b.Loop() {
				c.Set(chatPayloadKey, true)
				if err := writeChatBody(c, req); err != nil {
					b.Fatal(err)
				}
				var got api.ChatRequest
				if err := BindInferenceJSON(c, &got); err != nil {
					b.Fatal(err)
				}
				if err := RestoreChatPayload(c, got.Messages); err != nil {
					b.Fatal(err)
				}
				if len(got.Messages) != len(req.Messages) || got.Messages[len(got.Messages)-2].ToolCalls[0].Function.Arguments.Len() != 4 {
					b.Fatal("lost history")
				}
			}
		})
	}
}
