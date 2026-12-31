package middleware

import (
	"encoding/json"
	"fmt"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/openai"
)

func TestResponsesDeltaWireMatchesMapEvents(t *testing.T) {
	rec := httptest.NewRecorder()
	ctx, _ := gin.CreateTestContext(rec)
	newConverter := func() *openai.ResponsesStreamConverter {
		return openai.NewResponsesStreamConverter("resp_1", "msg_1", "model", openai.ResponsesRequest{})
	}
	writer := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, stream: true, converter: newConverter()}
	reference := newConverter()
	var want strings.Builder
	for _, frame := range []api.ChatResponse{
		{CreatedAt: time.Unix(123, 0), Message: api.Message{Thinking: "one"}},
		{Message: api.Message{Thinking: "\t\n🌍<&>"}},
		{Message: api.Message{Thinking: "last", Content: "a\u2028b"}},
		{Message: api.Message{Content: "ç \"quoted\" \\ \n <&>"}},
		{Message: api.Message{ToolCalls: []api.ToolCall{{ID: "c", Function: api.ToolCallFunction{Name: "read"}}}}},
		{Message: api.Message{Content: "second"}},
		{Message: api.Message{Thinking: "again", Content: "result"}, Done: true, DoneReason: "length"},
		{Message: api.Message{Content: "late"}},
	} {
		for _, event := range reference.Process(frame) {
			fields, ok := event.Data.(map[string]any)
			if !ok {
				t.Fatalf("Process changed the payload type of %s", event.Event)
			}
			data, err := json.Marshal(fields)
			if err != nil {
				t.Fatal(err)
			}
			fmt.Fprintf(&want, "event: %s\ndata: %s\n\n", event.Event, data)
		}
		if err := writer.WriteModelResponse(frame); err != nil {
			t.Fatal(err)
		}
		if rec.Body.String() != want.String() {
			t.Fatalf("SSE changed after %+v\ngot %s\nwant %s", frame, rec.Body.String(), want.String())
		}
	}
}

func BenchmarkResponsesDeltaStream(b *testing.B) {
	for _, tc := range []struct {
		name string
		msg  api.Message
	}{
		{"text", api.Message{Content: " ação"}},
		{"reasoning", api.Message{Thinking: " ação"}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			rec := httptest.NewRecorder()
			rec.Body = nil
			ctx, _ := gin.CreateTestContext(rec)
			chunk := api.ChatResponse{Message: tc.msg}
			b.ReportAllocs()
			for b.Loop() {
				w := ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, stream: true,
					converter: openai.NewResponsesStreamConverter("resp_1", "msg_1", "model", openai.ResponsesRequest{})}
				for range 512 {
					if err := w.WriteModelResponse(chunk); err != nil {
						b.Fatal(err)
					}
				}
				if err := w.WriteModelResponse(api.ChatResponse{Done: true}); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
