package middleware

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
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
		{Message: api.Message{Content: "bad utf-8 \xff"}},
		{Message: api.Message{Thinking: "again"}},
		{Message: api.Message{Thinking: "\u2029"}},
		{},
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

func TestResponsesDeltaSequenceAndEscaping(t *testing.T) {
	for _, id := range []string{"msg_🚀\"<&>\x00", strings.Repeat("m", 129)} {
		newConverter := func() *openai.ResponsesStreamConverter {
			return openai.NewResponsesStreamConverter("resp_1", id, "model", openai.ResponsesRequest{})
		}
		rec := httptest.NewRecorder()
		ctx, _ := gin.CreateTestContext(rec)
		w := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, stream: true, converter: newConverter()}
		ref := newConverter()
		for i := range 1010 {
			chunk := api.ChatResponse{CreatedAt: time.Unix(942, 0), Done: i == 1009}
			text := fmt.Sprintf("ação %d <&>\"\\\n", i)
			switch i {
			case 77:
				text = strings.Repeat("<", 256)
			case 88:
				text = strings.Repeat("a", maxRetainedEventFrame+1)
			case 98:
				text = "\u2029\xff"
			}
			if i < 84 {
				chunk.Message.Thinking = text
			} else {
				chunk.Message.Content = text
			}
			var want strings.Builder
			for _, event := range ref.Process(chunk) {
				body, err := json.Marshal(event.Data)
				if err != nil {
					t.Fatal(err)
				}
				fmt.Fprintf(&want, "event: %s\ndata: %s\n\n", event.Event, body)
			}
			rec.Body.Reset()
			if err := w.WriteModelResponse(chunk); err != nil {
				t.Fatal(err)
			}
			if rec.Body.String() != want.String() || cap(w.frames.scratch) > maxRetainedEventFrame {
				t.Fatalf("mismatch at chunk %d, retained %d bytes", i, cap(w.frames.scratch))
			}
		}
	}
}

func TestResponsesDeltaStopsOnShortWrite(t *testing.T) {
	ctx, _ := gin.CreateTestContext(httptest.NewRecorder())
	w := &ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, stream: true,
		converter: openai.NewResponsesStreamConverter("resp", "msg", "model", openai.ResponsesRequest{})}
	// Force a short write on a continuing token, after the initial events.
	frame := api.ChatResponse{Message: api.Message{Content: "ação"}}
	if err := w.WriteModelResponse(frame); err != nil {
		t.Fatal(err)
	}
	dst := &deltaShortWriter{ResponseWriter: ctx.Writer, writes: 2}
	w.ResponseWriter = dst
	if err := w.WriteModelResponse(frame); !errors.Is(err, io.ErrShortWrite) || !w.streamClosed {
		t.Fatalf("err=%v closed=%v", err, w.streamClosed)
	}
	if err := w.WriteModelResponse(frame); err != nil || dst.writes != 3 {
		t.Fatalf("late write %d: %v", dst.writes, err)
	}
}

func TestChatDeltaWireMatchesStreamChunks(t *testing.T) {
	stamp := time.Unix(123, 0)
	frames := []api.ChatResponse{
		{Model: "one", Message: api.Message{Thinking: "olá 🌍"}},
		{Model: "two", Message: api.Message{Content: "é<&>\n\u2028"}},
		{Model: "three", Message: api.Message{Thinking: "plan", Content: "answer"}},
		{Message: api.Message{ToolCalls: []api.ToolCall{{ID: "c", Function: api.ToolCallFunction{Name: "read"}}}}},
		{Message: api.Message{Content: "token"}, Logprobs: []api.Logprob{{}}},
		{},
		{Message: api.Message{Thinking: "more"}},
		{Model: "last", Message: api.Message{Content: "end"}, Done: true, DoneReason: "stop"},
	}
	// Exercise both an ordinary opening and a first chunk that splits into
	// separate reasoning and content events before any delta can be reused.
	for _, start := range []int{0, 2} {
		rec := httptest.NewRecorder()
		ctx, _ := gin.CreateTestContext(rec)
		w := &ChatWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, stream: true, id: "chat_1"}
		var want strings.Builder
		appendFrame := func(chunk openai.ChatCompletionChunk) {
			data, err := json.Marshal(chunk)
			if err != nil {
				t.Fatal(err)
			}
			fmt.Fprintf(&want, "data: %s\n\n", data)
		}
		for i, frame := range frames[start:] {
			frame.CreatedAt = stamp.Add(time.Duration(i) * time.Second)
			if err := w.WriteModelResponse(frame); err != nil {
				t.Fatal(err)
			}
			frame.CreatedAt = stamp
			for _, chunk := range openai.ToStreamChunks(w.id, frame, i == 0) {
				appendFrame(chunk)
			}
			if frame.Done {
				appendFrame(openai.FinishChunk(w.id, frame, true))
				want.WriteString("data: [DONE]\n\n")
			}
			if got := rec.Body.String(); got != want.String() {
				t.Fatalf("start %d frame %d: got %s, want %s", start, i, got, want.String())
			}
		}
	}
}

func TestCompleteDeltaWireMatchesStreamChunks(t *testing.T) {
	frames := []api.GenerateResponse{
		{Model: "one", Response: "olá 🌍"},
		{Model: "two", Logprobs: []api.Logprob{{TokenLogprob: api.TokenLogprob{Bytes: []int{0xc3}}}}},
		{Model: "three", Response: "a<&>\n\u2028"},
		{Logprobs: []api.Logprob{{TokenLogprob: api.TokenLogprob{Bytes: []int{0xa9}}}, {TokenLogprob: api.TokenLogprob{Token: "!"}}}},
		{Response: "x", DoneReason: "length"},
		{},
		{Response: "\xff"},
		{Model: "last", Response: "end", Done: true, DoneReason: "stop", Metrics: api.Metrics{EvalCount: 9}},
	}
	// Exercise streams that establish the timestamp with and without logprobs.
	for _, start := range []int{0, 1} {
		rec := httptest.NewRecorder()
		ctx, _ := gin.CreateTestContext(rec)
		w := CompleteWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, stream: true, id: "cmpl_1",
			streamOptions: &openai.StreamOptions{IncludeUsage: true}}
		var state openai.CompletionStreamState
		var want strings.Builder
		appendFrame := func(chunk openai.CompletionChunk) {
			data, err := json.Marshal(chunk)
			if err != nil {
				t.Fatal(err)
			}
			fmt.Fprintf(&want, "data: %s\n\n", data)
		}
		for i, frame := range frames[start:] {
			frame.CreatedAt = time.Unix(int64(123+i), 0)
			if err := w.WriteModelResponse(frame); err != nil {
				t.Fatal(err)
			}
			chunk := state.Chunk(w.id, frame)
			appendFrame(chunk)
			if frame.Done {
				u := openai.ToUsageGenerate(frame)
				chunk.Usage = &u
				chunk.Timings = openai.ToTimings(frame.Metrics)
				chunk.Choices = []openai.CompleteChunkChoice{}
				appendFrame(chunk)
				want.WriteString("data: [DONE]\n\n")
			}
			if got := rec.Body.String(); got != want.String() {
				t.Fatalf("start %d frame %d: got %s, want %s", start, i, got, want.String())
			}
		}
	}
}

func BenchmarkCompleteDeltaStream(b *testing.B) {
	rec := httptest.NewRecorder()
	rec.Body = nil
	ctx, _ := gin.CreateTestContext(rec)
	chunk := api.GenerateResponse{CreatedAt: time.Unix(123, 0), Model: "model", Response: " ação"}
	b.ReportAllocs()
	for b.Loop() {
		w := CompleteWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, stream: true, id: "cmpl_1"}
		for range 512 {
			if err := w.WriteModelResponse(chunk); err != nil {
				b.Fatal(err)
			}
		}
		if err := w.WriteModelResponse(api.GenerateResponse{Done: true}); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkChatDeltaStream(b *testing.B) {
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
			chunk := api.ChatResponse{CreatedAt: time.Unix(123, 0), Model: "model", Message: tc.msg}
			b.ReportAllocs()
			for b.Loop() {
				w := ChatWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, stream: true, id: "chat_1"}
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

func BenchmarkResponsesDynamicToolStream(b *testing.B) {
	rec := httptest.NewRecorder()
	rec.Body = nil
	ctx, _ := gin.CreateTestContext(rec)
	var output openai.ResponsesToolSearchOutput
	for i := range 8 {
		ns := openai.ResponsesTool{Type: "namespace", Name: fmt.Sprintf("files%d", i)}
		for j := range 8 {
			ns.Tools = append(ns.Tools, openai.ResponsesTool{Type: "function", Name: fmt.Sprintf("read%d", j),
				Parameters: map[string]any{"type": "object", "properties": map[string]any{"path": map[string]string{"type": "string"}}}})
		}
		raw, err := json.Marshal(ns)
		if err != nil {
			b.Fatal(err)
		}
		output.Tools = append(output.Tools, raw)
	}
	req := openai.ResponsesRequest{Input: openai.ResponsesInput{Items: []openai.ResponsesInputItem{output}}}
	var frames []api.ChatResponse
	for i := range 8 {
		frames = append(frames, api.ChatResponse{Message: api.Message{ToolCalls: []api.ToolCall{{
			ID: fmt.Sprint(i), Function: api.ToolCallFunction{Name: fmt.Sprintf("files%d.read1", i)},
		}}}})
	}
	frames = append(frames, api.ChatResponse{Done: true})
	b.ReportAllocs()
	for b.Loop() {
		w := ResponsesWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, stream: true,
			converter: openai.NewResponsesStreamConverter("resp_1", "msg_1", "model", req)}
		for _, frame := range frames {
			if err := w.WriteModelResponse(frame); err != nil {
				b.Fatal(err)
			}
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
