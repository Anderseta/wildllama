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

func TestDeltaSpanMatchesFreshFrames(t *testing.T) {
	const id = `a"content":"x"reasoning":"y`
	stamp := time.Unix(1234, 0)
	for _, chat := range []bool{true, false} {
		rec := httptest.NewRecorder()
		ctx, _ := gin.CreateTestContext(rec)
		w := &ChatWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, stream: true, id: id}
		c := &CompleteWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, stream: true, id: id}
		var state openai.CompletionStreamState
		first := true
		for round, model := range []string{`"text":"<&>`, "model", "", strings.Repeat("a", 512), "other"} {
			for i, text := range []string{
				"ab", "a", "olá 🌐", "x", "", "a\nb", "中文", "123",
				"line\u2028\u2029", "\xff", "\x00", "\"foo\\", "<&>", "p", "q",
				strings.Repeat("z", 2048), "`", strings.Repeat("界", 4096), "a", "b", "c",
				strings.Repeat("<", 256), "\n", strings.Repeat("&", 257), "\ufffd", "ok",
			} {
				rec.Body.Reset()
				var want strings.Builder
				emit := func(value any) {
					b, err := json.Marshal(value)
					if err != nil {
						t.Fatal(err)
					}
					fmt.Fprintf(&want, "data: %s\n\n", b)
				}
				var probs []api.Logprob
				if i == 13 {
					probs = []api.Logprob{{TokenLogprob: api.TokenLogprob{Token: text}}}
				}
				if chat {
					r := api.ChatResponse{Model: model, CreatedAt: stamp, Message: api.Message{Content: text}, Logprobs: probs}
					if round%2 == 0 || i%2 == 1 {
						r.Message.Thinking, r.Message.Content = text, ""
					}
					if i == 5 {
						r.Message.Thinking, r.Message.Content = "mixed", "result"
					}
					if err := w.WriteModelResponse(r); err != nil {
						t.Fatal(err)
					}
					for _, chunk := range openai.ToStreamChunks(id, r, first) {
						emit(chunk)
					}
					first = false
				} else {
					r := api.GenerateResponse{Model: model, CreatedAt: stamp, Response: text, Logprobs: probs}
					if err := c.WriteModelResponse(r); err != nil {
						t.Fatal(err)
					}
					emit(state.Chunk(id, r))
				}
				if got := rec.Body.String(); got != want.String() {
					t.Fatalf("chat=%v round=%d i=%d got %.400q want %.400q", chat, round, i, got, want.String())
				}
			}
		}
	}
}

type deltaShortWriter struct {
	gin.ResponseWriter
	writes int
}

func (w *deltaShortWriter) Write(p []byte) (int, error) {
	w.writes++
	if w.writes == 3 {
		return len(p) - 1, nil
	}
	return len(p), nil
}

func TestDeltaSpanShortWriteClosesStream(t *testing.T) {
	ctx, _ := gin.CreateTestContext(httptest.NewRecorder())
	dst := &deltaShortWriter{ResponseWriter: ctx.Writer}
	w := &ChatWriter{BaseWriter: BaseWriter{ResponseWriter: dst}, stream: true}
	for i := range 4 {
		err := w.WriteModelResponse(api.ChatResponse{Message: api.Message{Content: "token"}})
		if (i == 2 && !errors.Is(err, io.ErrShortWrite)) || (i != 2 && err != nil) {
			t.Fatalf("write %d: %v", i, err)
		}
	}
	if dst.writes != 3 || !w.streamClosed {
		t.Fatalf("writes %d closed %v", dst.writes, w.streamClosed)
	}
}

func BenchmarkChangingDeltas(b *testing.B) {
	for _, tc := range []struct {
		name string
		text []string
	}{
		{"prose", []string{" ação", "!", "continuação", " 42", "A", " 😊", " final", "\n"}},
		{"escaped", []string{"<html>", "\n", "\"", "\t", "\\", "\xff"}},
		{"switch", []string{"plano", "a"}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			rec := httptest.NewRecorder()
			rec.Body = nil
			ctx, _ := gin.CreateTestContext(rec)
			frame := api.ChatResponse{CreatedAt: time.Unix(123, 0), Model: "local-model"}
			b.ReportAllocs()
			for b.Loop() {
				w := ChatWriter{BaseWriter: BaseWriter{ResponseWriter: ctx.Writer}, stream: true, id: "chat_1"}
				for i := range 512 {
					frame.Message = api.Message{Content: tc.text[i%len(tc.text)]}
					if tc.name == "switch" && i%2 == 0 {
						frame.Message.Thinking, frame.Message.Content = frame.Message.Content, ""
					}
					if err := w.WriteModelResponse(frame); err != nil {
						b.Fatal(err)
					}
				}
			}
		})
	}
}
