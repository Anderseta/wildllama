package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
)

func TestStreamFrameLifetime(t *testing.T) {
	ch := make(chan any)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	var frames streamFrames[api.ChatResponse]
	done := make(chan struct{})
	go func() {
		defer close(done)
		r := api.ChatResponse{Model: "first"}
		frames.send(ctx, ch, &r)
		cancel()
		r.Model = "cancelled"
		frames.send(ctx, ch, &r)
		frames.send(ctx, ch, &r)
	}()
	first := (<-ch).(*api.ChatResponse)
	// The consumer may still be writing a frame when a client disconnects.
	<-done
	if first.Model != "first" {
		t.Fatalf("in-flight frame overwritten: %q", first.Model)
	}

	buffered := make(chan any, 3)
	for _, model := range []string{"a", "b", "c"} {
		frames.send(t.Context(), buffered, &api.ChatResponse{Model: model})
	}
	for _, want := range []string{"a", "b", "c"} {
		if got := (<-buffered).(api.ChatResponse).Model; got != want {
			t.Fatalf("buffered frame = %q, want %q", got, want)
		}
	}
}

func TestStreamFrameWire(t *testing.T) {
	for _, chat := range []bool{false, true} {
		var expected bytes.Buffer
		enc := json.NewEncoder(&expected)
		w := NewRecorder()
		c, _ := gin.CreateTestContext(w)
		c.Request = httptest.NewRequest("POST", "/", nil)
		ch := make(chan any)
		go func() {
			defer close(ch)
			ctx := c.Request.Context()
			var generate streamFrames[api.GenerateResponse]
			var delivery chatDelivery
			for i := range 257 {
				text := "ação <" + strconv.Itoa(i) + ">"
				reason := ""
				if i == 256 {
					reason = "stop"
				}
				if chat {
					r := api.ChatResponse{Model: "m", Message: api.Message{Role: "assistant", Content: text}, Done: reason != "", DoneReason: reason}
					_ = enc.Encode(r)
					delivery.emit(ctx, ch, &r)
				} else {
					r := api.GenerateResponse{Model: "m", Response: text, Done: reason != "", DoneReason: reason}
					_ = enc.Encode(r)
					generate.send(ctx, ch, &r)
				}
			}
			if chat {
				delivery.finish(ctx, ch, true)
			}
		}()
		streamResponse(c, ch)
		if !bytes.Equal(expected.Bytes(), w.Body.Bytes()) {
			t.Fatalf("chat=%t: stream differs from value encoding", chat)
		}
	}
}

func TestStreamTextDeltasMatchJSON(t *testing.T) {
	at := time.Date(2026, 1, 2, 3, 4, 5, 123400000, time.FixedZone("local", -3*3600))
	var frames []any
	for _, text := range []string{"", "word", "ação 東京", "a\n\t\u0000", "x\\\"<>&", "\u2028\u2029", "\xff", strings.Repeat("z", 8192)} {
		frames = append(frames,
			&api.ChatResponse{Model: "model", CreatedAt: at, Message: api.Message{Role: "assistant", Content: text}},
			&api.ChatResponse{Model: "model", CreatedAt: at.UTC(), Message: api.Message{Role: "assistant", Thinking: text}},
			&api.GenerateResponse{Model: "model", CreatedAt: at, Response: text, Thinking: "thought"},
			&api.GenerateResponse{Model: text, CreatedAt: at.UTC(), Response: "answer"},
		)
	}
	frames = append(frames,
		&api.ChatResponse{Message: api.Message{Role: "tool", Content: "value", ToolCallID: "id"}},
		&api.ChatResponse{Message: api.Message{Role: "assistant", Content: "answer", Thinking: "why"}, Metrics: api.Metrics{EvalCount: 8}},
		&api.ChatResponse{GenerationProgress: &api.GenerationProgress{}},
		&api.GenerateResponse{PromptProgress: &api.PromptProgress{}},
		&api.GenerateResponse{Response: "x", Context: []int{1, 2}},
		&api.GenerateResponse{Done: true, DoneReason: "stop"},
	)
	var want bytes.Buffer
	enc := json.NewEncoder(&want)
	ch := make(chan any, len(frames))
	for _, frame := range frames {
		if err := enc.Encode(frame); err != nil {
			t.Fatal(err)
		}
		ch <- frame
	}
	close(ch)
	w := NewRecorder()
	c, _ := gin.CreateTestContext(w)
	c.Request = httptest.NewRequest("POST", "/", nil)
	streamResponse(c, ch)
	if !bytes.Equal(w.Body.Bytes(), want.Bytes()) {
		t.Fatal("NDJSON stream differs from encoding/json")
	}
}

type textDeltaSink struct {
	*responseRecorder
	writes int
}

func (w *textDeltaSink) Write(data []byte) (int, error) {
	w.writes++
	return len(data), nil
}

func BenchmarkStreamTextDeltas(b *testing.B) {
	gin.SetMode(gin.TestMode)
	for _, kind := range []string{"chat", "generate", "mixed", "code", "long-model"} {
		b.Run(kind, func(b *testing.B) {
			const count = 512
			frames := make([]any, count)
			for i := range frames {
				at := time.Unix(1700000000, int64(i)*1001).UTC()
				if kind == "generate" {
					frames[i] = &api.GenerateResponse{Model: "fixture", CreatedAt: at, Response: "word"}
					continue
				}
				r := &api.ChatResponse{Model: "fixture", CreatedAt: at, Message: api.Message{Role: "assistant", Content: "word"}}
				if kind == "long-model" {
					r.Model = "huggingface.co/author/" + strings.Repeat("long-name-", 8) + "gguf:q4_k_m"
				}
				if kind == "code" {
					r.Message.Content = []string{"\t", "if a < b && c > d", " {\n", "\t\t", `fmt.Println("ok")`, "\n", "}\n"}[i%7]
				}
				if kind == "mixed" {
					switch i % 4 {
					case 0:
						r.Message.Content, r.Message.Thinking = "", "ação"
					case 1:
						r.Message.Content = "\n"
					case 2:
						r.Message.Content = "東京"
					}
				}
				frames[i] = r
			}
			b.ReportAllocs()
			for b.Loop() {
				w := &textDeltaSink{responseRecorder: NewRecorder()}
				c, _ := gin.CreateTestContext(w)
				c.Request = httptest.NewRequest("POST", "/", nil)
				ch := make(chan any, count+1)
				for _, frame := range frames {
					ch <- frame
				}
				if kind == "generate" {
					ch <- api.GenerateResponse{Done: true}
				} else {
					ch <- api.ChatResponse{Done: true}
				}
				close(ch)
				streamResponse(c, ch)
				if w.writes != count+1 {
					b.Fatal(w.writes)
				}
			}
		})
	}
}
