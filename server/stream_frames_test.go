package server

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http/httptest"
	"strconv"
	"testing"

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
