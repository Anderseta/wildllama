package api

import (
	"bytes"
	"encoding/json"
	"reflect"
	"strings"
	"testing"
	"time"
)

func TestClientCompactText(t *testing.T) {
	var d streamTextDecoder
	for _, zone := range []*time.Location{time.UTC, time.FixedZone("local", -3*3600)} {
		for _, text := range []string{"", "ação", "東京 🚀", "\t\\\"<&>\r\n", `","thinking":"`, strings.Repeat("x", 1536)} {
			at := time.Unix(1700000000, 123456789).In(zone)
			for _, input := range []any{
				ChatResponse{Model: "qwen:latest", CreatedAt: at, Message: Message{Role: "assistant", Content: text}},
				ChatResponse{Model: "local", CreatedAt: at, Message: Message{Role: "assistant", Content: "ok", Thinking: text}},
				GenerateResponse{Model: "local", CreatedAt: at, Response: text, Thinking: "a\nb"},
			} {
				b, err := json.Marshal(input)
				if err != nil {
					t.Fatal(err)
				}
				want, got := reflect.New(reflect.TypeOf(input)).Interface(), reflect.New(reflect.TypeOf(input)).Interface()
				if err := json.Unmarshal(b, want); err != nil || !d.decode(b, got) {
					t.Fatalf("missed compact %T delta %q: %v", input, text, err)
				}
				clear(b)
				if !reflect.DeepEqual(want, got) {
					t.Fatalf("got %+v, want %+v", got, want)
				}
			}
		}
	}
}

func TestClientCompactTextFallback(t *testing.T) {
	const good = `{"model":"test","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"yes"},"done":false}`
	var d streamTextDecoder
	for _, change := range [][2]string{
		{"false", "true"}, {"false", `false,"error":"bad"`}, {"yes", `yes","tool_name":"test`},
		{"yes", `yes","content":"again`}, {"yes", `yes","thinking":"ok","thinking":"again`},
		{"yes", `\ud83d\ude80`}, {"yes", "\xff"}, {"yes", "\x00"}, {"yes", `\x20`}, {"yes", `\`},
		{"2026-", "wrong-"}, {"assistant", "tool"}, {"test", `te\"st`}, {"yes", strings.Repeat("a", 4096)},
	} {
		b := []byte(strings.Replace(good, change[0], change[1], 1))
		dst := ChatResponse{Model: "unchanged"}
		if d.decode(b, &dst) || !reflect.DeepEqual(dst, ChatResponse{Model: "unchanged"}) {
			t.Fatalf("unexpected compact decode %.200q", b)
		}
	}
}

func TestClientTextStreamTransitions(t *testing.T) {
	var wire bytes.Buffer
	enc := json.NewEncoder(&wire)
	var want, got []ChatResponse
	for i := range 128 {
		r := ChatResponse{Model: "local", CreatedAt: time.Unix(1700000000, int64(i)).UTC(), Message: Message{Role: "assistant", Content: "ação <tag>\n"}}
		switch i % 4 {
		case 0:
			r.Message.Thinking = "pense"
		case 1:
			r.GenerationProgress = &GenerationProgress{}
		case 2:
			r.Message.Content = "\u2028"
		}
		if i == 127 {
			r.Done, r.EvalCount = true, 42
		}
		if err := enc.Encode(r); err != nil {
			t.Fatal(err)
		}
		want = append(want, r)
	}
	body := &transportTestBody{reader: &wire}
	err := transportTestClient(200, body).Chat(t.Context(), &ChatRequest{}, func(frame ChatResponse) error {
		got = append(got, frame)
		return nil
	})
	if err != nil || !body.closed || !reflect.DeepEqual(got, want) {
		t.Fatalf("response mismatch, received %d frames, closed=%t err=%v", len(got), body.closed, err)
	}
}

func BenchmarkClientNativeDeltas(b *testing.B) {
	b.Setenv("OLLAMA_AUTH", "")
	for _, kind := range []string{"chat", "generate", "tools"} {
		b.Run(kind, func(b *testing.B) {
			var wire bytes.Buffer
			enc := json.NewEncoder(&wire)
			for i := range 512 {
				text := []string{"olá", "東京", "\t", "\n", `x < a && b > c`, `"exemplo"`, "🙂", "ação"}[i%8]
				at := time.Unix(1700000000, int64(i)*1001).UTC()
				var frame any
				if kind == "generate" {
					frame = GenerateResponse{Model: "fixture", CreatedAt: at, Response: text}
				} else {
					m := Message{Role: "assistant", Content: text}
					if i%3 == 0 {
						m.Thinking, m.Content = text, ""
					}
					if kind == "tools" {
						m.ToolCalls = []ToolCall{{ID: "call", Function: ToolCallFunction{Name: "read"}}}
					}
					frame = ChatResponse{Model: "fixture", CreatedAt: at, Message: m}
				}
				if err := enc.Encode(frame); err != nil {
					b.Fatal(err)
				}
			}
			wire.WriteString("{\"done\":true}\n")
			payload := wire.Bytes()
			b.ReportAllocs()
			for b.Loop() {
				c := transportTestClient(200, &transportTestBody{reader: bytes.NewReader(payload)})
				count := 0
				var err error
				if kind == "generate" {
					err = c.Generate(b.Context(), &GenerateRequest{}, func(GenerateResponse) error { count++; return nil })
				} else {
					err = c.Chat(b.Context(), &ChatRequest{}, func(ChatResponse) error { count++; return nil })
				}
				if err != nil || count != 513 {
					b.Fatalf("frames=%d, err=%v", count, err)
				}
			}
		})
	}
}
