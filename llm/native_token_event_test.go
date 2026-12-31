package llm

import (
	"bytes"
	"encoding/json"
	"io"
	"net/http"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/internal/streamio"
	"golang.org/x/sync/semaphore"
)

const (
	compactCompletionFixture = `{"index":0,"content":"olá 文","tokens":[56],"stop":false,"id_slot":0,"tokens_predicted":128,"tokens_evaluated":12}`
	compactChatFixture       = `{"choices":[{"finish_reason":null,"index":0,"delta":{"content":"olá 文"}}],"created":1795000000,"id":"chatcmpl-f","model":"fixture","system_fingerprint":"b1234","object":"chat.completion.chunk"}`
	compactToolFixture       = `{"choices":[{"finish_reason":null,"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"olá 文"}}]}}],"created":1795000000,"id":"chatcmpl-f","model":"fixture","system_fingerprint":"b1234","object":"chat.completion.chunk"}`
)

func TestNativeTokenFrameParity(t *testing.T) {
	check := func(s string, wantCompact bool) {
		t.Helper()
		var decode func([]byte) bool
		var got, want any
		if strings.HasPrefix(s, `{"index"`) || strings.HasPrefix(s, `{"content":`) {
			var event nativeCompletionEvent
			decode = event.DecodeCompactEvent
			got, want = &event.llamaServerCompletionResponse, &llamaServerCompletionResponse{}
		} else {
			var event nativeChatEvent
			decode = event.DecodeCompactEvent
			got, want = &event.llamaServerChatResponse, &llamaServerChatResponse{}
		}
		line := []byte(s)
		compact := decode(line)
		if compact != wantCompact {
			t.Fatalf("compact=%v for %q", compact, s)
		}
		if !compact && !reflect.DeepEqual(got, want) {
			t.Fatalf("changed destination before fallback for %q", s)
		}
		var err error
		if !compact {
			err = json.Unmarshal(line, got)
		}
		// Compact tool continuations are consumed before the next Scan.
		// Compare the owned text, just as the accumulator sees it.
		if chat, ok := got.(*llamaServerChatResponse); compact && ok && len(chat.Choices) > 0 {
			for i := range chat.Choices[0].Delta.ToolCalls {
				args := &chat.Choices[0].Delta.ToolCalls[i].Function.Arguments
				if args.fragment != nil {
					args.text, args.fragment = string(args.fragment), nil
				}
			}
		}
		refErr := json.Unmarshal(line, want)
		clear(line) // scanner storage can be overwritten before callbacks release text
		if (err == nil) != (refErr == nil) || err == nil && !reflect.DeepEqual(got, want) {
			t.Fatalf("frame %q changed result: got %+v (%v), want %+v (%v)", s, got, err, want, refErr)
		}
	}
	for _, frame := range []string{compactCompletionFixture, `{"content":"olá 文","stop":false}`, compactChatFixture, compactToolFixture, strings.Replace(compactChatFixture, "content", "reasoning_content", 1)} {
		check(frame, true)
		check(strings.Replace(frame, "olá 文", "", 1), true)
		for _, token := range []string{`"hi\n\"!"`, `"é\/\t\r\b\f\\文"`, `"\\u\\n"`, `"` + strings.Repeat(`\n`, 64) + `"`} {
			check(strings.Replace(frame, `"olá 文"`, token, 1), true)
		}
		for _, token := range []string{
			`"\ud83d\ude80"`, `"\ud800"`, `"\a"`, `"line\n\q"`, `"x\`, "\"\\n\xff\"", `"` + strings.Repeat(`\n`, 65) + `"`,
			`null`, "\"\xff\"", "\"\t\"", `"text","error":"bad"`, `"old","content":"new"`, `"text","tool_calls":[]`,
		} {
			check(strings.Replace(frame, `"olá 文"`, token, 1), false)
		}
		for _, tail := range []string{`,"error":"bad"}`, `,"new_field":true}`, `} {}`, ``} {
			check(frame[:len(frame)-1]+tail, false)
		}
	}
	for _, counter := range []string{"00", "01", "1.0", "1e2", "-1", "1x", "", "𝟘"} {
		check(strings.Replace(compactCompletionFixture, "56", counter, 1), false)
		check(strings.Replace(compactChatFixture, "1795000000", counter, 1), false)
		check(strings.Replace(compactToolFixture, `0,"function"`, counter+`,"function"`, 1), false)
	}
	check(strings.Replace(compactToolFixture, `0,"function"`, `18,"function"`, 1), true)
	for _, extra := range []string{`null,`, `18446744073709551616,`, `0,"id":"start",`, `0,"type":"unknown",`, `0,"error":"bad",`, `0},{"index":1,`} {
		check(strings.Replace(compactToolFixture, `0,"function"`, extra+`"function"`, 1), false)
	}
	check(strings.Replace(compactChatFixture, "fixture", `m\"x`, 1), false)
	check(strings.Replace(compactChatFixture, "null", `"stop"`, 1), false)
	check(strings.Replace(compactCompletionFixture, "false", "true", 1), false)
}

func BenchmarkNativeChatMetadata(b *testing.B) {
	// Include scanner, callbacks and terminal validation without a network
	// round trip. Alternate payloads and refresh the timestamp every 32 tokens.
	base := strings.Replace(compactChatFixture, "fixture", "local-model-32B-Instruct-Q4_K_M", 1)
	base = strings.Replace(base, "chatcmpl-f", "chatcmpl-eM52AYhQz0xwdM4U8qkEX4kL", 1)
	var stream strings.Builder
	for i := range 1024 {
		frame := strings.Replace(base, "1795000000", strconv.Itoa(1795000000+i/32), 1)
		if i%2 == 0 {
			frame = strings.Replace(frame, "olá 文", `\n    \"code\"`, 1)
		}
		stream.WriteString("data: " + frame + "\n\n")
	}
	stream.WriteString("data: " + `{"choices":[{"finish_reason":"stop"}]}` + "\n\ndata: [DONE]\n\n")
	runner := llamaServerRunner{sem: semaphore.NewWeighted(1)}
	runner.client = &http.Client{Transport: nativeReplyFixture(func(req *http.Request) (*http.Response, error) {
		body := stream.String()
		if req.URL.Path == "/health" {
			body = `{"status":"ok"}`
		}
		return &http.Response{StatusCode: 200, ContentLength: int64(len(body)), Body: io.NopCloser(strings.NewReader(body))}, nil
	})}
	b.ReportAllocs()
	for b.Loop() {
		count := 0
		err := runner.Chat(b.Context(), ChatRequest{}, func(resp ChatResponse) {
			if resp.Message.Content != "" {
				count++
			}
		})
		if err != nil || count != 1024 {
			b.Fatal(count, err)
		}
	}
}

func TestNativeToolDeltaEscapes(t *testing.T) {
	for _, s := range []string{
		`"pt-br ação"`, `"\\\"\n\t"`, `"\ud83d\ude80"`, `"\ud801"`, `"x\q"`, `""`,
		`"x" "y"`, `null`, `{}`, "\"\xff\"", `"` + strings.Repeat(`\t`, 65) + `"`,
	} {
		buf := []byte(s)
		var argument nativeToolArgumentDelta
		var expected string
		want := json.Unmarshal(buf, &expected)
		got := argument.UnmarshalJSON(buf)
		clear(buf)
		if (got == nil) != (want == nil) || got == nil && (argument.text != expected || argument.null != (s == "null")) {
			t.Fatalf("mismatch %q: %#v %v, want %q %v", s, argument, got, expected, want)
		}
	}
}

func TestNativeChatRechecksChangedMetadata(t *testing.T) {
	// Reuse the same line storage as an SSE scanner. A borrowed suffix
	// would silently accept a same-length corruption of an earlier frame.
	var event nativeChatEvent
	var line [4096]byte
	check := func(frame string, ok bool) {
		t.Helper()
		event.llamaServerChatResponse = llamaServerChatResponse{}
		wire := line[:copy(line[:], frame)]
		if event.DecodeCompactEvent(wire) != ok {
			t.Fatalf("expected compact=%v for %q", ok, frame)
		}
		if !ok && len(event.Choices) != 0 {
			t.Fatal("invalid frame published a choice")
		}
	}
	check(compactChatFixture, true)
	check(strings.Replace(compactChatFixture, "olá 文", "response", 1), true)
	check(strings.Replace(compactChatFixture, "1795000000", "0795000000", 1), false)
	check(strings.Replace(compactChatFixture, "fixture", `fix\qre`, 1), false)
	check(strings.Replace(compactChatFixture, "chunk", "error", 1), false)
	check(strings.Replace(compactChatFixture, "1795000000", "1795000001", 1), true)
	check(compactToolFixture, true)
	check(compactToolFixture[:len(compactToolFixture)-1]+`,"error":"late"}`, false)
	check(strings.Replace(compactChatFixture, "fixture", strings.Repeat("model", 200), 1), true)
	check(compactChatFixture, true)
}

func TestNativeTokenEventFraming(t *testing.T) {
	thinking := strings.Replace(compactChatFixture, "content", "reasoning_content", 1)
	body := "data: " + thinking + "\n" + "data: " + compactChatFixture + "\n" + "event: error\ndata: " + compactChatFixture + "\n"
	scanner := streamio.NewLineScanner(strings.NewReader(body), 32, 512)
	var events streamio.EventDecoder
	var first [1]llamaServerChatChoice
	var retained []string
	var dst nativeChatEvent
	for scanner.Scan() {
		first[0] = llamaServerChatChoice{}
		dst.llamaServerChatResponse = llamaServerChatResponse{Choices: first[:0]}
		line, failed, err := events.Read(t.Context(), scanner, &dst, 512)
		if err != nil {
			t.Fatal(err)
		}
		if len(line) == 0 {
			continue
		}
		if failed {
			if !bytes.Equal(line, []byte(compactChatFixture)) || len(dst.Choices) != 0 {
				t.Fatal("explicit SSE error reached normal decoder")
			}
			retained = append(retained, "error")
			continue
		}
		delta := dst.Choices[0].Delta
		retained = append(retained, delta.Content, delta.ReasoningContent)
	}
	if scanner.Err() != nil || !reflect.DeepEqual(retained, []string{"", "olá 文", "olá 文", "", "error"}) {
		t.Fatal(retained, scanner.Err())
	}
}

func TestNativeTokenStreamRetainedText(t *testing.T) {
	// Cross several scanner and text block boundaries, including a long
	// unescaped token and a standard JSON escape between compact frames.
	var stream strings.Builder
	var want, got []string
	for i := range 80 {
		text := strings.Repeat(string(rune('A'+i%26)), 64+i)
		if i == 40 {
			text = strings.Repeat("δ", 300)
		} else if i%7 == 0 {
			text += "\n\t"
		}
		wire, _ := json.Marshal(text)
		stream.WriteString("data: " + strings.Replace(compactCompletionFixture, `"olá 文"`, string(wire), 1) + "\n\n")
		want = append(want, text)
	}
	stream.WriteString("data: {\"stop\":true}\n\n")
	runner, _, _ := terminalTestRunner(t, stream.String(), nil)
	err := runner.Completion(t.Context(), CompletionRequest{Prompt: "fixture"}, func(resp CompletionResponse) {
		if !resp.Done {
			got = append(got, resp.Content)
		}
	})
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("retained text changed across token frames: count=%d, err=%v", len(got), err)
	}
}

// Compare the two destinations on the same stream without HTTP variance.
// BenchmarkNativeTokenStream separately includes loopback and callbacks.
func BenchmarkNativeTokenEventDecode(b *testing.B) {
	for _, tc := range []struct{ name, frame string }{
		{"completion", compactCompletionFixture}, {"chat", compactChatFixture},
		{"chat-code", strings.Replace(compactChatFixture, "olá 文", `\n    \"x\" =`, 1)},
		{"tool-arguments", strings.Replace(compactToolFixture, "olá 文", `\\n    \\\"x\\\" =`, 1)},
	} {
		body := strings.Repeat("data: "+tc.frame+"\n\n", 1024)
		for _, mode := range []string{"json", "compact"} {
			b.Run(tc.name+"/"+mode, func(b *testing.B) {
				var completion nativeCompletionEvent
				var chat nativeChatEvent
				var choices [1]llamaServerChatChoice
				var dst any = &completion.llamaServerCompletionResponse
				if mode == "compact" {
					dst = &completion
				}
				if tc.name != "completion" {
					dst = &chat.llamaServerChatResponse
					if mode == "compact" {
						dst = &chat
					}
				}
				b.ReportAllocs()
				for b.Loop() {
					chat.text.Reset()
					completion.text.Reset()
					var events streamio.EventDecoder
					scanner := streamio.NewLineScanner(strings.NewReader(body), llamaServerStreamInitialBufferSize, llamaServerStreamMaxBufferSize)
					for scanner.Scan() {
						if tc.name != "completion" {
							choices[0] = llamaServerChatChoice{}
							chat.llamaServerChatResponse = llamaServerChatResponse{Choices: choices[:0]}
						} else {
							completion.llamaServerCompletionResponse = llamaServerCompletionResponse{}
						}
						if _, failed, err := events.Read(b.Context(), scanner, dst, llamaServerStreamMaxBufferSize); failed || err != nil {
							b.Fatal(err)
						}
					}
					if scanner.Err() != nil {
						b.Fatal(scanner.Err())
					}
				}
			})
		}
	}
}
