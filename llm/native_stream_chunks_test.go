package llm

import (
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"

	"golang.org/x/sync/semaphore"
)

func nativeChunkRunner(body string) *llamaServerRunner {
	r := &llamaServerRunner{sem: semaphore.NewWeighted(1)}
	r.client = &http.Client{Transport: nativeReplyFixture(func(req *http.Request) (*http.Response, error) {
		reply := body
		if req.URL.Path == "/health" {
			reply = "{\"status\":\"ok\"}"
		}
		return &http.Response{StatusCode: 200, ContentLength: int64(len(reply)), Body: io.NopCloser(strings.NewReader(reply))}, nil
	})}
	return r
}

func nativeToolChunk(text string) string {
	raw, _ := json.Marshal(text)
	return "data: " + strings.Replace(compactToolFixture, "\"olá 文\"", string(raw), 1) + "\n\n"
}

const nativeToolHeader = "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"id0\",\"type\":\"function\",\"function\":{\"name\":\"write\"}}]}}]}\n\n"
const nativeToolStop = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n"

func TestNativeChunkToolOwnership(t *testing.T) {
	for _, piece := range []string{"Olá 文", "\u00e1\\n\\\"code\\\"", "", strings.Repeat("x", 8200)} {
		// Mix raw scanner bytes, escaped scratch and the general JSON path.
		wire := "event: error\n: ignored\n\n" + nativeToolHeader + nativeToolChunk("{\"a\":\"") +
			strings.Repeat(nativeToolChunk(piece), 23) + nativeToolChunk("\"}") + nativeToolStop
		var done int
		err := nativeChunkRunner(wire).Chat(t.Context(), ChatRequest{}, func(resp ChatResponse) {
			if !resp.Done {
				if len(resp.Message.ToolCalls) != 0 {
					t.Fatal("partial call leaked")
				}
				return
			}
			done++
			calls := resp.Message.ToolCalls
			if len(calls) != 1 || calls[0].ID != "id0" {
				t.Fatal("missing call")
				return
			}
			var want map[string]string
			if err := json.Unmarshal([]byte("{\"a\":\""+strings.Repeat(piece, 23)+"\"}"), &want); err != nil {
				t.Fatal(err)
			}
			if got, ok := calls[0].Function.Arguments.Get("a"); !ok || got != want["a"] {
				t.Fatal("tool argument changed after scanner reuse")
			}
		})
		if err != nil || done != 1 {
			t.Fatal(done, err)
		}
	}
}

func TestNativeChunkFilteredCompletion(t *testing.T) {
	for _, wire := range []string{
		`{"content":"olá 文","stop":false}`, `{"content":"\n\"test\"","stop":false}`,
		`{"content":"\ud855\ude00","stop":false}`, `{"content":"\q","stop":false}`,
		`{"content":null,"stop":false}`, `{"content":"a","stop":true}`,
		`{"content":"a","stop":false,"error":"bad"}`,
		`{"content":"a","stop":false,"content":"b"}`,
		`{"content":"a","stop":false}{}`,
	} {
		var event nativeCompletionEvent
		var want llamaServerCompletionResponse
		raw := []byte(wire)
		refErr := json.Unmarshal(raw, &want)
		if event.DecodeCompactEvent(raw) {
			clear(raw)
			if refErr != nil || want.Stop || want.Error != nil || event.Content != want.Content {
				t.Fatalf("wrong projection of %q", wire)
			}
		} else if event.Content != "" {
			t.Fatalf("published content on fallback for %q", wire)
		}
	}
}

func BenchmarkNativeStreamChunks(b *testing.B) {
	const n = 1024
	stop := "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n"
	for _, tc := range []struct {
		name, body       string
		completion, tool bool
	}{
		{"chat", strings.Repeat("data: "+compactChatFixture+"\n\n", n) + stop, false, false},
		{"filtered", strings.Repeat("data: "+`{"content":"olá 文","stop":false}`+"\n\ndata: "+`{"content":"next","stop":false}`+"\n\n", n/2) + "data: " + `{"stop":true}` + "\n\n", true, false},
		{"completion", strings.Repeat("data: "+compactCompletionFixture+"\n\ndata: "+strings.Replace(compactCompletionFixture, "olá 文", "next", 1)+"\n\n", n/2) + "data: {\"stop\":true}\n\n", true, false},
		{"plainLines", strings.Repeat(compactChatFixture+"\n", n) + stop, false, false},
		{"tool", nativeToolHeader + nativeToolChunk("{\"a\":\"") + strings.Repeat(nativeToolChunk(" content"), n) + nativeToolChunk("\"}") + nativeToolStop, false, true},
		{"toolCode", nativeToolHeader + nativeToolChunk("{\"a\":\"") + strings.Repeat(nativeToolChunk("    print(\\\"x\\\")\\n"), n) + nativeToolChunk("\"}") + nativeToolStop, false, true},
	} {
		b.Run(tc.name, func(b *testing.B) {
			r := nativeChunkRunner(tc.body)
			b.ReportAllocs()
			for b.Loop() {
				count := 0
				var err error
				if tc.completion {
					err = r.Completion(b.Context(), CompletionRequest{Prompt: "hi"}, func(resp CompletionResponse) {
						if resp.Content != "" {
							count++
						}
					})
				} else {
					err = r.Chat(b.Context(), ChatRequest{}, func(resp ChatResponse) {
						if resp.Message.Content != "" {
							count++
						}
						if len(resp.Message.ToolCalls) == 1 {
							count++
						}
					})
				}
				if err != nil || (tc.tool && count != 1) || (!tc.tool && count != n) {
					b.Fatal(count, err)
				}
			}
		})
	}
}
