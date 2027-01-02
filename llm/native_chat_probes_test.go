package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func nativeWindowHistory(n int, tools bool) ChatRequest {
	const marker = `},{"content":"unicode ç"}, "messages":[{"content":"] ,"other":0}],"min_p":0`
	opts := api.DefaultOptions()
	opts.NumPredict = 65000
	req := ChatRequest{Options: &opts, Think: &api.ThinkValue{Value: "xhigh"}, Format: json.RawMessage(`{"type":"object","properties":{"messages":{"content":"custom"},"min_p":{"type":"number"}}}`)}
	req.Messages = make([]api.Message, n)
	if tools {
		req.Tools = api.Tools{{Type: "function", Function: api.ToolFunction{Name: "write"}}}
	}
	for i := range req.Messages {
		m := &req.Messages[i]
		m.Role = "user"
		m.Content = marker + " " + strconv.Itoa(i) + "\u2028\n\t\\<\u0000\xff"
		if i < 2 {
			m.Role = []string{"system", "developer"}[i]
		} else if i%2 == 0 {
			m.Role = "assistant"
			m.Thinking = "review\n" + marker
			if tools {
				arg := api.NewToolCallFunctionArguments()
				arg.Set("patch", strings.Repeat("if a < b { fmt.Printf(\"ação %d\", a) }\r\n", 4))
				arg.Set("marker", marker)
				m.ToolCalls = []api.ToolCall{{ID: strconv.Itoa(i), Function: api.ToolCallFunction{Name: "write", Index: i, Arguments: arg}}}
			}
		} else if tools {
			m.Role = "tool"
			m.ToolCallID = strconv.Itoa(i - 1)
			m.ToolName = "write"
		}
	}
	return req
}

func encodedWindow(t testing.TB, r *llamaServerRunner, req ChatRequest) []byte {
	t.Helper()
	req.Options = r.boundedChatOptions(req.Options)
	data, err := r.llamaServerChatRequest(req, true)
	if err != nil {
		t.Fatal(err)
	}
	data.CountTokens = true
	buf, err := encodeLlamaServerChatRequest(data)
	if err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestNativeWindowWire(t *testing.T) {
	r := countedChatRunner("", nil)
	for _, tools := range []bool{false, true} {
		req := nativeWindowHistory(72, tools)
		body := encodedWindow(t, r, req)
		saved := bytes.Clone(body)
		idx := indexNativeWindows(body, len(req.Messages))
		for keep := 0; keep <= 2; keep++ {
			for start := max(keep, 1); start < len(req.Messages); start++ {
				candidate := req
				candidate.Messages = append(req.Messages[:keep:keep], req.Messages[start:]...)
				want := encodedWindow(t, r, candidate)
				cut := idx.cut(start, []int{0, 1}[:keep], len(candidate.Messages))
				if cut.empty() || cut.size() != len(want) || !bytes.Equal(bytes.Join(cut[:], nil), want) {
					t.Fatalf("changed request, tools=%v start=%d keep=%d", tools, start, keep)
				}
			}
		}
		if !bytes.Equal(body, saved) {
			t.Fatal("edited original body")
		}
		for _, bad := range []nativeChatWire{
			idx.cut(1, nil, 9), idx.cut(0, nil, 72), idx.cut(4, []int{0, 2}, 70), idx.cut(72, nil, 0),
		} {
			if !bad.empty() {
				t.Fatal("did not fall back on ambiguous cut")
			}
		}
		for _, bad := range []nativeWindowIndex{
			indexNativeWindows(body, 71), indexNativeWindows(body, 73), indexNativeWindows(body, 1<<19),
			indexNativeWindows(append(bytes.Repeat([]byte(" "), 1<<20), body...), 72),
			indexNativeWindows(bytes.ReplaceAll(body, []byte(`,"messages":[`), []byte("other")), 72),
		} {
			if len(bad.starts) != 0 {
				t.Fatal("retained unsupported window")
			}
		}
	}
}

func TestNativeWindowProbeSubmission(t *testing.T) {
	const key = "window_key"
	req := nativeWindowHistory(72, true)
	req.Shift = false
	var want []byte
	var requests int
	fixture := func(r *http.Request) {
		if r.URL.Path == "/health" {
			return
		}
		if r.Header.Get(preparedChatHeader) != key || (r.URL.Path == "/apply-template" && r.Header.Get("X-Wildllama-Chat-No-Shift") != "65536") {
			t.Fatal("missing preparation or shift")
		}
		data, err := io.ReadAll(r.Body)
		if err != nil || !bytes.Equal(data, want) || r.ContentLength != int64(len(want)) {
			t.Fatalf("unexpected %s body len=%d header=%d want=%d err=%v", r.URL.Path, len(data), r.ContentLength, len(want), err)
		}
		replay, err := r.GetBody()
		if err != nil {
			t.Fatal(err)
		}
		defer replay.Close()
		repeated, err := io.ReadAll(replay)
		if err != nil || !bytes.Equal(repeated, want) {
			t.Fatal("changed replay")
		}
		requests++
	}
	r := countedChatRunner(`{"token_count":71000}`, fixture)
	r.cmd = fakeRunningCmd()
	probes := ChatSnapshotProbes{Runner: r, Key: key, Budget: 65536}
	var accepted PreparedChat
	var expectedSubmit []byte
	for _, start := range []int{0, 34, 12, 4, 10} {
		candidate := req
		if start != 0 {
			candidate.Messages = append(req.Messages[:2:2], req.Messages[start:]...)
		}
		want = encodedWindow(t, r, candidate)
		if start == 12 {
			r.client = countedChatRunner(`{"token_count":64000,"prepared":true,"prepared_n_predict":1536}`, fixture).client
		} else {
			r.client = countedChatRunner(`{"prompt":"ignored","token_count":71000}`, fixture).client
		}
		n, post, err := probes.Prepare(t.Context(), candidate, start, []int{0, 1})
		if len(probes.history.starts) != len(req.Messages) {
			t.Fatalf("failed to retain probe after start %d", start)
		}
		if err != nil || (start == 12) != (post != nil) || (start == 12) != (n == 64000) {
			t.Fatalf("%d: %d, %v", start, n, err)
		}
		if post != nil {
			accepted = post
			capped := cappedPreparedBody(want, req.Options.NumPredict, 1536)
			expectedSubmit = bytes.Join(capped[:], nil)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	cancelled := req
	cancelled.Messages = req.Messages[4:]
	if cut := probes.history.cut(4, nil, len(cancelled.Messages)); cut.empty() {
		t.Fatal("cancelled request did not exercise an indexed history")
	}
	if _, _, err := probes.Prepare(ctx, cancelled, 4, nil); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	req.Messages[33].Content = "changed"
	want = expectedSubmit
	if err := accepted(t.Context(), func(ChatResponse) {}); err != nil {
		t.Fatal(err)
	}
	if requests != 6 {
		t.Fatalf("%d submissions", requests)
	}
	req.Messages[1].Images = []api.ImageData{{1}}
	want = encodedWindow(t, r, req)
	if _, _, err := probes.Prepare(t.Context(), req, 0, nil); err != nil || probes.history.wire != nil {
		t.Fatalf("media included: %v", err)
	}
}

func BenchmarkNativeChatWindows(b *testing.B) {
	for _, tc := range []struct {
		name  string
		tools bool
		cuts  []int
	}{
		{"agent", true, []int{0, 1000, 500, 396, 300, 302}},
		{"plain", false, []int{0, 1000, 500, 396, 300, 302}},
		{"fit", true, []int{0}},
	} {
		req := nativeWindowHistory(1024, tc.tools)
		req.Shift = true
		for i := range req.Messages {
			m := &req.Messages[i]
			m.Content = "Revisar os resultados dos testes em llm/llama_server.go. Mudança " + strconv.Itoa(i)
			if m.Role == "assistant" {
				m.Thinking = "Vou verificar se há erros de compilação."
			}
			if len(m.ToolCalls) != 0 {
				m.ToolCalls[0].Function.Arguments.Set("marker", "llm/llama_server.go")
			}
		}
		for _, reuse := range []bool{false, true} {
			b.Run(tc.name+"/"+strconv.FormatBool(reuse), func(b *testing.B) {
				var start int
				r := countedChatRunner("", nil)
				r.client = &http.Client{Transport: nativeReplyFixture(func(r *http.Request) (*http.Response, error) {
					if n, e := io.Copy(io.Discard, r.Body); e != nil || n != r.ContentLength {
						b.Fatal("read failed")
					}
					if start >= 302 || tc.name == "fit" {
						return tokenBatchReply(`{"token_count":36000,"prepared":true}`).RoundTrip(r)
					}
					return tokenBatchReply(`{"token_count":81000}`).RoundTrip(r)
				})}
				var selected []api.Message
				b.ReportAllocs()
				for b.Loop() {
					probes := ChatSnapshotProbes{Runner: r, Key: "probe", Budget: 65536}
					for _, start = range tc.cuts {
						candidate := req
						if start != 0 {
							selected = append(append(selected[:0], req.Messages[:2]...), req.Messages[start:]...)
							candidate.Messages = selected
						}
						var err error
						if reuse {
							_, _, err = probes.Prepare(b.Context(), candidate, start, []int{0, 1})
						} else {
							_, _, err = r.PrepareChatSnapshot(b.Context(), candidate, "probe", 65536)
						}
						if err != nil {
							b.Fatal(err)
						}
					}
				}
			})
		}
	}
}
