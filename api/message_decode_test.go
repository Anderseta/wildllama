package api

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func TestMessagePlainAndFallback(t *testing.T) {
	type Alias Message
	for _, s := range []string{
		`{"role":"user","content":"texto acentuado 日 🔣"}`,
		`{"role":"tool","tool_call_id":"call_1","content":"oi\n\r\t","tool_name":"f"}`,
		`{"content":"Olá \\ \"\u003C\u0026","role":"tool","tool_call_id":"","tool_name":"a\/b"}`,
		`{"content":"回答","thinking":"` + strings.Repeat(`ação\n \u003E / \\\"`, 100) + `","role":"assistant"}`,
		`{"tool_name":"foo","role":"tool","tool_name":"bar"}`,
		`{"role":"tool","content":"","content":"b"}`,
		`{"role":"assistant","thinking":"\ud800","content":"answer"}`,
		`{"role":"assistant","thinking":"\x","content":"answer"}`,
		`{"role":"assistant","thinking":"\u003c","content":"x" "tool_name":"y"}`,
		`{"role":"tool","content":"x","tool_name":"a\"}`,
		`{"role":"tool","content":"x","tool_call_id":"` + "\xff" + `"}`,
		`{"role":"assistant","content":""}`, `{"role":"system","content":"ok"}`,
		`{"content":"","role":"assistant"}`, `{"content":"Olá\n\"世界\"","role":"user"}`,
		`{"content":"instrução","role":"system"}`, `{"content":"text","thinking":"extra","role":"assistant"}`,
		`{"content":"a","content":"b","role":"user"}`, `{"content":"\ud800","role":"user"}`,
		`{"content":"a\n","role":"user","role":"assistant"}`, `{"content":"bad\","role":"user"}`,
		`{"content":"` + strings.Repeat(`\t\n\"\\\b\r\f\/日`, 300) + `","role":"user"}`,
		`{"content":"` + strings.Repeat(`if (a \u003c b \u0026\u0026 b \u003E 0) { print(\"\\u003c\"); }\n`, 128) + `","role":"user"}`,
		`{"role":"user","content":"\u003C\u003e\u0026\u003c\u003E"}`,
		`{"role":"user","content":"\u003c\ud800\u003e"}`, `{"role":"user","content":"\u003c\u00"}`,
		`{"role":"user","content":"first","content":"next"}`,
		`{"role":"user","content":"bad` + "\x00" + `value"}`,
		`{"role":"assistant","content":"bad"quote"}`,
		`{"role":"user","content":"\\escaped\n\"text\""}`,
		`{"role":"ASSISTANT","content":"ação 你好 🔣","thinking":"..."}`,
		`{"role":"TOOL","tool_name":"find","content":"x\n\t\r\b\f\/\"\\","tool_call_id":"id"}`,
		`{"role":"system","role":"USER","content":"a","content":"b"}`,
		`{"role":"user","Content":"FOO","content":null}`,
		`{"role":"assistant","thinking":"x","tool_calls":[{"function":{"name":"fn","arguments":{"x":[2]}}}]}`,
		`{"role":"user","images":["YWJj"]}`,
		`{"role":"tool","content":"\uD801\uDC00\uD801\u003c"}`,
		`{"Role":"user","extra":{"v":"ignored"}}`,
		`{"role":"user","content":"` + "\xff" + `"}`,
		`{"role":"user","content":true}`, `{"role":"assistant","content":"\x"}`,
		`{"role":`, `{}`, `null`, `[]`,
	} {
		wire := []byte(s)
		var a Alias
		wantErr := json.Unmarshal(wire, &a)
		want := Message(a)
		want.Role = strings.ToLower(want.Role)
		prev := Message{Role: "old", Content: "old", Images: []ImageData{{1}}}
		got := prev
		gotErr := got.UnmarshalJSON(wire)
		if wantErr != nil {
			if gotErr == nil || gotErr.Error() != wantErr.Error() || !reflect.DeepEqual(got, prev) {
				t.Fatalf("%q: error/target changed: %v vs %v, %#v", s, gotErr, wantErr, got)
			}
			continue
		}
		clear(wire)
		if gotErr != nil || !reflect.DeepEqual(got, want) {
			t.Fatalf("%q: %#v != %#v (%v)", s, got, want, gotErr)
		}
	}
}

func TestMessageEscapedReplay(t *testing.T) {
	type alias Message
	check := func(wire []byte) {
		t.Helper()
		var want alias
		expected := json.Unmarshal(wire, &want)
		var got Message
		err := got.UnmarshalJSON(wire)
		clear(wire)
		if expected != nil {
			if err == nil || err.Error() != expected.Error() {
				t.Fatalf("decoding error %v, want %v", err, expected)
			}
		} else if err != nil || !reflect.DeepEqual(got, Message(want)) {
			t.Fatalf("unexpected output %+v, %v", got, err)
		}
	}
	for c := range 256 {
		for _, prefix := range []string{"a", "texto 日\\n", strings.Repeat("x", 513)} {
			check([]byte(`{"role":"assistant","content":"` + prefix + "\\" + string([]byte{byte(c)}) + `tail"}`))
		}
	}
	for _, suffix := range []string{
		`\uD801\uDC00`, `\uD801`, `\u0000`, `\`, `\t\n\"\\\b\r\f\/`,
		`","thinking":"other`, `","content":"replacement`, "\xff", "\x00",
	} {
		check([]byte(`{"role":"user","content":"ação\n` + suffix + `"}`))
	}
}

func BenchmarkChatStringTurns(b *testing.B) {
	for _, tc := range []struct {
		name  string
		msg   Message
		count int
	}{
		{"tools", Message{Role: "tool", ToolCallID: "call_A", ToolName: "shell", Content: "linha 1\nlinha 2\n"}, 256},
		{"file", Message{Role: "tool", ToolName: "read", ToolCallID: "x", Content: strings.Repeat("if a < 2 && b > 4 { return \"ação\" }\r\n", 8192)}, 1},
		{"thinking", Message{Role: "assistant", Content: "ok", Thinking: strings.Repeat("verificar os testes\n", 40)}, 128},
	} {
		b.Run(tc.name, func(b *testing.B) {
			msgs := make([]Message, tc.count)
			for i := range msgs {
				msgs[i] = tc.msg
			}
			raw, err := json.Marshal(ChatRequest{Model: "test", Messages: msgs})
			if err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				var r ChatRequest
				if err := json.Unmarshal(raw, &r); err != nil || len(r.Messages) != tc.count || r.Messages[0].Content != tc.msg.Content || r.Messages[0].Thinking != tc.msg.Thinking {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkChatPlainReplay(b *testing.B) {
	for _, tc := range []struct {
		name, content string
		count         int
	}{
		{"token", " mais", 1},
		{"history", strings.Repeat("Conversa em português. ", 6), 256},
		{"multiline", strings.Repeat("código: \"texto\"\n\t", 8), 256},
		{"document", strings.Repeat("Resposta do documento. ", 1<<14), 1},
		{"code", strings.Repeat("value := \"texto\"\n", 1<<14), 1},
	} {
		msg := Message{Role: "assistant", Content: tc.content}
		messages := make([]Message, tc.count)
		for i := range messages {
			messages[i] = msg
		}
		wire, err := json.Marshal(ChatRequest{Model: "demo", Messages: messages})
		if err != nil {
			b.Fatal(err)
		}
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				var req ChatRequest
				if err := json.Unmarshal(wire, &req); err != nil || len(req.Messages) != tc.count || req.Messages[0].Content != tc.content {
					b.Fatal("bad decode", err)
				}
			}
		})
	}
}

func BenchmarkChatCodePayload(b *testing.B) {
	source := strings.Repeat(`func f(a []int) { fmt.Print(\"ç\", a[0]) }\n\t`, 8192)
	for _, tc := range []struct{ name, item string }{
		{"sorted", `{"content":"` + source + `","role":"user"}`},
		{"roleFirst", `{"role":"user","content":"` + source + `"}`},
		{"patch", `{"role":"assistant","tool_calls":[{"function":{"name":"edit","arguments":{"path":"test.go","code":"` + source + `"}}}]}`},
		{"nested", `{"role":"assistant","tool_calls":[{"function":{"name":"edit","arguments":{"files":[{"path":"test.go","code":"` + source + `"}]}}}]}`},
		{"escaped", `{"role":"user","content":"` + strings.Repeat(`if i \u003c n \u0026\u0026 n \u003e 0 { run() }\n`, 8192) + `"}`},
	} {
		wire := []byte(`{"model":"example","messages":[` + tc.item + `]}`)
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				var req ChatRequest
				if err := json.Unmarshal(wire, &req); err != nil || len(req.Messages) != 1 {
					b.Fatal("invalid replay", err)
				}
			}
		})
	}
}
