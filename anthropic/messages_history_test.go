package anthropic

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"
)

func TestMessageContentReplay(t *testing.T) {
	for _, input := range []string{
		`{"role":"user","content":null}`, `{"role":"user"}`, `{"content":[]}`,
		`{"CONTENT":{},"content":"last","role":"user"}`,
		`{"content":"old","con\u0074ent":42}`,
		`{"role":"assistant","content":[{"type":"tool_use","name":"f","id":"0","input":{"n":9007199254740993}}],"content":[{"type":"text","text":"new"}]}`,
		`{"role":"assistant","content":[{"type":"text","text":3}]}`,
		`{"role":"user","content":"bad ` + "\xff" + `\ud800"}`,
		`{"role":"user","content":"` + strings.Repeat(`\u003c\"á\"\u003e\n\t`, 4096) + `"}`,
	} {
		var old struct {
			Role    string          `json:"role"`
			Content json.RawMessage `json:"content"`
		}
		wantErr := json.Unmarshal([]byte(input), &old)
		want := MessageParam{Role: old.Role}
		if wantErr == nil {
			if len(old.Content) > 0 && (old.Content[0] == '"' || old.Content[0] == 'n') {
				var text string
				wantErr = json.Unmarshal(old.Content, &text)
				want.Content = textContent(text)
			} else {
				wantErr = json.Unmarshal(old.Content, &want.Content)
			}
		}
		prior := MessageParam{Role: "assistant", Content: []ContentBlock{{Type: "tool_use", ID: "old"}}}
		got := prior
		data := []byte(input)
		err := json.Unmarshal(data, &got)
		clear(data)
		if wantErr != nil {
			want = prior
		}
		if fmt.Sprint(err) != fmt.Sprint(wantErr) || !reflect.DeepEqual(got, want) {
			t.Fatalf("input %q: got %+v, %v, want %+v, %v", input, got, err, want, wantErr)
		}
	}
}

func TestMessageResultOrder(t *testing.T) {
	chunks := []ContentBlock{
		{Type: "text", Text: ptr("a")},
		{Type: "tool_result", ToolUseID: "one", Content: []ContentBlock{{Type: "text", Text: ptr("one")}}},
		{Type: "text", Text: ptr("b")},
		{Type: "tool_result", ToolUseID: "two", Content: []any{map[string]any{"type": "text", "text": "t"}, map[string]any{"type": "text", "text": "wo"}}},
	}
	for _, tc := range []struct {
		role string
		want []string
	}{
		{"USER", []string{"tool:one:one", "tool:two:two", "user::ab"}},
		{"assistant", []string{"assistant::a", "tool:one:one", "assistant::b", "tool:two:two"}},
	} {
		r, err := FromMessagesRequest(MessagesRequest{Messages: []MessageParam{{Role: tc.role, Content: chunks}}})
		if err != nil {
			t.Fatal(err)
		}
		var got []string
		for _, m := range r.Messages {
			got = append(got, m.Role+":"+m.ToolCallID+":"+m.Content)
		}
		if !reflect.DeepEqual(got, tc.want) {
			t.Fatalf("got %q want %q", got, tc.want)
		}
	}
	r, err := FromMessagesRequest(MessagesRequest{Messages: make([]MessageParam, 3)})
	if err != nil || r.Messages != nil {
		t.Fatal("empty history changed", err)
	}
}

func BenchmarkMessagesToolResults(b *testing.B) {
	text := strings.Repeat("if (n < limit) { next() }\n", 320)
	for _, parts := range []int{1, 4} {
		var blocks []any
		for range parts {
			blocks = append(blocks, map[string]any{"type": "text", "text": text})
		}
		var req MessagesRequest
		for range 16 {
			req.Messages = append(req.Messages, MessageParam{Role: "user", Content: []ContentBlock{{Type: "tool_result", ToolUseID: "t", Content: blocks}}})
		}
		b.Run(fmt.Sprint(parts), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				r, err := FromMessagesRequest(req)
				if err != nil || len(r.Messages) != 16 || len(r.Messages[15].Content) != parts*len(text) {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkMessagesUserText(b *testing.B) {
	for _, num := range []int{1, 512} {
		text := strings.Repeat("if (n < limit && ok) { next(\"ação\") }\n", num)
		data, _ := json.Marshal(map[string]string{"role": "user", "content": text})
		b.Run(fmt.Sprint(num), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				var m MessageParam
				if err := json.Unmarshal(data, &m); err != nil || *m.Content[0].Text != text {
					b.Fatal(err)
				}
			}
		})
	}
}
