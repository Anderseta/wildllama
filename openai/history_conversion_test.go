package openai

import (
	"strings"
	"testing"
)

func TestEmptyChatHistoryRemainsNil(t *testing.T) {
	for _, messages := range [][]Message{nil, {{Role: "user", Content: []any{}}}} {
		chat, err := FromChatRequest(ChatCompletionRequest{Messages: messages})
		if err != nil || chat.Messages != nil {
			t.Fatalf("empty history: chat=%+v error=%v", chat, err)
		}
	}
}

func TestResponsesHistoryToolReplay(t *testing.T) {
	message := func(text string) ResponsesInputMessage {
		return ResponsesInputMessage{Role: "assistant", Content: []ResponsesContent{ResponsesOutputTextContent{Text: text}}}
	}
	for _, tt := range []struct{ first, second, want string }{
		{"first", "second", "first\nsecond"}, {"first", "", "first"}, {"", "second", "second"}, {"", "", ""},
	} {
		req := ResponsesRequest{Input: ResponsesInput{Items: []ResponsesInputItem{
			message(tt.first), ResponsesFunctionCall{CallID: "a", Name: "read"}, ResponsesFunctionCall{CallID: "b", Name: "edit"},
			message(tt.second), ResponsesFunctionCallOutput{CallID: "b", Output: "done"}, ResponsesFunctionCallOutput{CallID: "a", Output: "text"},
		}}}
		chat, err := FromResponsesRequest(req)
		if err != nil || len(chat.Messages) != 3 || chat.Messages[0].Content != tt.want || len(chat.Messages[0].ToolCalls) != 2 ||
			chat.Messages[1].ToolCallID != "b" || chat.Messages[2].ToolCallID != "a" {
			t.Fatalf("replay %+v: chat=%+v error=%v", tt, chat, err)
		}
	}
}

func BenchmarkResponsesHistoryConversion(b *testing.B) {
	for _, replay := range []bool{false, true} {
		name := "tools"
		if replay {
			name = "replay"
		}
		b.Run(name, func(b *testing.B) {
			var req ResponsesRequest
			assistant := ResponsesInputMessage{Role: "assistant", Content: []ResponsesContent{ResponsesOutputTextContent{Text: strings.Repeat("Checking result. ", 128)}}}
			for range 64 {
				req.Input.Items = append(req.Input.Items, assistant, ResponsesFunctionCall{CallID: "a", Name: "read"})
				if replay {
					req.Input.Items = append(req.Input.Items, assistant)
				}
				req.Input.Items = append(req.Input.Items, ResponsesFunctionCallOutput{CallID: "a", Output: "done"})
			}
			b.ReportAllocs()
			for b.Loop() {
				chat, err := FromResponsesRequest(req)
				if err != nil || len(chat.Messages) != 128 || len(chat.Messages[126].ToolCalls) != 1 {
					b.Fatal("incorrect history", err)
				}
			}
		})
	}
}

func BenchmarkResponsesFunctionReplay(b *testing.B) {
	for _, tc := range []struct{ name, args string }{
		{"shell", `{"cmd":"go test ./llm","timeout":30000}`},
		{"edits", `{"files":[{"path":"example.go","code":"` + strings.Repeat(`if a[0] < b { return \"hello\" }\n`, 100) + `"}]}`},
	} {
		b.Run(tc.name, func(b *testing.B) {
			var req ResponsesRequest
			for range 64 {
				req.Input.Items = append(req.Input.Items,
					ResponsesFunctionCall{CallID: "write", Name: tc.name, Arguments: tc.args},
					ResponsesFunctionCallOutput{CallID: "write", Output: "done"})
			}
			b.ReportAllocs()
			for b.Loop() {
				chat, err := FromResponsesRequest(req)
				if err != nil || len(chat.Messages) != 128 || len(chat.Messages[126].ToolCalls) != 1 {
					b.Fatal("incorrect history", err)
				}
			}
		})
	}
}
