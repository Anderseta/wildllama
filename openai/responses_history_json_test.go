package openai

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"
)

func TestResponsesHistoryItemParity(t *testing.T) {
	// Decode each item both in the validated history and through the standalone
	// decoder. A history must not retain any views into its source bytes.
	for _, raw := range []string{
		`{"role":"user","content":"hello \u2603","id":{"external":1}}`,
		`{"ROLE":"user","cont\u0065nt":"one","CONTENT":"two","type":""}`,
		`{"type":"message","role":"assistant","content":[{"type":"output_text","text":"\"}]\\\n雪"}]}`,
		`{"role":"user","content":null}`,
		`{"type":"function_call_output","name":"read","namespace":"fs","id":"item","output":"log\n\t\u003c"}`,
		`{"type":"function_call_output","name":"read","nameſpace":"fs","output":"ok","\ud800":true}`,
		`{"output":[{"type":"input_text","text":"ret"},{"type":"input_image","image_url":"data:image/png;base64,AQ=="}],"type":"custom_tool_call_output","CALL_ID":"x"}`,
		`{"type":"message","TYPE":"function_call_output","call_id":"one","call_id":"two","output":{},"output":"ok"}`,
		`{"type":"function_call_output","name":"old","name":null,"call_id":"one","call_id":null,"output":"\ud800"}`,
		`{"t\u0079pe":"function_call_output","call_id":"a\u0022","output":"escaped"}`,
		"{\"role\":\"\xff\",\"content\":\"\xfe\"}",
		`{"type":"function_call","call_id":"c","name":"test","arguments":"{}"}`,
		`{"type":"function_call","nameſpace":"repo","CALL_ID":"id","ARGUMENTS":"{\"a\": 2}","name":"run"}`,
		`{"type":"function_call","name":"tool","arguments":"first","arguments":"second"}`,
		`{"type":"function_call","name":"tool","arguments":"first","arguments":null}`,
		`{"type":"function_call","arguments":42,"arguments":"ok"}`,
		`{"type":"function_call","arguments":"\ud800\u0020\ud83d\ude03"}`,
		`{"type":"function_call","arguments":"` + strings.Repeat(`\t\\\n\u003e\"`, 512) + `"}`,
		`{"type":"function_call","arguments":"` + strings.Repeat("x", 513) + "\xff" + `"}`,
		`{"type":"function_call","id":"c"}`,
		`{"type":"reasoning","summary":[{"type":"summary_text","text":"plan"}]}`,
		`{"type":"message","role":"user","content":[{"type":"unknown"}]}`,
		`{"type":1,"type":"message","role":"user"}`,
		`{"type":"custom_tool_call_output","call_id":"c","output":null}`,
		`{"type":"function_call_output","call_id":false,"output":"x"}`,
		`{"type":"function_call_output","call_id":"","name":"read","output":"x"}`,
		`{"type":"function_call_output","name":"read","output":42}`,
		`{"type":"function_call_output","role":123,"call_id":"x"}`,
	} {
		want, wantErr := unmarshalResponsesInputItem([]byte(raw))
		wire := []byte("[" + raw + "]")
		var got ResponsesInput
		err := json.Unmarshal(wire, &got)
		clear(wire)
		if wantErr != nil {
			if err == nil || err.Error() != "input[0]: "+wantErr.Error() {
				t.Errorf("%s: error %v, want %v", raw, err, wantErr)
			}
		} else if err != nil || len(got.Items) != 1 || !reflect.DeepEqual(got.Items[0], want) {
			t.Errorf("%s: got %+v, %v, want %+v", raw, got.Items, err, want)
		}
	}
}

func BenchmarkResponsesCodingRequest(b *testing.B) {
	for _, turns := range []int{1, 32} {
		b.Run(fmt.Sprint(turns), func(b *testing.B) {
			result := strings.Repeat("if enabled && n < 10 { run(\"á\") }\n", turns*8)
			var history []any
			for i := range turns {
				id := fmt.Sprintf("call_%d", i)
				history = append(history,
					ResponsesInputMessage{Role: "user", Content: []ResponsesContent{ResponsesTextContent{Type: "input_text", Text: "Review the file."}}},
					ResponsesFunctionCall{Type: "function_call", Name: "read", CallID: id, Arguments: `{"path":"main.go"}`},
					ResponsesFunctionCallOutput{Type: "function_call_output", CallID: id, Output: result},
				)
			}
			wire, err := json.Marshal(map[string]any{"model": "test", "input": history})
			if err != nil {
				b.Fatal(err)
			}
			b.SetBytes(int64(len(wire)))
			b.ReportAllocs()
			for b.Loop() {
				var req ResponsesRequest
				if err := json.Unmarshal(wire, &req); err != nil {
					b.Fatal(err)
				}
				chat, err := FromResponsesRequest(req)
				if err != nil || len(chat.Messages) != turns*3 || chat.Messages[turns*3-1].Content != result {
					b.Fatal("invalid tool replay", err)
				}
			}
		})
	}
}
