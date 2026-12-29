package openai

import (
	"bytes"
	"encoding/json"
	"reflect"
	"strings"
	"testing"
)

func TestResponsesAgentImageRoundTrip(t *testing.T) {
	body := []byte(`{"model":"test","input":[{"type":"agent_message","author":"worker","recipient":"owner","content":[{"type":"input_text","text":"image"},{"type":"input_image","image_url":"` + compactionTestPNG + `"}]}]}`)
	var req ResponsesRequest
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatal(err)
	}
	chat, err := FromResponsesRequest(req)
	if err != nil {
		t.Fatal(err)
	}
	image, err := decodeImageURL(compactionTestPNG)
	if err != nil {
		t.Fatal(err)
	}
	if len(chat.Messages) != 1 || chat.Messages[0].Content != agentMessageContent("worker", "owner", "image") || len(chat.Messages[0].Images) != 1 || !bytes.Equal(chat.Messages[0].Images[0], image) {
		t.Errorf("agent payload was lost in chat: %+v", chat.Messages)
	}
	plan, err := PrepareStandaloneCompaction(body)
	if err != nil {
		t.Fatal(err)
	}
	summary, err := plan.SummaryRequest("")
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(summary, []byte(compactionTestPNG)) {
		t.Error("missing image in summary request")
	}
	result, err := plan.Complete(compactionResponseBody(t, map[string]any{"summary": "ok", "retain_item_ids": []string{"item_000001"}}))
	if err != nil {
		t.Fatal(err)
	}
	replay, err := payloadToResponsesItems(decodeResultPayload(t, result))
	if err != nil {
		t.Fatal(err)
	}
	if len(replay) < 1 || !bytes.Contains(replay[len(replay)-1], []byte(compactionTestPNG)) {
		t.Errorf("missing image in replay: %s", replay)
	}
}

func TestResponsesRejectMissingImageData(t *testing.T) {
	for _, header := range []string{`"type":"agent_message","content"`, `"type":"message","role":"user","content"`, `"type":"function_call_output","call_id":"a","output"`} {
		for _, img := range []string{`{"type":"input_image","file_id":"unsupported"}`, `{"type":"input_image"}`} {
			body := []byte(`{"model":"test","input":[{` + header + `:[` + img + `]}]}`)
			var req ResponsesRequest
			if err := json.Unmarshal(body, &req); err != nil {
				t.Fatal(err)
			}
			if _, err := FromResponsesRequest(req); err == nil || !strings.Contains(err.Error(), "image") {
				t.Errorf("chat silently discarded image in %s: %v", body, err)
			}
			if _, err := PrepareStandaloneCompaction(body); err == nil || !strings.Contains(err.Error(), "image") {
				t.Errorf("compaction silently discarded image in %s: %v", body, err)
			}
		}
	}
}

func TestResponsesContentOnlyValidatesTextFieldsOnTextBlocks(t *testing.T) {
	for _, kind := range []string{"input_text", "output_text"} {
		if _, err := unmarshalResponsesContent([]byte(`{"text":{},"type":"` + kind + `"}`)); err == nil {
			t.Errorf("accepted malformed %s", kind)
		}
	}
	content, err := unmarshalResponsesContent([]byte(`{"text":{},"type":"input_image","image_url":"` + compactionTestPNG + `"}`))
	if err != nil || content.(ResponsesImageContent).ImageURL != compactionTestPNG {
		t.Fatalf("unrelated metadata blocked image: %v", err)
	}
}

func TestResponsesContentDecodeAtomic(t *testing.T) {
	for _, target := range []any{&ResponsesAgentMessageInput{}, &ResponsesInputMessage{}, &ResponsesFunctionCallOutput{}} {
		if err := json.Unmarshal([]byte(`{"call_id":"call","id":"old","type":"old","role":"user","content":[{"type":"input_text","text":"previous"}],"output":"previous"}`), target); err != nil {
			t.Fatal(err)
		}
		original := reflect.ValueOf(target).Elem().Interface()
		if err := json.Unmarshal([]byte(`{"call_id":"call","id":"new","type":"bad","content":[{"type":"input_text","text":"partial"},{"type":"unknown"}],"output":[{"type":"unknown"}]}`), target); err == nil {
			t.Errorf("%T accepted malformed content", target)
		}
		if !reflect.DeepEqual(original, reflect.ValueOf(target).Elem().Interface()) {
			t.Errorf("%T changed on failure", target)
		}
		if err := json.Unmarshal([]byte(`{"call_id":"call","type":"new"}`), target); err != nil {
			t.Fatal(err)
		}
		raw, err := json.Marshal(target)
		if err != nil || bytes.Contains(raw, []byte("previous")) || bytes.Contains(raw, []byte("partial")) {
			t.Errorf("%T leaked previous content: %s, %v", target, raw, err)
		}
	}
}

func BenchmarkAgentMessageBlocks(b *testing.B) {
	block := `{"type":"input_text","text":"` + strings.Repeat("x", 256) + `"}`
	data := []byte(`{"type":"agent_message","author":"a","recipient":"b","content":[` + strings.Repeat(block+",", 63) + block + `]}`)
	b.ReportAllocs()
	for b.Loop() {
		var msg ResponsesAgentMessageInput
		if err := json.Unmarshal(data, &msg); err != nil || len(msg.Content) != 64 {
			b.Fatal(err)
		}
	}
}
