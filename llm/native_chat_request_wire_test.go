package llm

import (
	"bytes"
	"encoding/json"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestNativeChatRequestWire(t *testing.T) {
	runner := &llamaServerRunner{}
	zero, disabled := 0, false
	opts := api.Options{BackendSampling: &disabled, SpeculativeAdaptive: &disabled, ReasoningBudget: &zero,
		NumKeep: 3, Seed: -1, NumPredict: 9, TopK: 8, TopP: .7, MinP: .2, TypicalP: .8, RepeatLastN: 4,
		Temperature: .5, RepeatPenalty: 1.2, PresencePenalty: -.5, FrequencyPenalty: .1, Stop: []string{}}
	// Prepared chat reuses the exact serialized body. These reference requests
	// preserve the previous encoder's field order, omissions, and escaping.
	const empty = `{
		"cache_prompt":true,"frequency_penalty":0,"messages":[],"min_p":0,"n_keep":0,"n_predict":0,
		"presence_penalty":0,"repeat_last_n":0,"repeat_penalty":0,"return_progress":false,
		"seed":0,"stop":null,"stream":false,"temperature":0,"top_k":0,"top_p":0,"typical_p":0
	}`
	const options = `{
		"backend_sampling":false,"cache_prompt":true,
		"chat_template_kwargs":{"enable_thinking":true,"reasoning_effort":"high"},
		"frequency_penalty":0.1,"logprobs":true,"messages":[{"content":[
			{"text":"<&","type":"text"},
			{"image_url":{"url":"data:image/jpeg;base64,AQID"},"type":"image_url"},
			{"input_audio":{"data":"SUQzeA==","format":"mp3"},"type":"input_audio"}
		],"role":"user"}],
		"min_p":0.2,"n_keep":3,"n_predict":9,"presence_penalty":-0.5,
		"reasoning_budget_tokens":0,"repeat_last_n":4,"repeat_penalty":1.2,
		"response_format":{"json_schema":{"name":"schema","schema":{"type":"string"}},"type":"json_schema"},
		"return_progress":true,"seed":-1,"speculative_adaptive":false,"stop":[],"stream":true,
		"temperature":0.5,"tools":[{"type":"function","function":{"name":"read","parameters":{"type":"","properties":null}}}],
		"top_k":8,"top_logprobs":1,"top_p":0.7,"typical_p":0.8
	}`
	for _, tc := range []struct {
		name   string
		req    ChatRequest
		stream bool
		want   string
	}{
		{"empty", ChatRequest{Options: &api.Options{}}, false, empty},
		{"options", ChatRequest{Options: &opts, Think: &api.ThinkValue{Value: "high"}, Logprobs: true,
			Messages: []api.Message{{Role: "user", Content: "<&", Images: []api.ImageData{{1, 2, 3}, []byte("ID3x")}}},
			Tools:    api.Tools{{Type: "function", Function: api.ToolFunction{Name: "read"}}},
			Format:   json.RawMessage(`{"type":"string"}`)}, true, options},
	} {
		t.Run(tc.name, func(t *testing.T) {
			data, err := runner.llamaServerChatRequest(tc.req, tc.stream)
			if err != nil {
				t.Fatal(err)
			}
			wire, err := encodeLlamaServerChatRequest(data)
			if err != nil {
				t.Fatal(err)
			}
			var want bytes.Buffer
			if err := json.Compact(&want, []byte(tc.want)); err != nil {
				t.Fatal(err)
			}
			want.WriteByte('\n')
			if !bytes.Equal(wire.Bytes(), want.Bytes()) {
				t.Fatalf("native request changed:\ngot  %s\nwant %s", wire, &want)
			}
		})
	}
}

func TestNativeChatTextAndMixedHistoryWire(t *testing.T) {
	args := api.NewToolCallFunctionArguments()
	args.Set("path", "<a&b>")
	history := []api.Message{
		{Role: "system", Content: "text\n<end>"},
		{Role: "user", Content: "ação"},
		{Role: "assistant", Thinking: "review\t", ToolCalls: []api.ToolCall{{
			ID: "call", Function: api.ToolCallFunction{Name: "read", Arguments: args},
		}}},
		{Role: "tool", ToolName: "read", ToolCallID: "call", Content: "done"},
	}
	for _, images := range [][]api.ImageData{nil, {{1, 2, 3}}} {
		history[1].Images = images
		body, err := (&llamaServerRunner{}).llamaServerChatRequest(ChatRequest{Messages: history}, true)
		if err != nil {
			t.Fatal(err)
		}
		wire, err := encodeLlamaServerChatRequest(body)
		if err != nil {
			t.Fatal(err)
		}
		// Existing mixed-content conversion is the reference for every turn.
		want := make([]nativeChatMessage[any], len(history))
		for i := range history {
			want[i], err = llamaServerChatMessage(&history[i])
			if err != nil {
				t.Fatal(err)
			}
		}
		body.Messages = want
		ref, err := encodeLlamaServerChatRequest(body)
		if err != nil || !bytes.Equal(wire.Bytes(), ref.Bytes()) {
			t.Fatalf("native history differs with %d images: %v", len(images), err)
		}
	}
}

func TestNativeChatLongTextWire(t *testing.T) {
	const marker = `,"messages":null,"n_predict":123,`
	history := make([]api.Message, 256)
	for i := range history {
		history[i] = api.Message{
			Role:     []string{"user", "assistant", "system", "tool"}[i%4],
			Content:  marker + "x\t\"\\\r\nação <&> 🙂" + string([]byte{byte(i)}) + "fim",
			Thinking: "reason\n\"<>&",
		}
	}
	history[1].ToolName = "name\u2028"
	history[2].ToolCallID = "call\u2029"
	history[3].Role = "role\"\\\t"
	history[4].Content = ""
	history[5].Thinking = "a\ufffdb"
	args := api.NewToolCallFunctionArguments()
	args.Set("arg", "olá")
	nested := api.NewToolCallFunctionArguments()
	nested.Set("files", []any{"text\u2028", nil, map[string]any{"code": strings.Repeat("<á> \\\n\"", 512)}})
	nested.Set("id", uint64(18446744073709551615))
	for _, mode := range []string{"text", "tools", "parallel", "document", "media"} {
		if mode == "tools" {
			history[253].ToolCalls = []api.ToolCall{{Function: api.ToolCallFunction{Name: "read", Arguments: args}}}
		}
		if mode == "parallel" {
			history[1].ToolCalls = []api.ToolCall{
				{ID: "id\"<&\xff", Function: api.ToolCallFunction{Index: 7, Name: "<file>\n\u2029", Arguments: nested}},
				{Function: api.ToolCallFunction{Index: -1}},
			}
			history[5].ToolCalls = []api.ToolCall{{ID: "id-2", Function: api.ToolCallFunction{Name: "read", Arguments: args}}}
			history[6].Content = strings.Repeat("file <&> \n", 4096)
		}
		if mode == "document" {
			history[6].Content = strings.Repeat("file <&> \n", 32768)
		}
		if mode == "media" {
			history[6].Content = ""
			history[253].ToolCalls = nil
			history[252].Images = []api.ImageData{{1, 2, 3}}
		}
		body, err := (&llamaServerRunner{}).llamaServerChatRequest(ChatRequest{
			Messages: history, Think: &api.ThinkValue{Value: marker},
			Format: json.RawMessage(`{"properties":{},"messages":null,"n_predict":123}`),
		}, true)
		if err != nil {
			t.Fatal(err)
		}
		body.CountTokens = true
		ref := *body
		want := make([]nativeChatMessage[any], len(history))
		for i := range history {
			want[i], err = llamaServerChatMessage(&history[i])
			if err != nil {
				t.Fatal(err)
			}
		}
		ref.Messages = want
		var expected bytes.Buffer
		enc := json.NewEncoder(&expected)
		enc.SetEscapeHTML(false)
		if err := enc.Encode(&ref); err != nil {
			t.Fatal(err)
		}
		wire, err := encodeLlamaServerChatRequest(body)
		if err != nil || !bytes.Equal(wire.Bytes(), expected.Bytes()) {
			t.Fatalf("%s history differs from typed wire: %v", mode, err)
		}
		direct, err := json.Marshal(body)
		if err != nil {
			t.Fatal(err)
		}
		reference, err := json.Marshal(&ref)
		if err != nil || !bytes.Equal(direct, reference) {
			t.Fatalf("%s history differs under json.Marshal: %v", mode, err)
		}
	}
}

func TestNativeChatLongToolHistoryError(t *testing.T) {
	history := make([]api.Message, 32)
	args := api.NewToolCallFunctionArguments()
	args.Set("bad", make(chan int))
	history[31].ToolCalls = []api.ToolCall{
		{Function: api.ToolCallFunction{Name: "first"}},
		{Function: api.ToolCallFunction{Name: "second", Arguments: args}},
	}
	_, err := nativeChatHistory(history, nil)
	if err == nil || !strings.Contains(err.Error(), `failed to marshal tool call arguments for "second"`) {
		t.Fatalf("wrong tool argument error: %v", err)
	}
}

func BenchmarkNativeToolResults(b *testing.B) {
	runner := &llamaServerRunner{}
	args := api.NewToolCallFunctionArguments()
	args.Set("input", "model.go")
	call := api.ToolCall{ID: "a", Function: api.ToolCallFunction{Name: "read", Arguments: args}}
	for _, tc := range []struct {
		name  string
		lines int
	}{{"snippet", 16}, {"page", 64}, {"document", 512}} {
		b.Run(tc.name, func(b *testing.B) {
			content := strings.Repeat("  if x == y { return true }\n", tc.lines)
			history := ChatRequest{}
			for range 64 {
				history.Messages = append(history.Messages,
					api.Message{Role: "assistant", ToolCalls: []api.ToolCall{call}},
					api.Message{Role: "tool", ToolCallID: "a", Content: content})
			}
			b.ReportAllocs()
			for b.Loop() {
				req, err := runner.llamaServerChatRequest(history, true)
				if err != nil {
					b.Fatal(err)
				}
				wire, err := encodeLlamaServerChatRequest(req)
				if err != nil || wire.Len() == 0 {
					b.Fatalf("missing replay: %v", err)
				}
			}
		})
	}
}

func TestNativeChatLargeImageWire(t *testing.T) {
	// Use the same marker in untrusted text, arguments and raw JSON. Include
	// both sides of the size threshold and all three base64 padding cases.
	const marker = `{"image_url":{"url":"data:image/png;base64"},"type":"image_url"}`
	args := api.NewToolCallFunctionArguments()
	args.Set("url", marker)
	image := append([]byte("\x89PNG\r\n\x1a\n"), bytes.Repeat([]byte{0xff, 0xef, 0xd0}, 2048)...)
	messages := []api.Message{
		{Role: "system", Content: marker + "<&\n"},
		{Role: "assistant", ToolCalls: []api.ToolCall{{Function: api.ToolCallFunction{Name: "inspect", Arguments: args}}}},
		{Role: "user", Content: "ação", Images: []api.ImageData{nil, image[:4095], image[:4096], []byte("ID3x")}},
		{Role: "user", Content: marker, Images: []api.ImageData{image[:4097], bytes.Repeat([]byte{1}, 4098)}},
	}
	body, err := (&llamaServerRunner{}).llamaServerChatRequest(ChatRequest{
		Messages: messages, Format: json.RawMessage(marker), Think: &api.ThinkValue{Value: marker},
	}, true)
	if err != nil {
		t.Fatal(err)
	}
	ref := *body
	eager := make([]nativeChatMessage[any], len(messages))
	for i := range messages {
		eager[i], err = llamaServerChatMessage(&messages[i])
		if err != nil {
			t.Fatal(err)
		}
	}
	ref.Messages = eager
	want, err := encodeLlamaServerChatRequest(&ref)
	if err != nil {
		t.Fatal(err)
	}
	for range 2 {
		wire, err := encodeLlamaServerChatRequest(body)
		if err != nil || !bytes.Equal(wire.Bytes(), want.Bytes()) {
			t.Fatalf("image request changed on the wire: %v", err)
		}
	}
	direct, err := json.Marshal(body)
	if err != nil {
		t.Fatal(err)
	}
	reference, err := json.Marshal(&ref)
	if err != nil || !bytes.Equal(direct, reference) {
		t.Fatalf("image request changed under json.Marshal: %v", err)
	}
}

func BenchmarkNativeChatRequestWire(b *testing.B) {
	runner := &llamaServerRunner{}
	image := append([]byte("\x89PNG\r\n\x1a\n"), bytes.Repeat([]byte{0x7f}, 256<<10)...)
	audio := make([]api.ImageData, 16)
	for i := range audio {
		audio[i] = append([]byte("ID3"), bytes.Repeat([]byte("a"), 256)...)
	}
	for _, tc := range []struct {
		name   string
		count  int
		images []api.ImageData
	}{
		{"one-message", 1, nil},
		{"1024-messages", 1024, nil},
		{"image-256KiB", 1, []api.ImageData{image}},
		{"audio-16-parts", 1, audio},
	} {
		b.Run(tc.name, func(b *testing.B) {
			req := ChatRequest{Messages: make([]api.Message, tc.count)}
			for i := range req.Messages {
				req.Messages[i] = api.Message{Role: "user", Content: strings.Repeat("a", 32), Images: tc.images}
			}
			b.ReportAllocs()
			for b.Loop() {
				data, err := runner.llamaServerChatRequest(req, true)
				if err != nil {
					b.Fatal(err)
				}
				wire, err := encodeLlamaServerChatRequest(data)
				if err != nil || wire.Len() == 0 {
					b.Fatal(err)
				}
			}
		})
	}
}
