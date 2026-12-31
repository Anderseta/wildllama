package llm

import (
	"bytes"
	"encoding/json"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestNativeMediaWireIdentity(t *testing.T) {
	const marker = `{"input_audio":{"data":null,"format":"wav"},"type":"input_audio"}`
	image := append([]byte("\x89PNG\r\n\x1a\n"), bytes.Repeat([]byte("X"), 8192)...)
	wav := append([]byte("RIFF....WAVE"), bytes.Repeat([]byte("a"), 8192)...)
	mp3 := append([]byte("ID3"), bytes.Repeat([]byte("b"), 8192)...)
	alt := bytes.Clone(image)
	alt[len(alt)/2] ^= 1
	args := api.NewToolCallFunctionArguments()
	args.Set("text", marker)
	messages := []api.Message{
		{Role: "system", Content: marker},
		{Role: "user", Content: "olá", Images: []api.ImageData{wav[:4095], image, wav[:4096], mp3[:4097], wav[:4098]}},
		{Role: "assistant", ToolCalls: []api.ToolCall{{Function: api.ToolCallFunction{Name: "inspect", Arguments: args}}}},
		{Role: "user", Content: marker, Images: []api.ImageData{alt, bytes.Clone(image), mp3[:4097], mp3, wav, wav[:4096]}},
	}
	r := &llamaServerRunner{}
	body, err := r.llamaServerChatRequest(ChatRequest{Messages: messages, Format: json.RawMessage(marker)}, true)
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
	direct, err := json.Marshal(&ref)
	if err != nil {
		t.Fatal(err)
	}
	for range 2 {
		got, err := encodeLlamaServerChatRequest(body)
		if err != nil || !bytes.Equal(got.Bytes(), want.Bytes()) {
			t.Fatalf("mixed media changed: %v", err)
		}
		raw, err := json.Marshal(body)
		if err != nil || !bytes.Equal(raw, direct) {
			t.Fatalf("chat JSON changed: %v", err)
		}
		clear(got.Bytes())
	}
}

func TestNativeMediaWireDistinctPayloads(t *testing.T) {
	source := bytes.Repeat([]byte{0x42}, 8192)
	media := [][]byte{nil, {}, source, bytes.Clone(source), source[:5]}
	for i := 0; i < 17; i++ {
		delta := bytes.Clone(source)
		delta[(i*1021)%len(delta)]++
		media = append(media, delta, bytes.Clone(delta))
	}
	media = append(media, source)
	prompt := llamaServerMultimodalPrompt{PromptString: "look", MultimodalData: media}
	for range 2 {
		req := llamaServerCompletionRequest{Prompt: prompt}
		wire, err := encodeNativeCompletion(req)
		if err != nil {
			t.Fatal(err)
		}
		var want bytes.Buffer
		if err := json.NewEncoder(&want).Encode(req); err != nil || !bytes.Equal(wire.Bytes(), want.Bytes()) {
			t.Fatalf("completion media changed: %v", err)
		}
		reference, err := json.Marshal(newNativeEmbeddingRequest(prompt, true))
		if err != nil {
			t.Fatal(err)
		}
		got, err := encodeNativeEmbedding(prompt, true)
		if err != nil || !bytes.Equal(got, reference) {
			t.Fatalf("embedding media changed: %v", err)
		}
		// Bytes are owned only for the duration of this encoding.
		source[len(source)-1] ^= 1
	}
}

func BenchmarkNativeMediaWire(b *testing.B) {
	image := append([]byte("\x89PNG\r\n\x1a\n"), bytes.Repeat([]byte("A"), 256<<10)...)
	audio := append([]byte("RIFF....WAVE"), bytes.Repeat([]byte("a"), 256<<10)...)
	different := [][]byte{image}
	for i := 1; i < 4; i++ {
		item := bytes.Clone(image)
		item[1000] = byte(i)
		different = append(different, item)
	}
	repeated := [][]byte{image, bytes.Clone(image), bytes.Clone(image), bytes.Clone(image)}
	mixed := [][]byte{image, audio, bytes.Clone(image), bytes.Clone(audio)}
	distinctAudio := bytes.Clone(audio)
	distinctAudio[len(audio)-1]++
	mixedDistinct := [][]byte{audio, image, distinctAudio, different[1]}
	for _, tc := range []struct {
		name  string
		media [][]byte
	}{
		{"one", [][]byte{image}}, {"audio", [][]byte{audio}}, {"distinct", different}, {"repeated", repeated},
		{"mixed", mixed}, {"mixedDistinct", mixedDistinct},
	} {
		parts := make([]api.ImageData, len(tc.media))
		for i, src := range tc.media {
			parts[i] = src
		}
		chat := ChatRequest{Messages: []api.Message{{Role: "user", Content: "describe", Images: parts}}}
		r := &llamaServerRunner{}
		b.Run("chat/"+tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				body, err := r.llamaServerChatRequest(chat, true)
				if err != nil {
					b.Fatal(err)
				}
				wire, err := encodeLlamaServerChatRequest(body)
				if err != nil || wire.Len() < len(tc.media)*len(audio) {
					b.Fatal("invalid media", err)
				}
			}
		})
		if tc.name != "distinct" && tc.name != "repeated" {
			continue
		}
		prompt := llamaServerMultimodalPrompt{PromptString: "describe", MultimodalData: tc.media}
		b.Run("completion/"+tc.name, func(b *testing.B) {
			req := llamaServerCompletionRequest{Prompt: prompt, Stream: true}
			b.ReportAllocs()
			for b.Loop() {
				wire, err := encodeNativeCompletion(req)
				if err != nil || wire.Len() < len(tc.media)*len(image) {
					b.Fatal("invalid media", err)
				}
			}
		})
		b.Run("embedding/"+tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				wire, err := encodeNativeEmbedding(prompt, true)
				if err != nil || len(wire) < len(tc.media)*len(image) {
					b.Fatal("invalid media", err)
				}
			}
		})
	}
}
