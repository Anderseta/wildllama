package llm

import (
	"bytes"
	"encoding/json"
	"testing"
)

func TestNativeMultimodalWire(t *testing.T) {
	// Exercise both sides of the size threshold, all padding lengths, and
	// the same field name in escaped input and an unescaped JSON schema.
	const marker = `{"x":1,"multimodal_data":null}`
	data := bytes.Repeat([]byte{0xff, 0xef, 0x00}, 1366)
	flag := true
	for _, prompt := range []any{
		marker,
		llamaServerMultimodalPrompt{PromptString: marker, MultimodalData: [][]byte{data[:4095]}},
		llamaServerMultimodalPrompt{PromptString: marker, MultimodalData: [][]byte{data[:4096]}},
		llamaServerMultimodalPrompt{PromptString: marker, MultimodalData: [][]byte{data[:2048], data[:2048]}},
		llamaServerMultimodalPrompt{PromptString: marker + "<&>\n\xff", MultimodalData: [][]byte{nil, {}, data[:4097], data, {9}}},
	} {
		req := llamaServerCompletionRequest{
			Prompt: prompt, JsonSchema: json.RawMessage(marker), BackendSampling: &flag,
			Stop: []string{marker}, ResponseFields: []string{"content", "timings"},
		}
		var want bytes.Buffer
		enc := json.NewEncoder(&want)
		enc.SetEscapeHTML(false)
		if err := enc.Encode(req); err != nil {
			t.Fatal(err)
		}
		got, err := encodeNativeCompletion(req)
		if err != nil || !bytes.Equal(got.Bytes(), want.Bytes()) {
			t.Fatalf("completion body differs for %T: %v", prompt, err)
		}
		for _, raw := range []bool{false, true} {
			input := map[string]any{"input": prompt, "encoding_format": "base64"}
			if raw {
				input["embd_normalize"] = -1
			}
			want, err := json.Marshal(input)
			if err != nil {
				t.Fatal(err)
			}
			got, err := encodeNativeEmbedding(prompt, raw)
			if err != nil || !bytes.Equal(got, want) {
				t.Fatalf("embedding body differs for %T, raw=%t: %v", prompt, raw, err)
			}
		}
	}
}

func BenchmarkNativeMultimodalWire(b *testing.B) {
	image := bytes.Repeat([]byte{0x91}, 256<<10)
	for _, tc := range []struct {
		name string
		data [][]byte
	}{
		{"one", [][]byte{image}},
		{"four", [][]byte{image, image, image, image}},
	} {
		var prompt any = llamaServerMultimodalPrompt{PromptString: "describe <__media__>", MultimodalData: tc.data}
		b.Run("completion/"+tc.name, func(b *testing.B) {
			req := llamaServerCompletionRequest{Prompt: prompt, Stream: true, CachePrompt: true}
			b.ReportAllocs()
			for b.Loop() {
				if wire, err := encodeNativeCompletion(req); err != nil || wire.Len() < len(tc.data)*len(image) {
					b.Fatal("invalid completion request", err)
				}
			}
		})
		b.Run("embedding/"+tc.name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if wire, err := encodeNativeEmbedding(prompt, true); err != nil || len(wire) < len(tc.data)*len(image) {
					b.Fatal("invalid embedding request", err)
				}
			}
		})
	}
}
