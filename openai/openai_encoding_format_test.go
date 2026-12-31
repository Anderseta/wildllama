package openai

import (
	"encoding/base64"
	"encoding/binary"
	"math"
	"strconv"
	"testing"

	"github.com/ollama/ollama/api"
)

func BenchmarkFloatsToBase64(b *testing.B) {
	for _, width := range []int{128, 768, 4096} {
		b.Run(strconv.Itoa(width), func(b *testing.B) {
			values := make([]float32, width)
			for i := range values {
				values[i] = float32(i) / float32(width)
			}
			b.ReportAllocs()
			for b.Loop() {
				floatsToBase64(values)
			}
		})
	}
}

func TestToEmbeddingList(t *testing.T) {
	testCases := []struct {
		name         string
		embeddings   [][]float32
		format       string
		expectType   string // "float" or "base64"
		expectBase64 []string
		expectCount  int
		promptEval   int
	}{
		{"float format", [][]float32{{0.1, -0.2, 0.3}}, "float", "float", nil, 1, 10},
		{"base64 format", [][]float32{{0.1, -0.2, 0.3}}, "base64", "base64", []string{"zczMPc3MTL6amZk+"}, 1, 5},
		{"default to float", [][]float32{{0.1, -0.2, 0.3}}, "", "float", nil, 1, 0},
		{"invalid defaults to float", [][]float32{{0.1, -0.2, 0.3}}, "invalid", "float", nil, 1, 0},
		{"multiple embeddings", [][]float32{{0.1, 0.2}, {0.3, 0.4}, {0.5, 0.6}}, "base64", "base64", []string{"zczMPc3MTD4=", "mpmZPs3MzD4=", "AAAAP5qZGT8="}, 3, 0},
		{"empty embeddings", nil, "float", "", nil, 0, 0},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			resp := api.EmbedResponse{
				Embeddings:      tc.embeddings,
				PromptEvalCount: tc.promptEval,
			}

			result := ToEmbeddingList("test-model", resp, tc.format)

			if tc.expectCount == 0 {
				if len(result.Data) != 0 {
					t.Errorf("expected 0 embeddings, got %d", len(result.Data))
				}
				return
			}

			if len(result.Data) != tc.expectCount {
				t.Fatalf("expected %d embeddings, got %d", tc.expectCount, len(result.Data))
			}

			if result.Model != "test-model" {
				t.Errorf("expected model 'test-model', got %q", result.Model)
			}

			// Check type of first embedding
			switch tc.expectType {
			case "float":
				if _, ok := result.Data[0].Embedding.([]float32); !ok {
					t.Errorf("expected []float32, got %T", result.Data[0].Embedding)
				}
			case "base64":
				for i, data := range result.Data {
					embStr, ok := data.Embedding.(string)
					if !ok {
						t.Errorf("embedding %d: expected string, got %T", i, data.Embedding)
						continue
					}

					// Verify it's valid base64
					if _, err := base64.StdEncoding.DecodeString(embStr); err != nil {
						t.Errorf("embedding %d: invalid base64: %v", i, err)
					}

					// Compare against expected base64 string if provided
					if tc.expectBase64 != nil && i < len(tc.expectBase64) {
						if embStr != tc.expectBase64[i] {
							t.Errorf("embedding %d: expected base64 %q, got %q", i, tc.expectBase64[i], embStr)
						}
					}
				}
			}

			// Check indices
			for i := range result.Data {
				if result.Data[i].Index != i {
					t.Errorf("embedding %d: expected index %d, got %d", i, i, result.Data[i].Index)
				}
			}

			if tc.promptEval > 0 && result.Usage.PromptTokens != tc.promptEval {
				t.Errorf("expected %d prompt tokens, got %d", tc.promptEval, result.Usage.PromptTokens)
			}
		})
	}
}

func TestFloatsToBase64(t *testing.T) {
	floats := []float32{0.1, -0.2, 0.3, -0.4, 0.5}

	result := floatsToBase64(floats)

	// Verify it's valid base64
	decoded, err := base64.StdEncoding.DecodeString(result)
	if err != nil {
		t.Fatalf("failed to decode base64: %v", err)
	}

	// Check length
	expectedBytes := len(floats) * 4
	if len(decoded) != expectedBytes {
		t.Errorf("expected %d bytes, got %d", expectedBytes, len(decoded))
	}

	// Decode and verify values
	for i, expected := range floats {
		offset := i * 4
		bits := uint32(decoded[offset]) |
			uint32(decoded[offset+1])<<8 |
			uint32(decoded[offset+2])<<16 |
			uint32(decoded[offset+3])<<24
		decodedFloat := math.Float32frombits(bits)

		if math.Abs(float64(decodedFloat-expected)) > 1e-6 {
			t.Errorf("float[%d]: expected %f, got %f", i, expected, decodedFloat)
		}
	}
}

func TestFloatsToBase64BlockBoundaries(t *testing.T) {
	for _, n := range []int{1, 2, 3, 191, 192, 193, 383, 384, 385, 4096} {
		values := make([]float32, n)
		raw := make([]byte, n*4)
		for i := range values {
			bits := uint32(i+1) * 0x9e3779b9
			values[i] = math.Float32frombits(bits)
			binary.LittleEndian.PutUint32(raw[i*4:], bits)
		}
		if floatsToBase64(values) != base64.StdEncoding.EncodeToString(raw) {
			t.Fatalf("wire representation changed for %d values", n)
		}
	}
}

func TestAppendEmbeddingBase64ExactBits(t *testing.T) {
	if len(AppendEmbeddingBase64(nil, nil)) != 0 {
		t.Fatal("nonempty encoding for nil input")
	}
	for _, n := range []int{0, 1, 2, 3, 192, 193, 2048, 8193} {
		values := make([]float32, n+1)
		raw := make([]byte, n*4)
		for i := range n {
			bits := [...]uint32{0, 0x80000000, 1, 0x7f800000, 0xff800000, 0x7fc00003, 0x7f812345}[i%7]
			values[i+1] = math.Float32frombits(bits)
			binary.LittleEndian.PutUint32(raw[4*i:], bits)
		}
		want := "vector:" + base64.StdEncoding.EncodeToString(raw)
		out := make([]byte, 0, len(want))
		out = AppendEmbeddingBase64(append(out, "vector:"...), values[1:])
		if string(out) != want {
			t.Fatalf("incorrect encoding at width %d", n)
		}
		for i, v := range values[1:] {
			if math.Float32bits(v) != binary.LittleEndian.Uint32(raw[4*i:]) {
				t.Fatalf("input changed at offset %d of %d", i, n)
			}
		}
	}
}

func TestFloatsToBase64_EmptySlice(t *testing.T) {
	result := floatsToBase64([]float32{})

	// Should return valid base64 for empty slice
	decoded, err := base64.StdEncoding.DecodeString(result)
	if err != nil {
		t.Fatalf("failed to decode base64: %v", err)
	}

	if len(decoded) != 0 {
		t.Errorf("expected 0 bytes, got %d", len(decoded))
	}
}
