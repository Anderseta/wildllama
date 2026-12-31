package middleware

import (
	"bytes"
	"encoding/json"
	"fmt"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/streamio"
)

type inputCase struct {
	name        string
	contentType string
	body        []byte
}

func compatibilityInputs(t testing.TB) []inputCase {
	t.Helper()
	text := strings.Repeat("ação do modelo <a>\\ \n", 256)
	var audio bytes.Buffer
	w := multipart.NewWriter(&audio)
	if err := w.WriteField("model", "listen"); err != nil {
		t.Fatal(err)
	}
	file, err := w.CreateFormFile("file", "input.wav")
	if err != nil {
		t.Fatal(err)
	}
	if _, err = file.Write(bytes.Repeat([]byte{0, 128, 67, 245}, 128<<10)); err != nil {
		t.Fatal(err)
	}
	if err = w.Close(); err != nil {
		t.Fatal(err)
	}
	cases := []inputCase{{"audio", w.FormDataContentType(), audio.Bytes()}}
	for _, tc := range []struct {
		name  string
		value any
	}{
		{"completion", map[string]any{"model": "test", "prompt": strings.Repeat(text, 64), "suffix": text, "temperature": 0.85, "max_tokens": 127, "stop": []string{"q", "<end>"}}},
		{"short", map[string]any{"model": "test", "prompt": "hello"}},
		{"batch", map[string]any{"model": "test", "input": strings.Split(strings.Repeat(text+"#", 64), "#"), "dimensions": 123}},
		{"media", map[string]any{"model": "test", "input": []any{text, map[string]any{"text": text, "audio": "YWJj"}, map[string]any{"image": "ZGVm"}}}},
		{"empty", map[string]any{"model": "test", "input": ""}},
	} {
		body, err := json.Marshal(tc.value)
		if err != nil {
			t.Fatal(err)
		}
		cases = append(cases, inputCase{tc.name, "application/json", body})
	}
	return cases
}

// Exercise the whole adapter (including original wire parsing), not just
// serialization of the converted native envelope.
func (tc inputCase) route(t testing.TB, share bool, consume func(any)) http.Handler {
	router := gin.New()
	if share {
		router.Use(ShareInferencePayload)
	}
	adapter := EmbeddingsMiddleware()
	switch tc.name {
	case "audio":
		adapter = TranscriptionMiddleware()
	case "completion", "short":
		adapter = CompletionsMiddleware()
	}
	router.POST("/", adapter, func(c *gin.Context) {
		if body, ok := c.Request.Body.(*streamio.BufferedBody); !ok || share && tc.name != "short" && len(body.Bytes()) > 1500 {
			t.Fatal("unexpected converted body")
		}
		switch tc.name {
		case "audio":
			var req api.ChatRequest
			if err := BindInferenceJSON(c, &req); err != nil {
				t.Fatal(err)
			}
			if err := RestoreChatPayload(c, req.Messages); err != nil {
				t.Fatal(err)
			}
			consume(&req)
		case "completion", "short":
			var req api.GenerateRequest
			if err := BindInferenceJSON(c, &req); err != nil {
				t.Fatal(err)
			}
			if err := RestoreCompletionPayload(c, &req); err != nil {
				t.Fatal(err)
			}
			consume(&req)
		default:
			var req api.EmbedRequest
			if err := BindInferenceJSON(c, &req); err != nil {
				t.Fatal(err)
			}
			if err := RestoreEmbeddingPayload(c, &req); err != nil {
				t.Fatal(err)
			}
			consume(&req)
		}
	})
	return router
}

func (tc inputCase) send(t testing.TB, h http.Handler) {
	req := httptest.NewRequest("POST", "/", bytes.NewReader(tc.body))
	req.Header.Set("Content-Type", tc.contentType)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("%s: %d %s", tc.name, rec.Code, rec.Body.String())
	}
}

func TestInputPayloadMatchesStandalone(t *testing.T) {
	for _, tc := range compatibilityInputs(t) {
		t.Run(tc.name, func(t *testing.T) {
			var plain, shared any
			tc.send(t, tc.route(t, false, func(v any) { plain = v }))
			tc.send(t, tc.route(t, true, func(v any) { shared = v }))
			if plain == nil || !reflect.DeepEqual(plain, shared) {
				t.Fatal("conversion changed input")
			}
		})
	}
}

func TestInputPayloadOwner(t *testing.T) {
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	c.Request = httptest.NewRequest("POST", "/", nil)
	ShareInferencePayload(c)
	if err := writeEmbeddingBody(c, api.EmbedRequest{Input: "data"}); err != nil {
		t.Fatal(err)
	}
	original := c.Request.Body
	c.Request.Body = streamio.NewBufferedBody([]byte("{}"))
	var dst api.EmbedRequest
	if RestoreEmbeddingPayload(c, &dst) == nil || dst.Input != nil {
		t.Fatal("restored into another body")
	}
	c.Request.Body = original
	if RestoreCompletionPayload(c, &api.GenerateRequest{}) == nil {
		t.Fatal("wrong request type")
	}
	if RestoreEmbeddingPayload(c, &dst) != nil || dst.Input != "data" {
		t.Fatal("lost payload")
	}
	if RestoreEmbeddingPayload(c, &dst) == nil {
		t.Fatal("replayed payload")
	}
}

func BenchmarkCompatibilityInput(b *testing.B) {
	gin.SetMode(gin.TestMode)
	for _, tc := range compatibilityInputs(b)[:4] {
		for _, share := range []bool{false, true} {
			b.Run(fmt.Sprintf("%s/share=%v", tc.name, share), func(b *testing.B) {
				called := 0
				h := tc.route(b, share, func(any) { called++ })
				b.ReportAllocs()
				for b.Loop() {
					tc.send(b, h)
				}
				if called != b.N {
					b.Fatal("incomplete dispatch")
				}
			})
		}
	}
}
