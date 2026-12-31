package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/middleware"
	"github.com/ollama/ollama/openai"
)

func embeddingWireFixture(n, width int) api.EmbedResponse {
	resp := api.EmbedResponse{
		Model: `test<&"embeddings":null`, ModelDigest: "abc", Embeddings: make([][]float32, n),
		TotalDuration: 100, LoadDuration: 20, PromptEvalCount: 12,
	}
	for i := range resp.Embeddings {
		row := make([]float32, width)
		for j := range row {
			row[j] = float32(math.Sin(float64(j+i))) * .01
		}
		resp.Embeddings[i] = row
	}
	return resp
}

func embeddingWireRoute(format string, resp api.EmbedResponse, done func(*gin.Context)) (*gin.Engine, string, string) {
	router := gin.New()
	path, body := "/api/embed", ""
	var handlers []gin.HandlerFunc
	if format != "native" {
		path = "/v1/embeddings"
		body = fmt.Sprintf(`{"model":"override","input":"a","encoding_format":%q}`, format)
		handlers = append(handlers, middleware.EmbeddingsMiddleware())
	}
	router.POST(path, append(handlers, func(c *gin.Context) {
		writeEmbeddingResponse(c, resp)
		if done != nil {
			done(c)
		}
	})...)
	return router, path, body
}

func TestEmbeddingWireMatchesEncoder(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 9))
	for _, shape := range [][2]int{{0, 0}, {1, 12}, {1, 4095}, {4, 1024}, {9, 1025}, {1, 40001}, {4096, 1}} {
		resp := embeddingWireFixture(shape[0], shape[1])
		for _, row := range resp.Embeddings {
			for j := range row {
				v := math.Float32frombits(rng.Uint32())
				if !math.IsNaN(float64(v)) && !math.IsInf(float64(v), 0) {
					row[j] = v
				}
			}
			copy(row, []float32{math.SmallestNonzeroFloat32, -math.MaxFloat32, 1e-6, math.Nextafter32(1e-6, 0), 1e21, math.Nextafter32(1e21, 0), math.Float32frombits(1 << 31)})
		}
		for _, format := range []string{"native", "float", "BaSe64"} {
			router, path, body := embeddingWireRoute(format, resp, nil)
			w := NewRecorder()
			router.ServeHTTP(w, httptest.NewRequest(http.MethodPost, path, strings.NewReader(body)))
			var value any = resp
			ct := "application/json; charset=utf-8"
			if format != "native" {
				value = openai.ToEmbeddingList("override", resp, format)
				ct = "application/json"
			}
			want, err := json.Marshal(value)
			if err != nil {
				t.Fatal(err)
			}
			if format != "native" {
				want = append(want, '\n')
			}
			if w.Code != 200 || !bytes.Equal(w.Body.Bytes(), want) || w.Header().Get("Content-Type") != ct {
				t.Fatalf("%v %s: status %d type %q, got %d bytes, want %d", shape, format, w.Code, w.Header().Get("Content-Type"), w.Body.Len(), len(want))
			}
		}
	}
}

type embeddingWireSink struct {
	h                 http.Header
	n, calls, largest int
	cancel            context.CancelFunc
	short             bool
}

func (w *embeddingWireSink) Header() http.Header { return w.h }
func (w *embeddingWireSink) WriteHeader(int)     {}
func (w *embeddingWireSink) Write(b []byte) (int, error) {
	w.n += len(b)
	w.calls++
	w.largest = max(w.largest, len(b))
	if w.cancel != nil {
		w.cancel()
	}
	if w.short {
		return len(b) - 1, nil
	}
	return len(b), nil
}

func TestEmbeddingWireStopsOnFailedDelivery(t *testing.T) {
	resp := embeddingWireFixture(8, 8192)
	for _, format := range []string{"native", "float", "base64"} {
		for _, short := range []bool{false, true} {
			want := error(context.Canceled)
			if short {
				want = io.ErrShortWrite
			}
			ctx, cancel := context.WithCancel(t.Context())
			done := false
			router, path, body := embeddingWireRoute(format, resp, func(c *gin.Context) {
				done = true
				if !c.IsAborted() || !errors.Is(c.Errors.Last(), want) {
					t.Fatalf("%s: expected abort %v, got %v", format, want, c.Errors)
				}
			})
			w := &embeddingWireSink{h: make(http.Header), short: short}
			if !short {
				w.cancel = cancel
			}
			router.ServeHTTP(w, httptest.NewRequestWithContext(ctx, http.MethodPost, path, strings.NewReader(body)))
			cancel()
			if !done || w.calls != 1 || w.largest > 32<<10 {
				t.Fatalf("%s: writes %d, max %d", format, w.calls, w.largest)
			}
		}
	}
}

func TestEmbeddingWireConcurrentWriters(t *testing.T) {
	for _, format := range []string{"native", "float", "base64"} {
		t.Run(format, func(t *testing.T) {
			t.Parallel()
			resp := embeddingWireFixture(16, 2048)
			router, path, body := embeddingWireRoute(format, resp, nil)
			serve := func() []byte {
				w := NewRecorder()
				router.ServeHTTP(w, httptest.NewRequest(http.MethodPost, path, strings.NewReader(body)))
				return w.Body.Bytes()
			}
			got := serve()
			again := serve()
			if len(got) < 32<<10 || !json.Valid(got) || !bytes.Equal(got, again) {
				t.Fatal("inconsistent response across concurrent encoders")
			}
		})
	}
}

func BenchmarkEmbeddingWire(b *testing.B) {
	gin.SetMode(gin.TestMode)
	resp := embeddingWireFixture(16, 2048)
	for _, format := range []string{"native", "float", "base64"} {
		b.Run(format, func(b *testing.B) {
			router, path, body := embeddingWireRoute(format, resp, nil)
			b.ReportAllocs()
			for b.Loop() {
				w := &embeddingWireSink{h: make(http.Header)}
				router.ServeHTTP(w, httptest.NewRequest(http.MethodPost, path, strings.NewReader(body)))
				if w.n == 0 {
					b.Fatal("empty response")
				}
			}
		})
	}
}
