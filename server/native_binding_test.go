package server

import (
	"bytes"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/iotest"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/internal/streamio"
)

func BenchmarkAdmittedNativeBinding(b *testing.B) {
	data := []byte(`{"model":"local","prompt":"` + strings.Repeat("x", 2<<20) + `"}`)
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	c.Request = httptest.NewRequest(http.MethodPost, "/api/generate", nil)
	c.Request.ContentLength = int64(len(data))
	c.Set("wildllama_reservation", &inferenceReservation{})
	b.SetBytes(int64(len(data)))
	b.ReportAllocs()
	for b.Loop() {
		c.Request.Body = io.NopCloser(bytes.NewReader(data))
		var request struct{ Model, Prompt string }
		if !bindInferenceJSON(c, &request) || len(request.Prompt) != 2<<20 {
			b.Fatal("failed to bind")
		}
	}
}

func TestAdmittedNativeBindingReleasesLargeInputs(t *testing.T) {
	prompt := strings.Repeat("á", 8192)
	data := `{"model":"local","prompt":"` + prompt + `"}`
	for _, path := range []string{"/api/chat", "/api/generate", "/api/embed", "/api/embeddings"} {
		t.Run(path, func(t *testing.T) {
			s := &Server{}
			router := gin.New()
			router.Use(s.inferenceGuard())
			router.POST(path, func(c *gin.Context) {
				var req struct{ Model, Prompt string }
				if !bindInferenceJSON(c, &req) {
					return
				}
				if buffer, ok := c.Request.Body.(*streamio.BufferedBody); !ok || len(buffer.Bytes()) != 0 {
					t.Errorf("body not consumed with a single admitted buffer: %T", c.Request.Body)
				}
				if req.Model != "local" || req.Prompt != prompt {
					t.Fatal("incorrect input")
				}
				c.Status(http.StatusNoContent)
			})
			for _, tc := range []struct {
				body   io.Reader
				length int
				status int
			}{
				{strings.NewReader(data), len(data), http.StatusNoContent},
				{strings.NewReader(data), len(data) + 1, http.StatusBadRequest},
				{strings.NewReader(data + " "), len(data), http.StatusBadRequest},
				{strings.NewReader(data + "{}"), len(data) + 2, http.StatusBadRequest},
				{io.MultiReader(strings.NewReader(data), iotest.ErrReader(io.ErrClosedPipe)), len(data), http.StatusBadRequest},
			} {
				req := httptest.NewRequest(http.MethodPost, path, tc.body)
				req.ContentLength = int64(tc.length)
				response := httptest.NewRecorder()
				router.ServeHTTP(response, req)
				if response.Code != tc.status {
					t.Fatalf("got %d %s want %d", response.Code, response.Body.String(), tc.status)
				}
			}
			if a := s.requestAdmission(); a.bytes != 0 || a.active != 0 {
				t.Fatalf("lingering reservation: active=%d bytes=%d", a.active, a.bytes)
			}
		})
	}
}

func TestDecisionBodyEnforcesDecodedLimitWithoutCopy(t *testing.T) {
	for _, buffered := range []bool{false, true} {
		for _, limit := range []int64{2, 3, 4} {
			data := []byte("123")
			c, _ := gin.CreateTestContext(httptest.NewRecorder())
			c.Request = httptest.NewRequest(http.MethodPost, "/v1/systemone", bytes.NewReader(data))
			if buffered {
				c.Request.Body = streamio.NewBufferedBody(data)
				c.Request.ContentLength = 1 // wire size cannot override the decoded limit
			}
			got, err := consumeDecisionBody(c, limit)
			if limit < int64(len(data)) {
				var tooLarge *http.MaxBytesError
				if !errors.As(err, &tooLarge) || tooLarge.Limit != limit {
					t.Fatalf("buffered=%v expected size error, got %v", buffered, err)
				}
			} else if err != nil || !bytes.Equal(got, data) || buffered && &got[0] != &data[0] {
				t.Fatalf("buffered=%v got %q %v", buffered, got, err)
			}
		}
	}
}
