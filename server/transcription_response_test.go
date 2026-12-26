package server

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/middleware"
)

func transcriptionUpload(t *testing.T, format string) *http.Request {
	t.Helper()
	var body bytes.Buffer
	form := multipart.NewWriter(&body)
	for key, value := range map[string]string{"model": "fixture", "response_format": format, "language": "pt"} {
		if err := form.WriteField(key, value); err != nil {
			t.Fatal(err)
		}
	}
	part, err := form.CreateFormFile("file", "audio.wav")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := part.Write([]byte("fixture audio")); err != nil {
		t.Fatal(err)
	}
	if err := form.Close(); err != nil {
		t.Fatal(err)
	}
	r := httptest.NewRequest(http.MethodPost, "/v1/audio/transcriptions", &body)
	r.Header.Set("Content-Type", form.FormDataContentType())
	return r
}

type transcriptionFinalRead struct{ io.Reader }

func (r transcriptionFinalRead) Read(p []byte) (int, error) {
	n, err := r.Reader.Read(p)
	if n > 0 {
		return n, io.ErrUnexpectedEOF
	}
	return n, err
}

func TestTranscriptionVerifiesCompleteUpload(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
	}{
		{"interrupted", 400},
		{"oversized epilogue", 413},
		{"canceled", 499},
		{"valid epilogue", 200},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := transcriptionUpload(t, "json")
			limit := r.ContentLength + 16
			r.ContentLength = -1
			switch tc.name {
			case "interrupted":
				r.Body = io.NopCloser(transcriptionFinalRead{r.Body})
			case "oversized epilogue":
				r.Body = io.NopCloser(io.MultiReader(r.Body, strings.NewReader(strings.Repeat(" ", 128))))
			case "canceled":
				ctx, cancel := context.WithCancel(r.Context())
				cancel()
				r = r.WithContext(ctx)
			case "valid epilogue":
				r.Body = io.NopCloser(io.MultiReader(r.Body, strings.NewReader("epilogue")))
			}
			w := NewRecorder()
			r.Body = http.MaxBytesReader(w, r.Body, limit)
			called := false
			router := gin.New()
			router.POST("/v1/audio/transcriptions", middleware.TranscriptionMiddleware(), func(c *gin.Context) {
				called = true
			})
			router.ServeHTTP(w, r)
			if w.Code != tc.status || called != (tc.status == 200) || r.MultipartForm != nil {
				t.Fatalf("status %d, inference reached %v, form retained %v: %s", w.Code, called, r.MultipartForm != nil, w.Body)
			}
		})
	}
}

func TestTranscriptionFinalResponse(t *testing.T) {
	for _, tt := range []struct {
		name, format      string
		last              any
		status            int
		contentType, want string
	}{
		{"text", "text", api.ChatResponse{Done: true, Message: api.Message{Content: "mundo "}}, 200, "text/plain", "olá mundo"},
		{"json", "json", api.ChatResponse{Done: true, Message: api.Message{Content: "mundo "}}, 200, "application/json", "{\"text\":\"olá mundo\"}"},
		{"late failure", "text", gin.H{"error": "fixture failure", "status": 507, "code": "out_of_memory"}, 507, "application/json", "fixture failure"},
		{"interrupted", "json", nil, 502, "application/json", incompleteResponseMessage},
	} {
		t.Run(tt.name, func(t *testing.T) {
			router := gin.New()
			router.POST("/v1/audio/transcriptions", middleware.TranscriptionMiddleware(), func(c *gin.Context) {
				var req api.ChatRequest
				if err := json.NewDecoder(c.Request.Body).Decode(&req); err != nil {
					t.Fatal(err)
				}
				if len(req.Messages) != 2 || len(req.Messages[1].Images) != 1 || string(req.Messages[1].Images[0]) != "fixture audio" || !strings.Contains(req.Messages[0].Content, "pt") {
					t.Fatal("lost audio or language")
				}
				frames := make(chan any, 2)
				frames <- api.ChatResponse{Message: api.Message{Content: " olá "}}
				if tt.last != nil {
					frames <- tt.last
				}
				close(frames)
				writeChatResponse(c, req, frames)
			})
			w := NewRecorder()
			router.ServeHTTP(w, transcriptionUpload(t, tt.format))
			response := w.Result()
			defer response.Body.Close()
			text := strings.TrimSpace(w.Body.String())
			if response.StatusCode != tt.status || !strings.HasPrefix(response.Header.Get("Content-Type"), tt.contentType) || !strings.Contains(text, tt.want) || (tt.status == 200 && text != tt.want) || (tt.status != 200 && strings.Contains(text, "olá")) {
				t.Fatalf("wire result %d %s %q", response.StatusCode, response.Header.Get("Content-Type"), text)
			}
		})
	}
}

func TestTranscriptionReleasesUploadBeforeInference(t *testing.T) {
	for _, valid := range []bool{false, true} {
		r := transcriptionUpload(t, "json")
		if err := r.ParseMultipartForm(0); err != nil {
			t.Fatal(err)
		}
		form := r.MultipartForm
		defer form.RemoveAll()
		part := form.File["file"][0]
		if !valid {
			r.Form.Del("model")
			r.PostForm.Del("model")
			delete(form.Value, "model")
		}
		check := func() {
			if file, err := part.Open(); !errors.Is(err, os.ErrNotExist) {
				if file != nil {
					file.Close()
				}
				t.Errorf("multipart file still present: %v", err)
			}
		}
		router := gin.New()
		router.POST("/v1/audio/transcriptions", middleware.TranscriptionMiddleware(), func(c *gin.Context) {
			check()
			if c.Request.MultipartForm != nil {
				t.Error("retained audio")
			}
		})
		w := NewRecorder()
		router.ServeHTTP(w, r)
		if valid && w.Code != 200 || !valid && w.Code != 400 {
			t.Fatalf("status %d", w.Code)
		}
		check()
	}
}
