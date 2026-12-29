package server

import (
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
)

func TestInferenceRequestLoggerMiddlewareWritesReplayArtifacts(t *testing.T) {
	gin.SetMode(gin.TestMode)

	logDir := t.TempDir()
	requestLogger := &inferenceRequestLogger{dir: logDir}

	const route = "/v1/chat/completions"
	const requestBody = `{"model":"test-model","messages":[{"role":"user","content":"hello"}]}`

	var bodySeenByHandler string

	r := gin.New()
	r.POST(route, requestLogger.middleware(route), func(c *gin.Context) {
		body, err := io.ReadAll(c.Request.Body)
		if err != nil {
			t.Fatalf("failed to read body in handler: %v", err)
		}

		bodySeenByHandler = string(body)
		c.Status(http.StatusOK)
	})

	req := httptest.NewRequest(http.MethodPost, route, strings.NewReader(requestBody))
	req.Host = "127.0.0.1:11434"
	req.Header.Set("Content-Type", "application/json")
	w := httptest.NewRecorder()
	r.ServeHTTP(w, req)

	if w.Code != http.StatusOK {
		t.Fatalf("expected status 200, got %d", w.Code)
	}

	if bodySeenByHandler != requestBody {
		t.Fatalf("handler body mismatch:\nexpected: %s\ngot: %s", requestBody, bodySeenByHandler)
	}

	bodyFiles, err := filepath.Glob(filepath.Join(logDir, "*_v1_chat_completions_body.json"))
	if err != nil {
		t.Fatalf("failed to glob body logs: %v", err)
	}
	if len(bodyFiles) != 1 {
		t.Fatalf("expected 1 body log, got %d (%v)", len(bodyFiles), bodyFiles)
	}

	curlFiles, err := filepath.Glob(filepath.Join(logDir, "*_v1_chat_completions_request.sh"))
	if err != nil {
		t.Fatalf("failed to glob curl logs: %v", err)
	}
	if len(curlFiles) != 1 {
		t.Fatalf("expected 1 curl log, got %d (%v)", len(curlFiles), curlFiles)
	}

	bodyData, err := os.ReadFile(bodyFiles[0])
	if err != nil {
		t.Fatalf("failed to read body log: %v", err)
	}
	if string(bodyData) != requestBody {
		t.Fatalf("body log mismatch:\nexpected: %s\ngot: %s", requestBody, string(bodyData))
	}

	curlData, err := os.ReadFile(curlFiles[0])
	if err != nil {
		t.Fatalf("failed to read curl log: %v", err)
	}

	curlString := string(curlData)
	if !strings.Contains(curlString, "http://127.0.0.1:11434"+route) {
		t.Fatalf("curl log does not contain expected route URL: %s", curlString)
	}

	bodyFileName := filepath.Base(bodyFiles[0])
	if !strings.Contains(curlString, "@\"${SCRIPT_DIR}/"+bodyFileName+"\"") {
		t.Fatalf("curl log does not reference sibling body file: %s", curlString)
	}
}

func TestNewInferenceRequestLoggerCreatesDirectory(t *testing.T) {
	requestLogger, err := newInferenceRequestLogger()
	if err != nil {
		t.Fatalf("expected no error creating request logger: %v", err)
	}
	t.Cleanup(func() {
		_ = os.RemoveAll(requestLogger.dir)
	})

	if requestLogger == nil || requestLogger.dir == "" {
		t.Fatalf("expected request logger directory to be set")
	}

	info, err := os.Stat(requestLogger.dir)
	if err != nil {
		t.Fatalf("expected directory to exist: %v", err)
	}
	if !info.IsDir() {
		t.Fatalf("expected %q to be a directory", requestLogger.dir)
	}
}

type failingLogTestBody struct {
	readErr, closeErr error
	reads, closes     int
}

func (r *failingLogTestBody) Read(p []byte) (int, error) {
	r.reads++
	return copy(p, "abc"), r.readErr
}

func (r *failingLogTestBody) Close() error {
	r.closes++
	return r.closeErr
}

func TestInferenceRequestLogPreservesSourceErrors(t *testing.T) {
	logDir := t.TempDir()
	logger := &inferenceRequestLogger{dir: logDir}
	source := &failingLogTestBody{readErr: io.ErrUnexpectedEOF, closeErr: errors.New("close failed")}
	r := gin.New()
	r.POST("/", logger.middleware("/"), func(c *gin.Context) {
		if source.reads != 0 {
			t.Fatalf("logger read ahead %d times", source.reads)
		}
		var p [3]byte
		if n, err := c.Request.Body.Read(p[:]); n != 3 || err != source.readErr || string(p[:]) != "abc" {
			t.Fatalf("read = %q, %d, %v", p, n, err)
		}
		if err := c.Request.Body.Close(); err != source.closeErr {
			t.Fatalf("close = %v", err)
		}
	})
	req := httptest.NewRequest(http.MethodPost, "/", nil)
	req.Body, req.ContentLength = source, 3
	r.ServeHTTP(httptest.NewRecorder(), req)
	if source.reads != 1 || source.closes != 1 {
		t.Fatalf("source reads/closes = %d/%d", source.reads, source.closes)
	}
	if files, err := os.ReadDir(logDir); err != nil || len(files) != 0 {
		t.Fatalf("incomplete capture left %v, err %v", files, err)
	}
}

func TestInferenceRequestLogRespectsHandlerLimit(t *testing.T) {
	logDir := t.TempDir()
	logger := &inferenceRequestLogger{dir: logDir}
	r := gin.New()
	r.POST("/", logger.middleware("/"), func(c *gin.Context) {
		const limit = 8
		reader := http.MaxBytesReader(c.Writer, c.Request.Body, limit)
		data, err := io.ReadAll(reader)
		var tooLarge *http.MaxBytesError
		if !errors.As(err, &tooLarge) || len(data) != limit {
			t.Fatalf("limited read = %d bytes, %v", len(data), err)
		}
		c.Status(http.StatusRequestEntityTooLarge)
	})
	body := strings.NewReader(strings.Repeat("a", 1024))
	req := httptest.NewRequest(http.MethodPost, "/", body)
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, req)
	if rec.Code != http.StatusRequestEntityTooLarge || body.Len() != 1024-9 {
		t.Fatalf("status = %d, unread bytes = %d", rec.Code, body.Len())
	}
	if files, err := os.ReadDir(logDir); err != nil || len(files) != 0 {
		t.Fatalf("incomplete capture left %v, err %v", files, err)
	}
}

func TestInferenceRequestLogWriteFailure(t *testing.T) {
	dir := t.TempDir()
	logger := &inferenceRequestLogger{dir: dir}
	r := gin.New()
	r.POST("/", logger.middleware("/"), func(c *gin.Context) {
		// Force a real failure on the next write to the diagnostic destination.
		if err := c.Request.Body.(*requestBodyCapture).file.Close(); err != nil {
			t.Fatal(err)
		}
		data, err := io.ReadAll(c.Request.Body)
		if err != nil || string(data) != "whole request" {
			t.Fatalf("handler read %q, %v", data, err)
		}
		c.Status(http.StatusAccepted)
	})
	rec := httptest.NewRecorder()
	r.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/", strings.NewReader("whole request")))
	if rec.Code != http.StatusAccepted {
		t.Fatalf("status = %d", rec.Code)
	}
	if files, err := os.ReadDir(dir); err != nil || len(files) != 0 {
		t.Fatalf("capture left %v, err %v", files, err)
	}
}

func TestInferenceRequestLogLiteralReplayArguments(t *testing.T) {
	path := filepath.Join(t.TempDir(), "replay.sh")
	if err := writeRequestReplay(path, "P'OST", "http", "localhost", "/chat?name=O'Neil&v=$rev", "type/format; name=\"a'b $c\"", "body.json", false); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	want := `--request 'P'\''OST' --url 'http://localhost/chat?name=O'\''Neil&v=$rev' --header 'Content-Type: type/format; name="a'\''b $c"'`
	if !strings.Contains(string(data), want) {
		t.Fatalf("replay = %s, want %s", data, want)
	}
}

func TestSanitizeRouteForFilename(t *testing.T) {
	tests := []struct {
		route string
		want  string
	}{
		{route: "/api/generate", want: "api_generate"},
		{route: "/v1/chat/completions", want: "v1_chat_completions"},
		{route: "/v1/messages", want: "v1_messages"},
	}

	for _, tt := range tests {
		if got := sanitizeRouteForFilename(tt.route); got != tt.want {
			t.Fatalf("sanitizeRouteForFilename(%q) = %q, want %q", tt.route, got, tt.want)
		}
	}
}
