package server

import (
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/envconfig"
)

type inferenceRequestLogger struct {
	dir     string
	counter uint64
}

func newInferenceRequestLogger() (*inferenceRequestLogger, error) {
	dir, err := os.MkdirTemp("", "ollama-request-logs-*")
	if err != nil {
		return nil, err
	}

	return &inferenceRequestLogger{dir: dir}, nil
}

func (s *Server) initRequestLogging() error {
	if !envconfig.DebugLogRequests() {
		return nil
	}

	requestLogger, err := newInferenceRequestLogger()
	if err != nil {
		slog.Warn("request debug logging unavailable", "error", err)
		return nil
	}

	s.requestLogger = requestLogger
	slog.Info(fmt.Sprintf("request debug logging enabled; inference request logs will be stored in %s and include request bodies and replay curl commands", requestLogger.dir))

	return nil
}

func (s *Server) withInferenceRequestLogging(route string, handlers ...gin.HandlerFunc) []gin.HandlerFunc {
	if s.requestLogger == nil {
		return handlers
	}

	return append([]gin.HandlerFunc{s.requestLogger.middleware(route)}, handlers...)
}

func (l *inferenceRequestLogger) middleware(route string) gin.HandlerFunc {
	return func(c *gin.Context) {
		if l == nil || l.dir == "" || c.Request == nil {
			c.Next()
			return
		}

		timestamp := fmt.Sprintf("%s-%06d", time.Now().UTC().Format("20060102T150405.000000000Z"), atomic.AddUint64(&l.counter, 1))
		stem := filepath.Join(l.dir, timestamp+"_"+sanitizeRouteForFilename(route))
		bodyPath := stem + "_body.json"
		file, err := os.OpenFile(bodyPath+".partial", os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o600)
		if err != nil {
			slog.Warn("failed to start debug request capture", "route", route, "error", err)
			c.Next()
			return
		}
		defer os.Remove(file.Name())
		defer file.Close()

		method := c.Request.Method
		host := c.Request.Host
		scheme := "http"
		if c.Request.TLS != nil {
			scheme = "https"
		}
		contentType := c.GetHeader("Content-Type")
		compressed := isZstdJSON(c.Request)
		length := c.Request.ContentLength
		uri := c.Request.URL.RequestURI()
		capture := requestBodyCapture{ReadCloser: c.Request.Body, file: file}
		if c.Request.Body == nil || c.Request.Body == http.NoBody {
			capture.eof = true
		} else {
			c.Request.Body = &capture
		}

		c.Next()
		// A handler may reject the request early or restrict the body with
		// MaxBytesReader. Never drain unread input just to produce a replay.
		complete := capture.eof
		if length > 0 {
			complete = capture.size == length
		}
		if capture.writeErr != nil {
			slog.Warn("failed to capture debug request body", "route", route, "error", capture.writeErr)
			return
		}
		if !complete || capture.readFailed {
			return
		}
		if err := file.Close(); err != nil {
			slog.Warn("failed to close debug request body", "route", route, "error", err)
			return
		}
		if err := os.Rename(file.Name(), bodyPath); err != nil {
			slog.Warn("failed to publish debug request body", "route", route, "error", err)
			return
		}
		curlPath := stem + "_request.sh"
		if err := writeRequestReplay(curlPath, method, scheme, host, uri, contentType, filepath.Base(bodyPath), compressed); err != nil {
			os.Remove(bodyPath)
			slog.Warn("failed to publish debug request replay", "route", route, "error", err)
			return
		}
		slog.Info("logged inference request", "body", bodyPath, "replay", curlPath)
	}
}

type requestBodyCapture struct {
	io.ReadCloser
	file       *os.File
	size       int64
	eof        bool
	readFailed bool
	writeErr   error
}

func (b *requestBodyCapture) Read(p []byte) (int, error) {
	n, err := b.ReadCloser.Read(p)
	if n > 0 && b.writeErr == nil {
		var written int
		written, b.writeErr = b.file.Write(p[:n])
		b.size += int64(written)
	}
	if err == io.EOF {
		b.eof = true
	} else if err != nil {
		b.readFailed = true
	}
	return n, err
}

func writeRequestReplay(curlPath, method, scheme, host, uri, contentType, bodyFilename string, compressed bool) error {
	if contentType == "" {
		contentType = "application/json"
	}
	if host == "" || scheme == "" {
		base := envconfig.Host()
		if host == "" {
			host = base.Host
		}
		if scheme == "" {
			scheme = base.Scheme
		}
	}

	quote := func(s string) string { return "'" + strings.ReplaceAll(s, "'", "'\\''") + "'" }
	url := scheme + "://" + host + uri
	headers := "--header " + quote("Content-Type: "+contentType)
	if compressed {
		headers += " --header 'Content-Encoding: zstd'"
	}
	curl := fmt.Sprintf("#!/bin/sh\nSCRIPT_DIR=\"$(CDPATH= cd -- \"$(dirname -- \"$0\")\" && pwd)\"\ncurl --request %s --url %s %s --data-binary @\"${SCRIPT_DIR}/%s\"\n", quote(method), quote(url), headers, bodyFilename)
	tmp := curlPath + ".partial"
	defer os.Remove(tmp)
	if err := os.WriteFile(tmp, []byte(curl), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, curlPath)
}

func sanitizeRouteForFilename(route string) string {
	route = strings.TrimPrefix(route, "/")
	if route == "" {
		return "root"
	}

	var b strings.Builder
	b.Grow(len(route))
	for _, r := range route {
		if ('a' <= r && r <= 'z') || ('A' <= r && r <= 'Z') || ('0' <= r && r <= '9') {
			b.WriteRune(r)
		} else {
			b.WriteByte('_')
		}
	}

	return b.String()
}
