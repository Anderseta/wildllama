package llm

import (
	"encoding/json"
	"net/http"
	"strings"

	"github.com/ollama/ollama/api"
)

func (w *StatusWriter) memoryFailureVersion() uint64 {
	if w == nil {
		return 0
	}
	w.memoryErrorMu.Lock()
	defer w.memoryErrorMu.Unlock()
	return w.memoryErrorVersion
}

// A previous request's OOM must not turn a later unrelated error into one.
func (w *StatusWriter) memoryFailureSince(version uint64) string {
	if w == nil {
		return ""
	}
	w.memoryErrorMu.Lock()
	defer w.memoryErrorMu.Unlock()
	if w.memoryErrorVersion <= version {
		return ""
	}
	return w.memoryErrorMessage
}

func (s *llamaServerRunner) runtimeStreamError(message string, since uint64, status int) error {
	if status < 400 {
		status = http.StatusInternalServerError
	}
	detail := s.status.memoryFailureSince(since)
	lower := strings.ToLower(message)
	opaque := strings.Contains(lower, "failed to process speculative batch") || strings.Contains(lower, "compute error") || strings.Contains(lower, "without a completion marker") || strings.Contains(lower, "unexpectedly stopped")
	if IsOutOfMemoryMessage(message) || (detail != "" && opaque) {
		if detail != "" && !strings.Contains(message, detail) {
			message += "\n" + detail
		}
		return api.StatusError{StatusCode: http.StatusInsufficientStorage, ErrorMessage: "out of memory: " + message}
	}
	if strings.Contains(lower, "compute error") {
		// A deterministic native compute failure is not a broken connection.
		// Even if its stderr diagnostic is delayed, do not retry the same input.
		return api.StatusError{StatusCode: http.StatusUnprocessableEntity, ErrorMessage: "model compute failed: " + message}
	}
	return api.StatusError{StatusCode: status, ErrorMessage: message}
}

func (s *llamaServerRunner) runtimeStreamBodyError(body []byte, since uint64, status int) error {
	message := extractLlamaServerErrorMessage(body)
	if message == "" {
		message = strings.TrimSpace(string(body))
	}
	return s.runtimeStreamError(message, since, status)
}

// Once an SSE stream has started, the transport status is already 200.
// Recover the actual error code from either an error event or its envelope.
func (s *llamaServerRunner) runtimeStreamEventError(body []byte, since uint64) error {
	if len(body) == 0 {
		return s.runtimeStreamError("llama-server sent an empty error event", since, http.StatusInternalServerError)
	}
	type detail struct {
		Code    json.RawMessage `json:"code"`
		Message string          `json:"message"`
	}
	var event struct {
		detail
		Error json.RawMessage `json:"error"`
	}
	code := http.StatusInternalServerError
	if json.Unmarshal(body, &event) == nil {
		var inner detail
		// A runner can put the status on the envelope while returning
		// either a string or a partial error object. Override only fields
		// carrying usable values. Symbolic provider codes are not HTTP statuses.
		if len(event.Error) > 0 {
			if event.Error[0] == '"' {
				_ = json.Unmarshal(event.Error, &inner.Message)
			} else {
				_ = json.Unmarshal(event.Error, &inner)
			}
		}
		for _, raw := range []json.RawMessage{inner.Code, event.Code} {
			var status int
			if len(raw) > 0 && json.Unmarshal(raw, &status) == nil && status >= 400 && status <= 599 {
				code = status
				break
			}
		}
		message := strings.TrimSpace(inner.Message)
		if message == "" {
			message = strings.TrimSpace(event.Message)
		}
		if message != "" {
			return s.runtimeStreamError(message, since, code)
		}
	}
	return s.runtimeStreamBodyError(body, since, code)
}
