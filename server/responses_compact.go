package server

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"math"
	"net/http"
	"regexp"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/middleware"
	"github.com/ollama/ollama/openai"
)

// responsesCompactionMiddleware intercepts only Codex compaction control items.
// Ordinary Responses requests continue through the existing route unchanged.
func (s *Server) responsesCompactionMiddleware() gin.HandlerFunc {
	return func(c *gin.Context) {
		body, err := readResponsesCompactionBody(c)
		if err != nil {
			writeResponsesCompactionError(c, compatibilityBodyStatus(err), "invalid_request_error", err.Error())
			return
		}

		plan, rewritten, err := openai.DispatchResponsesCompaction(body)
		if err != nil {
			writeResponsesCompactionError(c, http.StatusBadRequest, "invalid_request_error", err.Error())
			return
		}
		if plan != nil {
			c.Abort()
			s.handleResponsesCompaction(c, plan, true)
			return
		}

		if rewritten != nil {
			resetCompatibilityBody(c.Request, rewritten)
		}
		c.Next()
	}
}

// ResponsesCompactHandler implements POST /v1/responses/compact with an
// Ollama-owned ordinary inference request rather than upstream passthrough.
func (s *Server) ResponsesCompactHandler(c *gin.Context) {
	body, err := readResponsesCompactionBody(c)
	if err != nil {
		writeResponsesCompactionError(c, compatibilityBodyStatus(err), "invalid_request_error", err.Error())
		return
	}
	plan, err := openai.PrepareStandaloneCompaction(body)
	if err != nil {
		writeResponsesCompactionError(c, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	s.handleResponsesCompaction(c, plan, false)
}

func readResponsesCompactionBody(c *gin.Context) ([]byte, error) {
	body, err := readCompatibilityBody(c)
	if err != nil {
		return nil, err
	}
	if len(bytes.TrimSpace(body)) == 0 {
		return nil, fmt.Errorf("missing request body")
	}
	return body, nil
}

func (s *Server) handleResponsesCompaction(c *gin.Context, plan *openai.ResponsesCompactionPlan, stream bool) {
	var validationErr error
	overflowRetried := false
	for {
		if c.Request.Context().Err() != nil {
			return
		}
		repair := ""
		if validationErr != nil {
			repair = validationErr.Error()
		}
		request, err := plan.SummaryRequest(repair)
		if err != nil {
			writeResponsesCompactionError(c, http.StatusInternalServerError, "compaction_failed", "compaction failed; the original conversation is unchanged")
			return
		}

		if c.Request.Context().Err() != nil {
			return
		}
		response := runResponsesCompactionInference(c, request, s.ChatHandler)
		if c.Request.Context().Err() != nil {
			return
		}
		if response.status < http.StatusOK || response.status >= http.StatusMultipleChoices {
			if !overflowRetried && isCompactionContextLimit(response) {
				if removed := plan.TrimForContextLimit(); removed > 0 {
					overflowRetried = true
					slog.WarnContext(c.Request.Context(), "retrying compaction after context overflow", "model", plan.Model, "omitted_items", removed)
					continue
				}
			}
			copyResponsesCompactionResponse(c, response)
			return
		}

		result, err := plan.Complete(response.body.Bytes())
		if err != nil {
			if validationErr != nil {
				break
			}
			validationErr = err
			continue
		}

		id := fmt.Sprintf("resp_compact_%d", time.Now().UnixNano())
		if stream {
			writeResponsesCompactionStream(c, openai.NewResponsesCompactionStreamEvents(id, plan.Model, result))
			return
		}
		c.JSON(http.StatusOK, openai.NewResponsesCompactedResponse(id, result))
		return
	}

	writeResponsesCompactionError(c, http.StatusInternalServerError, "compaction_failed", "compaction failed; the selected model did not return a valid summary and the original conversation is unchanged")
}

var compactionContextLimitPattern = regexp.MustCompile(`^The prompt is too long: [0-9]+, model maximum context length: [0-9]+(?: \(ref: [^()]+\))?$`)
var compactionLocalLimitPattern = regexp.MustCompile(`^context length exceeded: rendered prompt requires [0-9]+ tokens, input budget [0-9]+$`)

func isCompactionContextLimit(response *responsesInferenceRecorder) bool {
	if response.status != http.StatusBadRequest && response.status != http.StatusRequestEntityTooLarge {
		return false
	}
	var body openai.ErrorResponse
	if json.Unmarshal(response.body.Bytes(), &body) != nil {
		return false
	}
	if body.Error.Code != nil && *body.Error.Code == "context_length_exceeded" {
		return true
	}
	return compactionContextLimitPattern.MatchString(body.Error.Message) || compactionLocalLimitPattern.MatchString(body.Error.Message)
}

// runResponsesCompactionInference uses the normal Responses stack without the
// compaction dispatcher. This keeps local and cloud model selection identical
// to an ordinary request and permits one isolated repair retry.
func runResponsesCompactionInference(c *gin.Context, body []byte, chat gin.HandlerFunc) *responsesInferenceRecorder {
	router := gin.New()
	router.POST("/v1/responses",
		cloudPassthroughMiddleware(cloudErrRemoteInferenceUnavailable),
		middleware.ResponsesMiddleware(),
		chat,
	)

	// Only the compaction plan can safely omit transcript items. Make local
	// prompt sizing reject overflow at the runner's window, without imposing
	// a smaller limit or sending an extra parameter to cloud models.
	ctx := c.Request.Context()
	if strictInputBudget(ctx) == 0 {
		ctx = context.WithValue(ctx, strictBudgetKey{}, math.MaxInt)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "/v1/responses", bytes.NewReader(body))
	if err != nil {
		return &responsesInferenceRecorder{header: make(http.Header), status: http.StatusInternalServerError, body: *bytes.NewBufferString(err.Error())}
	}
	copyProxyRequestHeaders(req.Header, c.Request.Header)
	req.Header.Del("Content-Encoding")
	req.Header.Set("Content-Type", "application/json")
	req.ContentLength = int64(len(body))

	recorder := &responsesInferenceRecorder{header: make(http.Header)}
	router.ServeHTTP(recorder, req)
	return recorder
}

type responsesInferenceRecorder struct {
	header http.Header
	body   bytes.Buffer
	status int
}

func (r *responsesInferenceRecorder) Header() http.Header {
	return r.header
}

func (r *responsesInferenceRecorder) WriteHeader(status int) {
	if r.status == 0 {
		r.status = status
	}
}

func (r *responsesInferenceRecorder) Write(data []byte) (int, error) {
	if r.status == 0 {
		r.status = http.StatusOK
	}
	return r.body.Write(data)
}

func (r *responsesInferenceRecorder) Flush() {}

func copyResponsesCompactionResponse(c *gin.Context, response *responsesInferenceRecorder) {
	copyProxyResponseHeaders(c.Writer.Header(), response.header)
	c.Data(response.status, response.header.Get("Content-Type"), response.body.Bytes())
}

func writeResponsesCompactionStream(c *gin.Context, events []openai.ResponsesStreamEvent) {
	c.Header("Content-Type", "text/event-stream")
	c.Header("Cache-Control", "no-cache")
	c.Header("Connection", "keep-alive")
	c.Status(http.StatusOK)
	for _, event := range events {
		data, err := json.Marshal(event.Data)
		if err != nil {
			return
		}
		_, _ = fmt.Fprintf(c.Writer, "event: %s\ndata: %s\n\n", event.Event, data)
	}
	if flusher, ok := c.Writer.(http.Flusher); ok {
		flusher.Flush()
	}
}

func writeResponsesCompactionError(c *gin.Context, status int, code, message string) {
	response := openai.NewError(status, message)
	response.Error.Code = &code
	c.AbortWithStatusJSON(status, response)
}
