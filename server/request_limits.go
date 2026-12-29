package server

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/streamio"
	"github.com/ollama/ollama/middleware"
)

type inferenceLimits struct {
	BodyBytes, MemoryBytes, DecodedBytes, OutputBytes int64
	InFlight, Queue, EmbedItems                       int
}

func positiveLimit(name string, fallback, maximum int64) int64 {
	value, err := strconv.ParseInt(os.Getenv(name), 10, 64)
	if err != nil || value <= 0 || value > maximum {
		return fallback
	}
	return value
}

func configuredInferenceLimits() inferenceLimits {
	return inferenceLimits{
		BodyBytes:    positiveLimit("WILDLLAMA_MAX_REQUEST_BYTES", 64<<20, 1<<30),
		MemoryBytes:  positiveLimit("WILDLLAMA_MAX_REQUEST_MEMORY_BYTES", 256<<20, 8<<30),
		InFlight:     int(positiveLimit("WILDLLAMA_MAX_IN_FLIGHT", 8, 1024)),
		Queue:        int(positiveLimit("WILDLLAMA_MAX_PENDING_REQUESTS", 128, 4096)),
		EmbedItems:   int(positiveLimit("WILDLLAMA_MAX_EMBEDDING_ITEMS", 4096, 65536)),
		DecodedBytes: positiveLimit("WILDLLAMA_MAX_EMBEDDING_MEDIA_BYTES", 48<<20, 1<<30),
		OutputBytes:  positiveLimit("WILDLLAMA_MAX_EMBEDDING_OUTPUT_BYTES", 32<<20, 1<<30),
	}
}

var errInferenceBusy = errors.New("inference queue is full; retry when capacity is available")
var errInferenceSize = errors.New("request exceeds the configured inference memory budget")

type admissionWaiter struct {
	bypassed    int
	weight      int64
	interactive bool
	ready       chan struct{}
	granted     bool
}

type inferenceAdmission struct {
	mu               sync.Mutex
	limits           inferenceLimits
	active           int
	bytes            int64
	waiting          []*admissionWaiter
	interactiveBurst int
}

type inferenceReservation struct {
	admission *inferenceAdmission
	waiter    *admissionWaiter
	released  bool
}

// Only identity-encoded, unknown-length bodies can use an exact count
// of input bytes after JSON parsing; compressed wire bytes are not that count.
// Counting the bounded reader avoids retaining a maximum-sized input reservation
// for a small chunked request; it does not buffer or copy the body.
type inferenceBodyCounter struct {
	io.ReadCloser
	read int64
	// Native prompts only. Embeddings also need to budget the output below.
	prompt *inferenceReservation
}

const inferenceInputBase int64 = 1 << 20

func inferenceInputWeight(size int64) int64 {
	return inferenceInputBase + size*3
}

func (r *inferenceBodyCounter) Read(p []byte) (int, error) {
	n, err := r.ReadCloser.Read(p)
	r.read += int64(n)
	return n, err
}

func (r *inferenceReservation) release() {
	a := r.admission
	a.mu.Lock()
	defer a.mu.Unlock()
	if r.released {
		return
	}
	r.released = true
	a.active--
	a.bytes -= r.waiter.weight
	a.grantLocked()
}

func (r *inferenceReservation) shrink(weight int64) bool {
	a := r.admission
	a.mu.Lock()
	defer a.mu.Unlock()
	if r.released || weight < 0 || weight > r.waiter.weight {
		return false
	}
	if weight == r.waiter.weight {
		return true
	}
	a.bytes -= r.waiter.weight - weight
	r.waiter.weight = weight
	a.grantLocked()
	return true
}

func (a *inferenceAdmission) snapshot() gin.H {
	if !a.mu.TryLock() {
		return gin.H{"busy": true}
	}
	defer a.mu.Unlock()
	return gin.H{"active": a.active, "queued": len(a.waiting), "reserved_bytes": a.bytes,
		"max_in_flight": a.limits.InFlight, "max_queue": a.limits.Queue, "memory_budget_bytes": a.limits.MemoryBytes}
}

func (s *Server) requestAdmission() *inferenceAdmission {
	s.admissionOnce.Do(func() { s.admission = &inferenceAdmission{limits: configuredInferenceLimits()} })
	return s.admission
}

func (a *inferenceAdmission) grantLocked() {
	const maxBypasses = 4
	for len(a.waiting) > 0 && a.active < a.limits.InFlight {
		selected := -1
		free := a.limits.MemoryBytes - a.bytes
		// Allow small requests to use spare capacity, but eventually drain
		// enough of it for the oldest waiter. Priority alone cannot do this
		// when that waiter's reservation never fits between short requests.
		if a.waiting[0].bypassed >= maxBypasses {
			if a.waiting[0].weight > free {
				return
			}
			selected = 0
		}
		preferInteractive := a.interactiveBurst < maxBypasses
		for pass := 0; pass < 2 && selected < 0; pass++ {
			for index, waiter := range a.waiting {
				if waiter.weight <= free && waiter.interactive == preferInteractive {
					selected = index
					break
				}
			}
			preferInteractive = !preferInteractive
		}
		if selected < 0 {
			return
		}
		if selected > 0 {
			a.waiting[0].bypassed++
		}
		waiter := a.waiting[selected]
		a.waiting = slices.Delete(a.waiting, selected, selected+1)
		waiter.granted = true
		a.active++
		a.bytes += waiter.weight
		if waiter.interactive {
			a.interactiveBurst = min(a.interactiveBurst+1, maxBypasses)
		} else {
			a.interactiveBurst = 0
		}
		close(waiter.ready)
	}
}

func (a *inferenceAdmission) acquire(ctx context.Context, weight int64, interactive bool) (func(), error) {
	reservation, err := a.acquireReservation(ctx, weight, interactive)
	if err != nil {
		return nil, err
	}
	return reservation.release, nil
}

func (a *inferenceAdmission) acquireReservation(ctx context.Context, weight int64, interactive bool) (*inferenceReservation, error) {
	if weight > a.limits.MemoryBytes {
		return nil, errInferenceSize
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	waiter := &admissionWaiter{weight: weight, interactive: interactive, ready: make(chan struct{})}
	a.mu.Lock()
	if len(a.waiting) >= a.limits.Queue {
		a.mu.Unlock()
		return nil, errInferenceBusy
	}
	a.waiting = append(a.waiting, waiter)
	a.grantLocked()
	a.mu.Unlock()
	reservation := &inferenceReservation{admission: a, waiter: waiter}
	select {
	case <-waiter.ready:
		if err := ctx.Err(); err != nil {
			reservation.release()
			return nil, err
		}
		return reservation, nil
	case <-ctx.Done():
		a.mu.Lock()
		granted := waiter.granted
		if !granted {
			for index, item := range a.waiting {
				if item == waiter {
					a.waiting = slices.Delete(a.waiting, index, index+1)
					break
				}
			}
			a.grantLocked()
		}
		a.mu.Unlock()
		if granted {
			reservation.release()
		}
		return nil, ctx.Err()
	}
}

func inferencePath(path string) bool {
	switch path {
	case "/api/chat", "/api/generate", "/api/embed", "/api/embeddings", "/v1/chat/completions", "/v1/completions", "/v1/embeddings", "/v1/responses", "/v1/responses/compact", "/v1/messages", "/v1/systemone", "/v1/audio/transcriptions", "/v1/audio/speech":
		return true
	}
	return false
}

func requestID(value string) string {
	valid := len(value) > 0 && len(value) <= 128
	for _, char := range value {
		if !(char >= 'a' && char <= 'z' || char >= 'A' && char <= 'Z' || char >= '0' && char <= '9' || char == '-' || char == '_') {
			valid = false
			break
		}
	}
	if valid {
		return value
	}
	var bytes [16]byte
	if _, err := rand.Read(bytes[:]); err == nil {
		return hex.EncodeToString(bytes[:])
	}
	return strconv.FormatInt(time.Now().UnixNano(), 36)
}

func inferenceError(c *gin.Context, status int, code, message string) {
	c.AbortWithStatusJSON(status, gin.H{"error": message, "code": code, "retryable": status == 429 || status == 503, "request_id": c.GetString("wildllama_request_id")})
}

func (s *Server) inferenceGuard() gin.HandlerFunc {
	admission := s.requestAdmission()
	return func(c *gin.Context) {
		id := requestID(c.GetHeader("X-Request-ID"))
		c.Set("wildllama_request_id", id)
		c.Header("X-Request-ID", id)
		c.Request = c.Request.WithContext(api.WithRequestID(c.Request.Context(), id))
		if c.Request.Method != http.MethodPost || !inferencePath(c.Request.URL.Path) {
			c.Next()
			return
		}
		limits := admission.limits
		if c.Request.ContentLength > limits.BodyBytes {
			inferenceError(c, http.StatusRequestEntityTooLarge, "request_too_large", fmt.Sprintf("request body exceeds %d bytes", limits.BodyBytes))
			return
		}
		// Reserve before decoding JSON/base64. Unknown-length bodies reserve their
		// entire allowance; waiting requests hold no parsed prompts or media.
		size := c.Request.ContentLength
		unknownLength := size < 0
		embedding := strings.HasSuffix(c.Request.URL.Path, "/embed") || strings.HasSuffix(c.Request.URL.Path, "/embeddings")
		encodings := c.Request.Header.Values("Content-Encoding")
		identityBody := len(encodings) == 0 || len(encodings) == 1 && (strings.TrimSpace(encodings[0]) == "" || strings.EqualFold(strings.TrimSpace(encodings[0]), "identity"))
		compressed := isZstdJSON(c.Request)
		adaptiveEmbedding := (c.Request.URL.Path == "/api/embed" || c.Request.URL.Path == "/v1/embeddings") && identityBody
		// Keep the conservative reservation for legacy float64 output and
		// encoded embeddings rewritten by the compatibility middleware.
		conservativeEmbedding := embedding && !adaptiveEmbedding
		bodyLimit := limits.BodyBytes
		if unknownLength || compressed {
			// Chunked clients are valid too. Reserve/enforce the largest input
			// compatible with the aggregate budget instead of rejecting them all.
			inputBudget := limits.MemoryBytes - inferenceInputBase
			if conservativeEmbedding {
				inputBudget -= 3 * limits.OutputBytes
			}
			bodyLimit = min(bodyLimit, max(0, inputBudget/3))
			size = bodyLimit
		}
		if compressed {
			// Content-Length describes the wire bytes only. Bound the
			// decoded JSON too. Chunked embedding conversions retain their
			// full input allowance through the downstream rewrite.
			decodedLimit := min(size, maxDecompressedBodySize)
			if !unknownLength || !conservativeEmbedding {
				size = decodedLimit
			}
			c.Set("wildllama_zstd_limit", decodedLimit)
		}
		inputReservation := inferenceInputWeight(size)
		weight := inputReservation
		if conservativeEmbedding {
			weight += 3 * limits.OutputBytes
		} else if adaptiveEmbedding && inputReservation <= limits.MemoryBytes {
			// Reserve as much conservative output capacity as fits. The exact
			// full-dimension output must fit this reservation before scheduling;
			// low RAM budgets need not reject every tiny embedding up front.
			weight += min(3*limits.OutputBytes, limits.MemoryBytes-inputReservation)
		}
		priority := c.GetHeader("X-Wildgoose-Priority")
		interactive := priority == "interactive" || priority != "background" && !strings.HasSuffix(c.Request.URL.Path, "/embed") && !strings.HasSuffix(c.Request.URL.Path, "/embeddings")
		c.Request = c.Request.WithContext(api.WithRequestPriority(c.Request.Context(), interactive))
		started := time.Now()
		reservation, err := admission.acquireReservation(c.Request.Context(), weight, interactive)
		if err != nil {
			if errors.Is(err, errInferenceSize) {
				inferenceError(c, 413, "request_memory_limit", err.Error())
			} else if c.Request.Context().Err() == nil {
				c.Header("Retry-After", "1")
				inferenceError(c, 503, "inference_queue_full", err.Error())
			} else {
				// Returning from a Gin middleware does not stop later handlers.
				// An abandoned admission wait must never continue into inference.
				inferenceError(c, 499, "request_cancelled", c.Request.Context().Err().Error())
			}
			return
		}
		defer reservation.release()
		c.Set("wildllama_reservation", reservation)
		c.Set("wildllama_input_reservation", inputReservation)
		// The GPU reader lease and an admission slot are already reserved.
		// Limit idle wire reads without timing out reasoning or generation.
		defer limitRequestUpload(c, bodyLimit)()
		nativePrompt := c.Request.URL.Path == "/api/chat" || c.Request.URL.Path == "/api/generate"
		if unknownLength && identityBody && (adaptiveEmbedding || nativePrompt) {
			counter := &inferenceBodyCounter{ReadCloser: c.Request.Body}
			c.Request.Body = counter
			if nativePrompt {
				counter.prompt = reservation
			} else {
				c.Set("wildllama_body_counter", counter)
			}
		}
		c.Header("X-Wildllama-Queue-Ms", strconv.FormatInt(time.Since(started).Milliseconds(), 10))
		c.Next()
		slog.Debug("inference completed", "request_id", id, "path", c.Request.URL.Path, "status", c.Writer.Status(), "elapsed", time.Since(started))
	}
}

// Only allocate a full wire buffer once the request has a memory
// reservation. Unknown lengths and very large uploads still grow on demand.
func canBufferInference(c *gin.Context) bool {
	r := c.Request
	if r.Body == nil || r.ContentLength <= 0 || r.ContentLength > 64<<20 {
		return false
	}
	if _, buffered := r.Body.(*streamio.BufferedBody); buffered {
		return false
	}
	_, reserved := c.Get("wildllama_reservation")
	return reserved
}

// consumeDecisionBody also supports direct handler calls without the
// compatibility middleware. Apply the same limit to decoded zstd requests.
func consumeDecisionBody(c *gin.Context, limit int64) ([]byte, error) {
	r := c.Request
	if err := r.Context().Err(); err != nil {
		return nil, err
	}
	if body, ok := r.Body.(*streamio.BufferedBody); ok {
		data := body.Take()
		if int64(len(data)) > limit {
			return nil, &http.MaxBytesError{Limit: limit}
		}
		return data, nil
	}
	if r.Body == nil {
		return nil, io.EOF
	}
	return io.ReadAll(streamio.ContextReader{Ctx: r.Context(), R: http.MaxBytesReader(c.Writer, r.Body, limit)})
}

func bindInferenceJSON(c *gin.Context, value any) bool {
	var err error
	// Avoid repeatedly growing the JSON decoder for native requests with
	// long histories or inline images. Rewritten compatibility requests
	// have their own buffers and may differ from the original wire size.
	if r := c.Request; r.ContentLength >= 4096 && strings.HasPrefix(r.URL.Path, "/api/") && canBufferInference(c) {
		_, err = readReservedBody(r)
	}
	if err == nil {
		err = middleware.BindInferenceJSON(c, value)
	}
	if err == nil {
		// The entire original JSON (including trailing whitespace) has now
		// been validated. Only unwrap the transparent request logger. A
		// rewritten body must not inherit a smaller wire-size reservation.
		body := c.Request.Body
		if capture, ok := body.(*requestBodyCapture); ok {
			body = capture.ReadCloser
		}
		if counter, ok := body.(*inferenceBodyCounter); ok && counter.prompt != nil {
			weight := inferenceInputWeight(counter.read)
			if counter.prompt.shrink(weight) {
				c.Set("wildllama_input_reservation", weight)
			}
		}
		return true
	}
	var size *http.MaxBytesError
	if errors.As(err, &size) {
		inferenceError(c, 413, "request_too_large", err.Error())
	} else if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		inferenceError(c, 499, "request_cancelled", err.Error())
	} else if errors.Is(err, io.EOF) {
		inferenceError(c, 400, "invalid_request", "missing request body")
	} else {
		inferenceError(c, 400, "invalid_request", err.Error())
	}
	return false
}

func validInferenceImages(c *gin.Context, images []api.ImageData) bool {
	for i, data := range images {
		if len(data) == 0 {
			inferenceError(c, http.StatusBadRequest, "invalid_request", fmt.Sprintf("image at index %d is empty", i))
			return false
		}
	}
	return true
}

func (s *Server) protocolCapabilities() gin.H {
	l := s.requestAdmission().limits
	return gin.H{"protocol_version": 1, "features": gin.H{
		"chat_model_identity": true, "generate_model_identity": true, "embedding_model_identity": true,
		"tool_call_ids": true, "request_id": true, "structured_errors": true, "prompt_progress": true,
		"request_admission": true, "embedding_input_limits": true, "multimodal_token_budget": true, "strict_input_budget": true, "chat_checkpoints": true,
		"image_jobs": true, "image_profiles": true, "image_gpu_coordination": true, "image_local_import": true, "image_loras": true, "image_upload_idempotency": true,
	}, "limits": gin.H{"request_body_bytes": l.BodyBytes, "max_in_flight": l.InFlight, "max_queue": l.Queue,
		"embedding_items": l.EmbedItems, "embedding_decoded_bytes": l.DecodedBytes, "embedding_output_bytes": l.OutputBytes}}
}
