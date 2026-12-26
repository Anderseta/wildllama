package server

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/middleware"
)

func admissionLimits() inferenceLimits {
	return inferenceLimits{InFlight: 1, Queue: 8, BodyBytes: 64, MemoryBytes: 8 << 20, EmbedItems: 2, DecodedBytes: 16, OutputBytes: 1 << 20}
}

func TestAdmissionLetsLargeWaitingRequestRun(t *testing.T) {
	limits := admissionLimits()
	limits.MemoryBytes, limits.InFlight = 100, 3
	a := &inferenceAdmission{limits: limits, active: 1, bytes: 50}
	large := &admissionWaiter{weight: 100, ready: make(chan struct{})}
	a.waiting = append(a.waiting, large)
	// A busy server keeps getting smaller chats while an embedding batch waits.
	grants := 0
	for range 24 {
		small := &admissionWaiter{weight: 20, interactive: true, ready: make(chan struct{})}
		a.waiting = append(a.waiting, small)
		a.grantLocked()
		if !small.granted {
			break
		}
		grants++
		(&inferenceReservation{admission: a, waiter: small}).release()
	}
	if grants == 0 || grants == 24 || large.granted {
		t.Fatalf("small requests granted while the larger one waited: %d", grants)
	}
	a.active--
	a.bytes -= 50
	a.grantLocked()
	if !large.granted || a.active != 1 || a.bytes != 100 {
		t.Fatalf("freed budget did not reach oldest request: %+v", a)
	}
}

func waitAdmissionQueue(t *testing.T, a *inferenceAdmission, count int) {
	t.Helper()
	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) {
		a.mu.Lock()
		size := len(a.waiting)
		a.mu.Unlock()
		if size == count {
			return
		}
		runtime.Gosched()
	}
	t.Fatalf("admission queue did not reach %d", count)
}

func TestAdmissionCancellationReleasesProtectedQueue(t *testing.T) {
	limits := admissionLimits()
	limits.MemoryBytes, limits.InFlight = 100, 3
	a := &inferenceAdmission{limits: limits}
	release, err := a.acquire(t.Context(), 50, true)
	if err != nil {
		t.Fatal(err)
	}
	defer release()

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	large := make(chan error, 1)
	go func() {
		_, err := a.acquire(ctx, 100, false)
		large <- err
	}()
	waitAdmissionQueue(t, a, 1)
	for range 4 {
		releaseSmall, err := a.acquire(t.Context(), 20, true)
		if err != nil {
			t.Fatal(err)
		}
		releaseSmall()
	}
	ready := make(chan error, 1)
	go func() {
		done, err := a.acquire(t.Context(), 20, true)
		if err == nil {
			done()
		}
		ready <- err
	}()
	waitAdmissionQueue(t, a, 2)
	cancel()
	if err := <-large; !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	select {
	case err := <-ready:
		if err != nil {
			t.Fatal(err)
		}
	case <-time.After(time.Second):
		t.Fatal("cancelling the protected request did not wake the next waiter")
	}
}

func TestInferenceAdmissionPriorityAndCancellation(t *testing.T) {
	a := &inferenceAdmission{limits: admissionLimits()}
	release, err := a.acquire(t.Context(), 10, false)
	if err != nil {
		t.Fatal(err)
	}
	type result struct {
		name    string
		release func()
	}
	granted := make(chan result, 2)
	go func() {
		done, err := a.acquire(t.Context(), 10, false)
		if err == nil {
			granted <- result{"background", done}
		}
	}()
	waitAdmissionQueue(t, a, 1)
	go func() {
		done, err := a.acquire(t.Context(), 10, true)
		if err == nil {
			granted <- result{"interactive", done}
		}
	}()
	waitAdmissionQueue(t, a, 2)
	ctx, cancel := context.WithCancel(t.Context())
	cancelled := make(chan error, 1)
	go func() { _, err := a.acquire(ctx, 10, false); cancelled <- err }()
	waitAdmissionQueue(t, a, 3)
	cancel()
	if err := <-cancelled; !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	waitAdmissionQueue(t, a, 2)
	release()
	first := <-granted
	if first.name != "interactive" {
		t.Fatalf("first = %s", first.name)
	}
	first.release()
	second := <-granted
	if second.name != "background" {
		t.Fatalf("second = %s", second.name)
	}
	second.release()
	second.release()
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.active != 0 || a.bytes != 0 || len(a.waiting) != 0 {
		t.Fatalf("leaked capacity: %+v", a)
	}
}

func TestInferenceAdmissionBoundsAndReleasesConcurrentRequests(t *testing.T) {
	l := admissionLimits()
	l.InFlight = 4
	l.Queue = 128
	a := &inferenceAdmission{limits: l}
	var active, maximum atomic.Int32
	var group sync.WaitGroup
	for range 100 {
		group.Go(func() {
			release, err := a.acquire(t.Context(), 64, false)
			if err != nil {
				t.Error(err)
				return
			}
			defer release()
			value := active.Add(1)
			for old := maximum.Load(); value > old; old = maximum.Load() {
				if maximum.CompareAndSwap(old, value) {
					break
				}
			}
			runtime.Gosched()
			active.Add(-1)
		})
	}
	group.Wait()
	if maximum.Load() > 4 || a.active != 0 || a.bytes != 0 {
		t.Fatalf("unbounded or leaked admission: max=%d active=%d bytes=%d", maximum.Load(), a.active, a.bytes)
	}
}

func TestEmbeddingReservationReleasesUnusedCapacity(t *testing.T) {
	l := admissionLimits()
	l.InFlight = 2
	l.MemoryBytes = 150
	a := &inferenceAdmission{limits: l}
	first, err := a.acquireReservation(t.Context(), 100, false)
	if err != nil {
		t.Fatal(err)
	}
	ready := make(chan *inferenceReservation, 1)
	go func() {
		next, err := a.acquireReservation(t.Context(), 100, false)
		if err == nil {
			ready <- next
		}
	}()
	waitAdmissionQueue(t, a, 1)
	first.shrink(10)
	select {
	case second := <-ready:
		second.release()
	case <-time.After(time.Second):
		t.Fatal("small batch retained maximum output reservation")
	}
	first.release()
	first.shrink(0)
	first.release()
	if a.active != 0 || a.bytes != 0 {
		t.Fatalf("reservation leak: active=%d bytes=%d", a.active, a.bytes)
	}
}

func TestInferenceAdmissionRejectsFullQueueAndOversizedReservation(t *testing.T) {
	l := admissionLimits()
	l.Queue = 1
	a := &inferenceAdmission{limits: l}
	release, _ := a.acquire(t.Context(), 10, false)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	waiting := make(chan error, 1)
	go func() { _, err := a.acquire(ctx, 10, false); waiting <- err }()
	waitAdmissionQueue(t, a, 1)
	if _, err := a.acquire(t.Context(), 10, true); !errors.Is(err, errInferenceBusy) {
		t.Fatal(err)
	}
	if _, err := a.acquire(t.Context(), l.MemoryBytes+1, true); !errors.Is(err, errInferenceSize) {
		t.Fatal(err)
	}
	cancel()
	<-waiting
	release()
}

func limitsRouter(handler gin.HandlerFunc) (*gin.Engine, *Server) {
	s := &Server{}
	s.requestAdmission().limits = admissionLimits()
	r := gin.New()
	r.Use(s.inferenceGuard())
	r.POST("/api/chat", handler)
	return r, s
}

func TestChunkedPromptReleasesUnusedAdmissionBeforeGeneration(t *testing.T) {
	const body = "{\"model\":\"fixture\"}\n\t "
	const base = 1 << 20
	for _, tc := range []struct {
		path, encoding       string
		log, replace, shrink bool
	}{
		{path: "/api/chat", shrink: true},
		{path: "/api/generate", encoding: "IDENTITY", shrink: true},
		{path: "/api/chat", log: true, shrink: true},
		{path: "/api/chat", encoding: "zstd"},
		{path: "/api/generate", replace: true},
		{path: "/v1/completions"},
	} {
		t.Run(tc.path+tc.encoding, func(t *testing.T) {
			s := &Server{}
			a := s.requestAdmission()
			a.limits = admissionLimits()
			a.limits.InFlight = 2
			a.limits.MemoryBytes = 4 * base
			a.limits.BodyBytes = base
			if tc.log {
				s.requestLogger = &inferenceRequestLogger{dir: t.TempDir()}
			}
			router := gin.New()
			router.Use(s.inferenceGuard())
			router.POST(tc.path, s.withInferenceRequestLogging(tc.path, func(c *gin.Context) {
				if a.bytes != a.limits.MemoryBytes || a.active != 1 {
					t.Fatalf("premature shrink: active=%d bytes=%d", a.active, a.bytes)
				}
				if tc.replace {
					c.Request.Body = io.NopCloser(strings.NewReader(body))
				}
				var value any
				if !bindInferenceJSON(c, &value) {
					t.Fatal("invalid test request")
				}
				want := a.limits.MemoryBytes
				if tc.shrink {
					want = base + 3*int64(len(body))
				}
				if a.bytes != want || a.active != 1 {
					t.Fatalf("during generation: active=%d bytes=%d want=%d", a.active, a.bytes, want)
				}
				if tc.shrink {
					ctx, cancel := context.WithTimeout(c.Request.Context(), time.Second)
					defer cancel()
					release, err := a.acquire(ctx, a.limits.MemoryBytes-want, true)
					if err != nil {
						t.Fatalf("next request still blocked: %v", err)
					}
					release()
				}
				c.Status(http.StatusNoContent)
			})...)
			req := httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(body))
			req.ContentLength = -1
			if tc.encoding != "" {
				req.Header.Set("Content-Encoding", tc.encoding)
			}
			response := httptest.NewRecorder()
			router.ServeHTTP(response, req)
			if response.Code != http.StatusNoContent || a.bytes != 0 || a.active != 0 {
				t.Fatalf("after response: status=%d active=%d bytes=%d", response.Code, a.active, a.bytes)
			}
		})
	}
}

func TestInferenceBodyLimitBeforeJSONAndUnknownLength(t *testing.T) {
	for _, unknown := range []bool{false, true} {
		t.Run(map[bool]string{false: "known", true: "chunked"}[unknown], func(t *testing.T) {
			called := false
			r, _ := limitsRouter(func(c *gin.Context) {
				var value any
				if bindInferenceJSON(c, &value) {
					called = true
				}
			})
			request := httptest.NewRequest(http.MethodPost, "/api/chat", strings.NewReader(`{"text":"`+strings.Repeat("x", 100)+`"}`))
			if unknown {
				request.ContentLength = -1
			}
			request.Header.Set("X-Request-ID", "stable-request-123")
			response := httptest.NewRecorder()
			r.ServeHTTP(response, request)
			if response.Code != 413 || called {
				t.Fatalf("status=%d parsed=%t", response.Code, called)
			}
			if response.Header().Get("X-Request-ID") != "stable-request-123" {
				t.Fatal("request id was not preserved")
			}
			var payload map[string]any
			_ = json.Unmarshal(response.Body.Bytes(), &payload)
			if payload["code"] != "request_too_large" || payload["request_id"] != "stable-request-123" {
				t.Fatalf("error = %v", payload)
			}
		})
	}
}

func TestInferenceChecksEntireBodyBeforeDispatch(t *testing.T) {
	for _, tc := range []struct {
		path   string
		bridge gin.HandlerFunc
	}{
		{"/api/chat", func(c *gin.Context) {
			var body any
			if bindInferenceJSON(c, &body) {
				c.Next()
			}
		}},
		{"/v1/embeddings", middleware.EmbeddingsMiddleware()},
		{"/v1/completions", middleware.CompletionsMiddleware()},
		{"/v1/chat/completions", middleware.ChatMiddleware()},
		{"/v1/messages", middleware.AnthropicMessagesMiddleware()},
		{"/v1/responses", middleware.ResponsesMiddleware()},
	} {
		for _, test := range []struct {
			name, extra string
			status      int
		}{
			{"second", "{}", 400},
			{"broken", "\n!", 400},
			{"over", strings.Repeat(" ", 800), 413},
		} {
			t.Run(tc.path+"/"+test.name, func(t *testing.T) {
				s := &Server{}
				s.requestAdmission().limits = admissionLimits()
				r := gin.New()
				r.Use(s.inferenceGuard())
				r.POST(tc.path, tc.bridge, func(c *gin.Context) { t.Fatal("unexpected inference") })
				rr := httptest.NewRecorder()
				req := httptest.NewRequest(http.MethodPost, tc.path, strings.NewReader(`{"model":"test","input":"x"}`+test.extra))
				req.ContentLength = -1
				r.ServeHTTP(rr, req)
				if rr.Code != test.status {
					t.Errorf("got %d, want %d", rr.Code, test.status)
				}
			})
		}
	}
}

func TestUnknownLengthEmbeddingFitsAggregateMemoryBudget(t *testing.T) {
	s := &Server{}
	s.requestAdmission().limits = admissionLimits()
	r := gin.New()
	r.Use(s.inferenceGuard())
	r.POST("/api/embed", func(c *gin.Context) { _, _ = io.Copy(io.Discard, c.Request.Body); c.Status(204) })
	request := httptest.NewRequest("POST", "/api/embed", strings.NewReader(`{}`))
	request.ContentLength = -1
	response := httptest.NewRecorder()
	r.ServeHTTP(response, request)
	if response.Code != 204 {
		t.Fatalf("chunked request rejected: %d %s", response.Code, response.Body.String())
	}
}

func TestEmbeddingInputLimitsRejectBeforeModelResolution(t *testing.T) {
	s := &Server{}
	s.requestAdmission().limits = admissionLimits()
	r := gin.New()
	r.Use(s.inferenceGuard())
	r.POST("/api/embed", s.EmbedHandler)
	request := httptest.NewRequest("POST", "/api/embed", strings.NewReader(`{"model":"absent","input":["a","a","a"]}`))
	response := httptest.NewRecorder()
	r.ServeHTTP(response, request)
	if response.Code != 413 || !strings.Contains(response.Body.String(), "embedding_input_limit") {
		t.Fatalf("status=%d body=%s", response.Code, response.Body.String())
	}
	if _, err := validateEmbeddingInput(map[string]any{"image": strings.Repeat("YQ==", 40)}, admissionLimits()); err == nil {
		t.Fatal("decoded media budget ignored")
	}
}

func TestEmbeddingOutputUsesFullDimensionsBeforeTruncation(t *testing.T) {
	m := &Model{}
	m.Config.EmbedLen = 65536
	if err := validateEmbeddingOutput(100, m, api.EmbedRequest{Dimensions: 16}, admissionLimits()); err == nil {
		t.Fatal("raw output clones bypassed the budget")
	}
	m.Config.EmbedLen = 768
	if err := validateEmbeddingOutput(16, m, api.EmbedRequest{}, admissionLimits()); err != nil {
		t.Fatal(err)
	}
}

func TestProtocolCapabilitiesAndInvalidRequestID(t *testing.T) {
	s := &Server{}
	capabilities := s.protocolCapabilities()
	if capabilities["protocol_version"] != 1 {
		t.Fatal(capabilities)
	}
	features := capabilities["features"].(gin.H)
	if features["tool_call_ids"] != true || features["request_admission"] != true {
		t.Fatal(features)
	}
	for _, value := range []string{"bad\r\nheader", strings.Repeat("a", 129), ""} {
		id := requestID(value)
		if len(id) == 0 || len(id) > 128 || strings.ContainsAny(id, "\r\n") {
			t.Fatalf("unsafe id %q", id)
		}
	}
}
