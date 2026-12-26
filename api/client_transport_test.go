package api

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"
)

type transportTestBody struct {
	reader io.Reader
	read   int
	closed bool
}

func TestResultEndpointsRequireAResponse(t *testing.T) {
	for _, data := range []string{"", " \r\n", "null"} {
		body := &transportTestBody{reader: strings.NewReader(data)}
		result, err := transportTestClient(200, body).Embed(t.Context(), &EmbedRequest{})
		if err == nil || result != nil || !body.closed {
			t.Fatalf("body %q produced %v, err %v, closed %v", data, result, err, body.closed)
		}
	}
	// Older servers acknowledge a successful model copy with an empty body.
	body := &transportTestBody{reader: strings.NewReader("")}
	if _, err := transportTestClient(200, body).Copy(t.Context(), &CopyRequest{}); err != nil {
		t.Fatalf("legacy copy acknowledgement: %v", err)
	}
}

func TestHTTPErrorBodyAcrossLinesAndStatus(t *testing.T) {
	for _, streamed := range []bool{false, true} {
		body := &transportTestBody{reader: strings.NewReader("{\n  \"error\":\"temporarily busy\",\n  \"StatusCode\":404\n}")}
		client := transportTestClient(503, body)
		var err error
		if streamed {
			err = client.Chat(t.Context(), &ChatRequest{}, func(ChatResponse) error { t.Fatal("unexpected result"); return nil })
		} else {
			_, err = client.List(t.Context())
		}
		var status StatusError
		if !errors.As(err, &status) || status.StatusCode != 503 || status.ErrorMessage != "temporarily busy" || !body.closed {
			t.Fatalf("streamed %v returned %v", streamed, err)
		}
	}
}

func TestHTTPErrorDiagnosticBoundAndSignIn(t *testing.T) {
	body := &transportTestBody{reader: strings.NewReader(strings.Repeat("x", 128<<10))}
	_, err := transportTestClient(http.StatusBadGateway, body).List(t.Context())
	var status StatusError
	if !errors.As(err, &status) || status.StatusCode != http.StatusBadGateway || !strings.HasSuffix(status.ErrorMessage, "…") || body.read != (64<<10)+1 || !body.closed {
		t.Fatalf("oversized response: code=%d read=%d closed=%t", status.StatusCode, body.read, body.closed)
	}

	const signin = "https://example.org/signin"
	body = &transportTestBody{reader: strings.NewReader("{\n  \"signin_url\": \"" + signin + "\"\n}")}
	err = transportTestClient(http.StatusUnauthorized, body).Chat(t.Context(), &ChatRequest{}, func(ChatResponse) error {
		t.Fatal("authorization failure reached response callback")
		return nil
	})
	var auth AuthorizationError
	if !errors.As(err, &auth) || auth.SigninURL != signin || !body.closed {
		t.Fatalf("authorization response: %+v closed=%t", auth, body.closed)
	}
}

func TestSingleJSONAndStreamFraming(t *testing.T) {
	disabled := false
	text := strings.Repeat("x", maxBufferSize+1)
	body := &transportTestBody{reader: strings.NewReader("{\n\"response\":\"" + text + "\",\n\"done\":true\n}")}
	calls := 0
	err := transportTestClient(200, body).Generate(t.Context(), &GenerateRequest{Stream: &disabled}, func(r GenerateResponse) error {
		calls++
		if !r.Done || r.Response != text {
			t.Error("single result changed")
		}
		return nil
	})
	if err != nil || calls != 1 || !body.closed {
		t.Fatalf("single JSON: calls=%d err=%v", calls, err)
	}
	for _, tc := range []struct {
		wire      string
		wantError bool
	}{
		{"\r\n \t\n{\"done\":true}\n", false},
		{"null\n{\"done\":true}\n", true},
	} {
		n := 0
		body := &transportTestBody{reader: strings.NewReader(tc.wire)}
		err := transportTestClient(200, body).Chat(t.Context(), &ChatRequest{}, func(ChatResponse) error { n++; return nil })
		if (err != nil) != tc.wantError || (tc.wantError && n != 0) || (!tc.wantError && n != 1) {
			t.Fatalf("wire %q: calls=%d err=%v", tc.wire, n, err)
		}
	}
}

func (b *transportTestBody) Read(p []byte) (int, error) {
	n, err := b.reader.Read(p)
	b.read += n
	return n, err
}

func (b *transportTestBody) Close() error {
	b.closed = true
	return nil
}

func transportTestClient(status int, body io.ReadCloser) *Client {
	return NewClient(&url.URL{Scheme: "http", Host: "localhost"}, &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: status, Status: fmt.Sprintf("%d %s", status, http.StatusText(status)), Body: body, Header: make(http.Header), Request: r}, nil
	})})
}

func TestClientStreamEmptyHTTPStatus(t *testing.T) {
	for _, status := range []int{http.StatusOK, http.StatusNoContent, http.StatusBadRequest, http.StatusUnauthorized, http.StatusNotFound, http.StatusTooManyRequests, http.StatusInternalServerError} {
		t.Run(http.StatusText(status), func(t *testing.T) {
			body := &transportTestBody{reader: strings.NewReader("")}
			called := false
			err := transportTestClient(status, body).stream(t.Context(), http.MethodPost, "/api/chat", nil, func([]byte) error { called = true; return nil })
			if status < http.StatusBadRequest {
				if called || !body.closed || err != nil {
					t.Fatalf("empty success changed: callback=%v closed=%v error=%v", called, body.closed, err)
				}
				return
			}
			if called || !body.closed || err == nil {
				t.Fatalf("empty failure disappeared: callback=%v closed=%v error=%v", called, body.closed, err)
			}
			if status == http.StatusUnauthorized {
				var auth AuthorizationError
				if !errors.As(err, &auth) || auth.StatusCode != status || auth.Status != "401 Unauthorized" {
					t.Fatalf("authorization metadata lost: %T %v", err, err)
				}
			} else {
				var failure StatusError
				if !errors.As(err, &failure) || failure.StatusCode != status || failure.Status == "" {
					t.Fatalf("HTTP metadata lost: %T %v", err, err)
				}
			}
		})
	}
}

func TestClientUnfollowedRedirectCannotAcknowledgeWork(t *testing.T) {
	for _, op := range []string{"delete", "copy", "chat", "head"} {
		t.Run(op, func(t *testing.T) {
			body := &transportTestBody{reader: strings.NewReader(`{"done":true}`)}
			client := transportTestClient(http.StatusTemporaryRedirect, body)
			var err error
			switch op {
			case "delete":
				err = client.Delete(t.Context(), &DeleteRequest{})
			case "copy":
				_, err = client.Copy(t.Context(), &CopyRequest{})
			case "chat":
				err = client.Chat(t.Context(), &ChatRequest{}, func(ChatResponse) error { t.Fatal("false completion"); return nil })
			case "head":
				_, err = client.HeadBlob(t.Context(), "test")
			}
			var status StatusError
			if !errors.As(err, &status) || status.StatusCode != 307 || !body.closed {
				t.Fatalf("got %v, closed=%t", err, body.closed)
			}
		})
	}
}

func TestClientErrorResponsePreservesStatusAndReadFailure(t *testing.T) {
	body := &transportTestBody{reader: io.MultiReader(strings.NewReader("part"), testBrokenBody{})}
	err := transportTestClient(http.StatusServiceUnavailable, body).Delete(t.Context(), &DeleteRequest{})
	var status StatusError
	if !errors.As(err, &status) || status.StatusCode != 503 || !errors.Is(err, io.ErrUnexpectedEOF) || !body.closed {
		t.Fatalf("got %v, closed=%t", err, body.closed)
	}
}

type testBrokenBody struct{}

func (testBrokenBody) Read([]byte) (int, error) { return 0, io.ErrUnexpectedEOF }

func TestClientFrameBoundaries(t *testing.T) {
	for _, n := range []int{4095, 4096, 65535, 65536, 65537, 270000, 1200000} {
		input := strings.Repeat("a", n)
		text := input + "\r\nshort\n" + input
		for _, size := range []int64{-1, int64(len(text))} {
			var got []string
			err := readStreamFrames(strings.NewReader(text), size, func(frame []byte) error { got = append(got, string(frame)); return nil })
			if err != nil || len(got) != 3 || got[0] != input || got[1] != "short" || got[2] != input {
				t.Fatalf("length %d, body %d: %v (%d frames)", n, size, err, len(got))
			}
		}
	}
}

func TestClientStreamPreservesLargeFramesAndLimit(t *testing.T) {
	content := strings.Repeat("ação", 128*1024)
	payload := `{"done":true,"response":"` + content + `"}` + "\n"
	body := &transportTestBody{reader: strings.NewReader(payload)}
	var got GenerateResponse
	err := transportTestClient(http.StatusOK, body).Generate(t.Context(), &GenerateRequest{}, func(r GenerateResponse) error { got = r; return nil })
	if err != nil || got.Response != content || !body.closed {
		t.Fatalf("large frame was changed: length=%d closed=%v error=%v", len(got.Response), body.closed, err)
	}
	tooLarge := &transportTestBody{reader: strings.NewReader(`{"response":"` + strings.Repeat("x", maxBufferSize) + `"}` + "\n")}
	err = transportTestClient(http.StatusOK, tooLarge).stream(t.Context(), http.MethodPost, "/api/chat", nil, func([]byte) error { t.Error("oversized frame reached callback"); return nil })
	if err == nil || !strings.Contains(err.Error(), "token too long") || !tooLarge.closed {
		t.Fatalf("existing frame bound changed: closed=%v error=%v", tooLarge.closed, err)
	}
}

func TestClientSuccessfulNoResultDrainsBody(t *testing.T) {
	for _, tc := range []struct {
		name string
		body io.Reader
		want int
		err  error
	}{
		{"large success", strings.NewReader(strings.Repeat("discard", 1<<17)), 7 << 17, nil},
		{"read failure", &failingReader{data: []byte("partial"), err: io.ErrUnexpectedEOF}, len("partial"), io.ErrUnexpectedEOF},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := &transportTestBody{reader: tc.body}
			err := transportTestClient(http.StatusOK, body).do(t.Context(), http.MethodDelete, "/api/delete", nil, nil)
			if !errors.Is(err, tc.err) || body.read != tc.want || !body.closed {
				t.Fatalf("drain=%d closed=%v error=%v", body.read, body.closed, err)
			}
		})
	}
	// Ignoring a successful body must not hide an actual HTTP failure.
	body := &transportTestBody{reader: strings.NewReader(`{"error":"still in use"}`)}
	err := transportTestClient(http.StatusConflict, body).do(t.Context(), http.MethodDelete, "/api/delete", nil, nil)
	var failure StatusError
	if !errors.As(err, &failure) || failure.StatusCode != http.StatusConflict || failure.ErrorMessage != "still in use" || !body.closed {
		t.Fatalf("failure suppressed while draining: %T %v", err, err)
	}
}

func TestClientStreamCancelledBeforeEncoding(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	// This request would fail encoding if a canceled call reached the encoder.
	req := &ChatRequest{Options: map[string]any{"bad": func() {}}}
	err := transportTestClient(200, &transportTestBody{}).Chat(ctx, req, func(ChatResponse) error { return nil })
	if !errors.Is(err, context.Canceled) {
		t.Errorf("expected cancellation before encoding, got %v", err)
	}
}

func TestClientStreamCancelledBeforeAnotherRead(t *testing.T) {
	for _, terminal := range []bool{false, true} {
		t.Run(fmt.Sprintf("done=%t", terminal), func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			// Simulate a transport with no buffered follow-up event. Reading
			// after cancellation could block or hide it behind a network error.
			next := strings.NewReader("unexpected\n")
			first := fmt.Sprintf("{\"done\":%t}\n", terminal)
			body := &transportTestBody{reader: io.MultiReader(strings.NewReader(first), next)}
			err := transportTestClient(200, body).Chat(ctx, &ChatRequest{}, func(ChatResponse) error {
				cancel()
				return nil
			})
			wantErr := context.Canceled
			if terminal {
				wantErr = nil // The caller has already consumed Done.
			}
			if !errors.Is(err, wantErr) || int64(next.Len()) != next.Size() || !body.closed {
				t.Fatalf("err=%v remaining=%d closed=%t", err, next.Len(), body.closed)
			}
		})
	}
}

func TestClientStreamCancellationAndCallbackFailureClose(t *testing.T) {
	t.Run("callback", func(t *testing.T) {
		body := &transportTestBody{reader: strings.NewReader("{}\n{}\n")}
		stop := errors.New("stop consuming")
		err := transportTestClient(http.StatusOK, body).stream(t.Context(), http.MethodPost, "/api/chat", nil, func([]byte) error { return stop })
		if !errors.Is(err, stop) || !body.closed {
			t.Fatalf("callback cancellation=%v closed=%v", err, body.closed)
		}
	})
	t.Run("request context", func(t *testing.T) {
		cancelled := make(chan struct{})
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			fmt.Fprint(w, "{}\n")
			w.(http.Flusher).Flush()
			<-r.Context().Done()
			close(cancelled)
		}))
		defer server.Close()
		base, _ := url.Parse(server.URL)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		err := NewClient(base, server.Client()).stream(ctx, http.MethodPost, "/api/chat", nil, func([]byte) error { cancel(); return nil })
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("context cancellation lost: %v", err)
		}
		<-cancelled
	})
}

// Keep network transfer out of these component measurements. Wrapping the
// string reader deliberately hides WriterTo, as a real HTTP body does.
func benchmarkClientTransport(b *testing.B, payload string, stream bool) {
	b.Setenv("OLLAMA_AUTH", "")
	b.ReportAllocs()
	b.SetBytes(int64(len(payload)))
	client := NewClient(&url.URL{Scheme: "http", Host: "localhost"}, &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: http.StatusOK, Body: &transportTestBody{reader: strings.NewReader(payload)}, Header: make(http.Header), Request: r}, nil
	})})
	for b.Loop() {
		var err error
		if stream {
			err = client.stream(b.Context(), http.MethodPost, "/api/chat", nil, func([]byte) error { return nil })
		} else {
			err = client.do(b.Context(), http.MethodDelete, "/api/delete", nil, nil)
		}
		if err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkClientTransport(b *testing.B) {
	for _, size := range []int{64, 80 << 10, 1 << 20, 7 << 20} {
		b.Run(fmt.Sprintf("stream-%d", size), func(b *testing.B) {
			benchmarkClientTransport(b, `{"response":"`+strings.Repeat("x", size)+`"}`+"\n", true)
		})
	}
	b.Run("discard-8MiB", func(b *testing.B) { benchmarkClientTransport(b, strings.Repeat("x", 8<<20), false) })
}

func TestOperationStreamInterruptedTail(t *testing.T) {
	for _, tc := range []struct {
		tail    string
		end     error
		wantErr error
	}{
		{`{"done":tr`, io.ErrUnexpectedEOF, io.ErrUnexpectedEOF},
		{`{"done":true}`, io.ErrUnexpectedEOF, io.ErrUnexpectedEOF},
		{`{"done":true}`, io.EOF, nil},
		{`{"done":true}` + "\n", io.ErrUnexpectedEOF, nil},
	} {
		data := `{"message":{"content":"ok"}}` + "\n" + tc.tail
		body := &transportTestBody{reader: &failingReader{data: []byte(data), err: tc.end}}
		var frames []ChatResponse
		err := transportTestClient(200, body).Chat(t.Context(), &ChatRequest{}, func(frame ChatResponse) error {
			frames = append(frames, frame)
			return nil
		})
		wantFrames := 1
		if tc.wantErr == nil {
			wantFrames++
		}
		if !errors.Is(err, tc.wantErr) || len(frames) != wantFrames || frames[0].Message.Content != "ok" || !body.closed {
			t.Errorf("tail %q ending in %v: error %v, frames %+v, closed %v", tc.tail, tc.end, err, frames, body.closed)
		}
	}
}

func TestOperationStreamRequiresTerminalFrame(t *testing.T) {
	callbackErr := errors.New("callback stopped")
	for _, tc := range []struct {
		name, partial, terminal string
		run                     func(*Client, func() error) error
	}{
		{"chat", `{"message":{"content":"partial"}}`, `{"done":true}`, func(c *Client, visit func() error) error {
			return c.Chat(t.Context(), &ChatRequest{}, func(ChatResponse) error { return visit() })
		}},
		{"generate", `{"response":"partial"}`, `{"done":true}`, func(c *Client, visit func() error) error {
			return c.Generate(t.Context(), &GenerateRequest{}, func(GenerateResponse) error { return visit() })
		}},
		{"pull", `{"status":"pulling manifest"}`, `{"status":"success"}`, func(c *Client, visit func() error) error {
			return c.Pull(t.Context(), &PullRequest{}, func(ProgressResponse) error { return visit() })
		}},
		{"push", `{"status":"uploading"}`, `{"status":"success"}`, func(c *Client, visit func() error) error {
			return c.Push(t.Context(), &PushRequest{}, func(ProgressResponse) error { return visit() })
		}},
		{"create", `{"status":"creating"}`, `{"status":"success"}`, func(c *Client, visit func() error) error {
			return c.Create(t.Context(), &CreateRequest{}, func(ProgressResponse) error { return visit() })
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			for _, test := range []struct {
				input                string
				calls                int
				callbackErr, wantErr error
			}{
				{"", 0, nil, io.ErrUnexpectedEOF},
				{tc.partial, 1, nil, io.ErrUnexpectedEOF},
				{tc.partial + "\n" + tc.terminal + "\n", 2, nil, nil},
				{tc.terminal + "\n", 1, callbackErr, callbackErr},
			} {
				reader := io.Reader(strings.NewReader(test.input))
				if test.wantErr == nil {
					reader = io.MultiReader(reader, &failingReader{err: errors.New("read past terminal frame")})
				}
				body := &transportTestBody{reader: reader}
				calls := 0
				err := tc.run(transportTestClient(http.StatusOK, body), func() error { calls++; return test.callbackErr })
				if !errors.Is(err, test.wantErr) || calls != test.calls || !body.closed {
					t.Errorf("input %q: err=%v calls=%d closed=%t", test.input, err, calls, body.closed)
				}
			}
		})
	}
}

func TestDebugRenderOnlyLegacyNDJSON(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/x-ndjson; charset=utf-8")
		io.WriteString(w, "{\"done\":false}\n{\"done\":true}\n")
	}))
	defer server.Close()
	base, err := url.Parse(server.URL)
	if err != nil {
		t.Fatal(err)
	}
	client := NewClient(base, server.Client())
	enabled, disabled := true, false
	for _, stream := range []*bool{nil, &enabled, &disabled} {
		for _, endpoint := range []string{"generate", "chat"} {
			var frames []bool
			if endpoint == "generate" {
				err = client.Generate(t.Context(), &GenerateRequest{DebugRenderOnly: true, Stream: stream}, func(r GenerateResponse) error {
					frames = append(frames, r.Done)
					return nil
				})
			} else {
				err = client.Chat(t.Context(), &ChatRequest{DebugRenderOnly: true, Stream: stream}, func(r ChatResponse) error {
					frames = append(frames, r.Done)
					return nil
				})
			}
			if stream == &disabled {
				if err == nil || len(frames) != 0 {
					t.Fatalf("%s accepted multiple documents with stream=false: frames=%v, err=%v", endpoint, frames, err)
				}
			} else if err != nil || len(frames) != 2 || frames[0] || !frames[1] {
				t.Fatalf("%s legacy stream: frames=%v, err=%v", endpoint, frames, err)
			}
		}
	}
}

func TestOperationStreamDebugAndBufferedCancellation(t *testing.T) {
	for _, generate := range []bool{false, true} {
		// Both endpoints return a single JSON document for a render-only request,
		// including when the caller leaves streaming at its default.
		body := &transportTestBody{reader: strings.NewReader("{\n" + `"_debug_info":{"rendered_template":"hello"}}`)}
		client := transportTestClient(http.StatusOK, body)
		var err error
		if generate {
			err = client.Generate(t.Context(), &GenerateRequest{DebugRenderOnly: true}, func(GenerateResponse) error { return nil })
		} else {
			err = client.Chat(t.Context(), &ChatRequest{DebugRenderOnly: true}, func(ChatResponse) error { return nil })
		}
		if err != nil || !body.closed {
			t.Fatalf("debug generate=%v: %v", generate, err)
		}
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	body := &transportTestBody{reader: strings.NewReader("{}\n{}\n{\"done\":true}\n")}
	calls := 0
	err := transportTestClient(http.StatusOK, body).Chat(ctx, &ChatRequest{}, func(ChatResponse) error {
		calls++
		cancel()
		return nil
	})
	if !errors.Is(err, context.Canceled) || calls != 1 {
		t.Fatalf("cancellation: %v, calls=%d", err, calls)
	}
}

func TestTextOperationRequiresCallback(t *testing.T) {
	client := NewClient(&url.URL{Scheme: "http", Host: "localhost"}, &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
		t.Fatal("unexpected request without a response callback")
		return nil, nil
	})})
	if err := client.Generate(t.Context(), &GenerateRequest{}, nil); err == nil {
		t.Error("Generate accepted a nil callback")
	}
	if err := client.Chat(t.Context(), &ChatRequest{}, nil); err == nil {
		t.Error("Chat accepted a nil callback")
	}
}

func TestTextOperationRenderModeSurvivesCallback(t *testing.T) {
	for _, render := range []bool{true, false} {
		for _, endpoint := range []string{"chat", "generate"} {
			// Callers can prepare the next request inside a callback. The
			// response still has to satisfy the mode sent on the wire.
			body := &transportTestBody{reader: strings.NewReader(`{"_debug_info":{"rendered_template":"test"}}`)}
			client := transportTestClient(http.StatusOK, body)
			var err error
			if endpoint == "chat" {
				req := &ChatRequest{DebugRenderOnly: render}
				err = client.Chat(t.Context(), req, func(ChatResponse) error {
					req.DebugRenderOnly = !render
					return nil
				})
			} else {
				req := &GenerateRequest{DebugRenderOnly: render}
				err = client.Generate(t.Context(), req, func(GenerateResponse) error {
					req.DebugRenderOnly = !render
					return nil
				})
			}
			var wantErr error
			if !render {
				wantErr = io.ErrUnexpectedEOF
			}
			if !errors.Is(err, wantErr) || !body.closed {
				t.Errorf("%s render=%t returned %v, closed=%t", endpoint, render, err, body.closed)
			}
		}
	}
}
