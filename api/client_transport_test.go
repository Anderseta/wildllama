package api

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"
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

type idleTransportReader int

func (r *idleTransportReader) Read(b []byte) (int, error) {
	if *r > 0 {
		*r--
		return 0, nil
	}
	return copy(b, "{}"), io.EOF
}

func TestClientResultReadProgress(t *testing.T) {
	for _, ctx := range []context.Context{context.Background(), t.Context()} {
		for _, pauses := range []idleTransportReader{1, 1000} {
			count := pauses
			body := &transportTestBody{reader: &count}
			_, err := transportTestClient(200, body).List(ctx)
			if !body.closed || (pauses == 1 && err != nil) || (pauses > 1 && !errors.Is(err, io.ErrNoProgress)) {
				t.Fatalf("pauses=%d: closed=%t err=%v", pauses, body.closed, err)
			}
		}
	}
}

func TestClientDeclaredResultSize(t *testing.T) {
	for _, streamCall := range []bool{false, true} {
		for _, offset := range []int64{-1, 0, 1} {
			const result = `{"done":true}`
			body := &transportTestBody{reader: strings.NewReader(result)}
			client := NewClient(&url.URL{Scheme: "http", Host: "localhost"}, &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				return &http.Response{StatusCode: 200, Body: body, ContentLength: int64(len(result)) + offset, Header: make(http.Header), Request: r}, nil
			})})
			var err error
			called := false
			if streamCall {
				stream := false
				err = client.Chat(t.Context(), &ChatRequest{Stream: &stream}, func(ChatResponse) error { called = true; return nil })
			} else {
				_, err = client.List(t.Context())
			}
			if !body.closed || (err == nil) != (offset == 0) || called != (streamCall && offset == 0) {
				t.Fatalf("chat=%t offset=%d called=%t closed=%t err=%v", streamCall, offset, called, body.closed, err)
			}
		}
	}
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

func TestClientIncompleteAcknowledgement(t *testing.T) {
	operations := map[string]func(*Client) error{
		"list":      func(c *Client) error { _, err := c.List(t.Context()); return err },
		"copy":      func(c *Client) error { _, err := c.Copy(t.Context(), &CopyRequest{}); return err },
		"delete":    func(c *Client) error { return c.Delete(t.Context(), &DeleteRequest{}) },
		"post-blob": func(c *Client) error { return c.CreateBlob(t.Context(), "digest", strings.NewReader("data")) },
		"head-blob": func(c *Client) error { _, err := c.HeadBlob(t.Context(), "digest"); return err },
		"pull": func(c *Client) error {
			return c.Pull(t.Context(), &PullRequest{}, func(ProgressResponse) error { t.Error("unconfirmed progress"); return nil })
		},
		"chat": func(c *Client) error {
			return c.Chat(t.Context(), &ChatRequest{}, func(ChatResponse) error { t.Error("unconfirmed tokens"); return nil })
		},
	}
	for _, code := range []int{http.StatusAccepted, http.StatusPartialContent, http.StatusOK} {
		for operation, invoke := range operations {
			t.Run(fmt.Sprintf("%s/%d", operation, code), func(t *testing.T) {
				body := &transportTestBody{reader: strings.NewReader(`{"status":"success","done":true}`)}
				c := transportTestClient(code, body)
				if code == http.StatusOK {
					c.http.Transport = withResponseHeader(c.http.Transport, "Content-Range", "bytes 0-31/300")
				}
				var failure StatusError
				if err := invoke(c); !errors.As(err, &failure) || failure.StatusCode != code || !body.closed {
					t.Fatalf("got %v, closed=%t", err, body.closed)
				}
			})
		}
	}
}

func withResponseHeader(next http.RoundTripper, key, value string) http.RoundTripper {
	return roundTripFunc(func(req *http.Request) (*http.Response, error) {
		resp, err := next.RoundTrip(req)
		if err == nil {
			resp.Header.Set(key, value)
		}
		return resp, err
	})
}

func TestClientRedirectMustPreserveOperation(t *testing.T) {
	for _, code := range []int{301, 302, 303, 307, 308} {
		for _, method := range []string{"POST", "DELETE"} {
			t.Run(fmt.Sprintf("%s/%d", method, code), func(t *testing.T) {
				calls := 0
				hc := &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
					calls++
					if req.Method != method {
						t.Errorf("%s changed to %s", method, req.Method)
					}
					resp := &http.Response{Request: req, Body: http.NoBody, StatusCode: http.StatusOK, Header: make(http.Header)}
					if calls == 1 {
						resp.StatusCode = code
						resp.Header.Set("Location", "/destination")
					}
					return resp, nil
				})}
				c := NewClient(&url.URL{Scheme: "http", Host: "localhost"}, hc)
				err := c.do(t.Context(), method, "/api/test", struct{}{}, nil)
				if code == 307 || code == 308 {
					if err != nil || calls != 2 {
						t.Fatalf("valid redirect failed: %v, calls=%d", err, calls)
					}
				} else {
					var status StatusError
					if !errors.As(err, &status) || status.StatusCode != code || calls != 1 {
						t.Fatalf("unexpected completion: %v, calls=%d", err, calls)
					}
				}
				if hc.CheckRedirect != nil {
					t.Fatal("modified caller's HTTP client")
				}
			})
		}
	}
}

func TestClientErrorFrameWithoutMessage(t *testing.T) {
	for _, frame := range []string{`{"error":""}`, `{"error":"  ","done":true}`} {
		wire := `{"message":{"content":"first"}}` + "\n" + frame + "\n" + `{"done":true}`
		body := &transportTestBody{reader: strings.NewReader(wire)}
		var frames []ChatResponse
		err := transportTestClient(200, body).Chat(t.Context(), &ChatRequest{}, func(r ChatResponse) error {
			frames = append(frames, r)
			return nil
		})
		if err == nil || strings.TrimSpace(err.Error()) == "" || len(frames) != 1 || frames[0].Message.Content != "first" || !body.closed {
			t.Errorf("frame %s: err=%v frames=%+v closed=%t", frame, err, frames, body.closed)
		}
	}
}

func TestChatOperationFrameValidation(t *testing.T) {
	const first = `{"message":{"role":"ASSISTANT","content":"first"}}`
	for _, tc := range []struct {
		frame, want string
	}{
		{`{"message":false,"done":true,"ErRoR":"busy"}`, "busy"},
		{`{"done":true,"erro\u0072":"stopped"}`, "stopped"},
		{`{"\u0065rror":1,"done":true}`, "invalid JSON response:"},
		{`{"done":true}{}`, "invalid JSON response:"},
		{`{"done":true,}`, "invalid JSON response:"},
		{`{"done":true`, "invalid JSON response:"},
		{`{"done":"true"}`, "json: cannot unmarshal"},
		{`{"error":null,"message":{"content":"error"},"done":true}`, ""},
		{`{"message":{"error":"nested"},"done":true}`, ""},
		{`{"done":true}`, ""},
	} {
		body := &transportTestBody{reader: strings.NewReader(first + "\n" + tc.frame)}
		var frames []ChatResponse
		err := transportTestClient(200, body).Chat(t.Context(), &ChatRequest{}, func(r ChatResponse) error {
			frames = append(frames, r)
			return nil
		})
		if !body.closed || len(frames) == 0 || frames[0].Message.Role != "assistant" || frames[0].Message.Content != "first" {
			t.Fatalf("%s: lost first message or body not closed", tc.frame)
		}
		if tc.want == "" {
			if err != nil || len(frames) != 2 || !frames[1].Done || frames[1].Message.Role != "" {
				t.Errorf("%s: frames=%+v, err=%v", tc.frame, frames, err)
			}
			continue
		}
		if len(frames) != 1 || err == nil || !strings.HasPrefix(err.Error(), tc.want) {
			t.Errorf("%s: frames=%v, err=%v, want %s", tc.frame, len(frames), err, tc.want)
		}
		if !json.Valid([]byte(tc.frame)) {
			var syntax *json.SyntaxError
			if !errors.As(err, &syntax) {
				t.Errorf("%s: lost syntax error: %v", tc.frame, err)
			}
		}
	}
}

func TestOperationFrameSyntaxError(t *testing.T) {
	// A bad field followed by a syntax error must still produce the same
	// syntax diagnostic as a raw stream and never reach either callback.
	const wire = `{"done":"yes","message":false,}`
	for _, raw := range []bool{false, true} {
		body := &transportTestBody{reader: strings.NewReader(wire)}
		client := transportTestClient(http.StatusOK, body)
		called := false
		var err error
		if raw {
			err = client.stream(t.Context(), http.MethodPost, "/api/chat", nil, func([]byte) error { called = true; return nil })
		} else {
			err = client.Chat(t.Context(), &ChatRequest{}, func(ChatResponse) error { called = true; return nil })
		}
		var syntax *json.SyntaxError
		if called || !body.closed || !errors.As(err, &syntax) || syntax.Offset != int64(len(wire)) || !strings.HasPrefix(err.Error(), "invalid JSON response:") {
			t.Errorf("raw=%v called=%v closed=%v err=%v", raw, called, body.closed, err)
		}
	}
}

func TestGenerateRetainedFrames(t *testing.T) {
	const wire = `{"model":"local","response":"A","context":[1,2],"_debug_info":{"rendered_template":"first"}}
{"context":[3],"_debug_info":{"rendered_template":"second"}}
{"done":true}`
	body := &transportTestBody{reader: strings.NewReader(wire)}
	var got []GenerateResponse
	err := transportTestClient(http.StatusOK, body).Generate(t.Context(), &GenerateRequest{}, func(r GenerateResponse) error {
		got = append(got, r)
		return nil
	})
	want := []GenerateResponse{
		{Model: "local", Response: "A", Context: []int{1, 2}, DebugInfo: &DebugInfo{RenderedTemplate: "first"}},
		{Context: []int{3}, DebugInfo: &DebugInfo{RenderedTemplate: "second"}},
		{Done: true},
	}
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Fatalf("retained frames changed: %+v, err=%v", got, err)
	}
}

func TestClientResultErrorEnvelope(t *testing.T) {
	for _, tc := range []struct{ wire, want string }{
		{`{"error":""}`, "server returned an error without a message"},
		{`{"e\u0072ror":"disk full"}`, "disk full"},
		{`{"status":"success","\u0065rror":"failed"}`, "failed"},
		{`{"status":"success","erro\u0072":"failed"}`, "failed"},
		{`{"eRror":"disk full"}`, "disk full"},
	} {
		body := &transportTestBody{reader: strings.NewReader(tc.wire)}
		result, err := transportTestClient(200, body).Copy(t.Context(), &CopyRequest{})
		if result != nil || err == nil || err.Error() != tc.want || !body.closed {
			t.Errorf("result %s: result=%+v err=%v closed=%t", tc.wire, result, err, body.closed)
		}
	}
	body := &transportTestBody{reader: strings.NewReader(`{"error":null,"status":"success"}`)}
	if result, err := transportTestClient(200, body).Copy(t.Context(), &CopyRequest{}); err != nil || result == nil || result.Status != "success" {
		t.Errorf("null error: result=%+v err=%v", result, err)
	}
}

func TestClientAcknowledgementErrorJSON(t *testing.T) {
	for _, operation := range []string{"list", "copy", "delete", "blob"} {
		t.Run(operation, func(t *testing.T) {
			body := &transportTestBody{reader: strings.NewReader(`{"error":"disk full"}`)}
			c := transportTestClient(200, body)
			c.http.Transport = withResponseHeader(c.http.Transport, "Content-Type", "application/json; charset=utf-8")
			var err error
			switch operation {
			case "list":
				_, err = c.List(t.Context())
			case "copy":
				_, err = c.Copy(t.Context(), &CopyRequest{})
			case "delete":
				err = c.Delete(t.Context(), &DeleteRequest{})
			case "blob":
				err = c.CreateBlob(t.Context(), "digest", strings.NewReader("data"))
			}
			if err == nil || !strings.Contains(err.Error(), "disk full") || !body.closed {
				t.Fatalf("got %v, closed=%t", err, body.closed)
			}
		})
	}
	body := &transportTestBody{reader: strings.NewReader(`{"model_info":{"error":"nested"}}`)}
	if _, err := transportTestClient(200, body).Show(t.Context(), &ShowRequest{}); err != nil {
		t.Fatalf("nested key in valid model metadata rejected: %v", err)
	}
}

func TestClientAcknowledgementWithoutJSONContentType(t *testing.T) {
	for _, media := range []string{"", "text/plain; charset=utf-8", "application/problem+json", "application/octet-stream"} {
		for _, wire := range []string{"  \r\n {\"error\":\"upload failed\"}", "{\"error\":", "{}\n{\"error\":\"late\"}"} {
			body := &transportTestBody{reader: strings.NewReader(wire)}
			c := transportTestClient(200, body)
			if media != "" {
				c.http.Transport = withResponseHeader(c.http.Transport, "Content-Type", media)
			}
			err := c.CreateBlob(t.Context(), "digest", strings.NewReader("synthetic"))
			if err == nil || !body.closed || strings.Contains(wire, "upload failed") && !strings.Contains(err.Error(), "upload failed") {
				t.Errorf("acknowledgement %q %s: err=%v closed=%v", media, wire, err, body.closed)
			}
		}
	}
	for _, wire := range []string{"", " \t\r\n", "OK", "created successfully", " { \"status\": \"success\" }"} {
		body := &transportTestBody{reader: strings.NewReader(wire)}
		c := transportTestClient(200, body)
		if err := c.Delete(t.Context(), &DeleteRequest{}); err != nil || !body.closed || body.read != len(wire) {
			t.Errorf("legacy acknowledgement %q: %v", wire, err)
		}
	}
}

func TestClientJSONAcknowledgementRequiresWholeDocument(t *testing.T) {
	for _, tc := range []struct {
		name, wire string
		bad        bool
	}{
		{"empty", "", false},
		{"legacy null", "null", false},
		{"ordinary success", `{"status":"success"}`, false},
		{"truncated", `{"erro`, true},
		{"trailing", `{} {}`, true},
		{"oversized error", `{"error":"` + strings.Repeat("x", 70<<10) + `"}`, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := &transportTestBody{reader: strings.NewReader(tc.wire)}
			client := transportTestClient(200, body)
			client.http.Transport = withResponseHeader(client.http.Transport, "Content-Type", "application/json")
			err := client.Signout(t.Context())
			if (err != nil) != tc.bad || !body.closed || body.read > (64<<10)+1 {
				t.Fatalf("got %v, closed=%t, read=%d", err, body.closed, body.read)
			}
		})
	}
}

func TestClientSameMethodRedirectKeepsCallerPolicy(t *testing.T) {
	denied := errors.New("redirect declined")
	c := transportTestClient(http.StatusTemporaryRedirect, http.NoBody)
	c.http.Transport = withResponseHeader(c.http.Transport, "Location", "/replacement")
	c.http.CheckRedirect = func(*http.Request, []*http.Request) error { return denied }
	if _, err := c.Copy(t.Context(), &CopyRequest{}); !errors.Is(err, denied) {
		t.Fatalf("ignored caller redirect policy: %v", err)
	}
}

func TestClientInvalidAuthResponseDropsPartialFields(t *testing.T) {
	body := &transportTestBody{reader: strings.NewReader(`{"signin_url":"https://example.com/partial","error":{}}`)}
	_, err := transportTestClient(http.StatusUnauthorized, body).List(t.Context())
	var auth AuthorizationError
	if !errors.As(err, &auth) || auth.SigninURL != "" || !body.closed {
		t.Fatalf("invalid authorization response: %+v, closed=%t", auth, body.closed)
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

// Some transports honor cancellation before returning headers but require
// the caller to close the body to unblock an outstanding Read.
type waitingStreamBody struct {
	*io.PipeReader
	cancel context.CancelFunc
	closes atomic.Int32
}

func (b *waitingStreamBody) Read(p []byte) (int, error) {
	b.cancel()
	return b.PipeReader.Read(p)
}

func (b *waitingStreamBody) Close() error {
	b.closes.Add(1)
	return b.PipeReader.Close()
}

func TestClientCancelDuringSynchronousRead(t *testing.T) {
	for _, op := range []string{"list", "delete", "store", "head", "error"} {
		t.Run(op, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			reader, writer := io.Pipe()
			defer writer.Close()
			body := &waitingStreamBody{PipeReader: reader, cancel: cancel}
			status := http.StatusOK
			if op == "error" {
				status = http.StatusServiceUnavailable
			}
			client := transportTestClient(status, body)
			result := make(chan error, 1)
			go func() {
				var err error
				switch op {
				case "list", "error":
					_, err = client.List(ctx)
				case "delete":
					err = client.Delete(ctx, &DeleteRequest{})
				case "store":
					err = client.CreateBlobWithSize(ctx, "digest", strings.NewReader("fixture"), 7)
				case "head":
					_, err = client.HeadBlobWithSize(ctx, "digest", 7)
				}
				result <- err
			}()
			select {
			case err := <-result:
				if !errors.Is(err, context.Canceled) || body.closes.Load() != 1 {
					t.Fatalf("err=%v closes=%d", err, body.closes.Load())
				}
				if op == "error" {
					var se StatusError
					if !errors.As(err, &se) || se.StatusCode != status {
						t.Fatalf("lost status: %v", err)
					}
				}
			case <-time.After(time.Second):
				writer.Close()
				<-result
				t.Fatal("synchronous read blocked after cancellation")
			}
		})
	}
}

func TestClientStreamCancelDuringBodyRead(t *testing.T) {
	for _, tc := range []struct {
		name   string
		status int
		stream bool
	}{
		{"streamed chat", http.StatusOK, true},
		{"single generation", http.StatusOK, false},
		{"error details", http.StatusServiceUnavailable, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			reader, writer := io.Pipe()
			defer writer.Close()
			body := &waitingStreamBody{PipeReader: reader, cancel: cancel}
			client := transportTestClient(tc.status, body)
			result := make(chan error, 1)
			go func() {
				if tc.stream {
					result <- client.Chat(ctx, &ChatRequest{}, func(ChatResponse) error { return errors.New("unexpected chat response") })
				} else {
					result <- client.Generate(ctx, &GenerateRequest{Stream: &tc.stream}, func(GenerateResponse) error { return errors.New("unexpected generation") })
				}
			}()
			select {
			case err := <-result:
				if !errors.Is(err, context.Canceled) || body.closes.Load() != 1 {
					t.Fatalf("error=%v closes=%d", err, body.closes.Load())
				}
				if tc.status >= 400 {
					var status StatusError
					if !errors.As(err, &status) || status.StatusCode != tc.status {
						t.Fatalf("HTTP status lost on cancellation: %v", err)
					}
				}
			case <-time.After(time.Second):
				writer.Close()
				<-result
				t.Fatal("canceled operation blocked reading the response body")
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

func BenchmarkClientTextOperation(b *testing.B) {
	b.Setenv("OLLAMA_AUTH", "")
	const token = `{"model":"local","created_at":"2026-01-01T00:00:00Z","message":{"role":"assistant","content":"text"},"done":false}` + "\n"
	const done = `{"done":true}` + "\n"
	for _, tc := range []struct {
		name, payload string
		stream        bool
	}{
		{"chat-tokens", strings.Repeat(token, 256) + done, true},
		{"generate-large", `{"response":"` + strings.Repeat("x", 1<<20) + `","done":true}`, false},
	} {
		b.Run(tc.name, func(b *testing.B) {
			b.SetBytes(int64(len(tc.payload)))
			b.ReportAllocs()
			for b.Loop() {
				body := &transportTestBody{reader: strings.NewReader(tc.payload)}
				client := transportTestClient(http.StatusOK, body)
				var err error
				if tc.stream {
					err = client.Chat(b.Context(), &ChatRequest{}, func(ChatResponse) error { return nil })
				} else {
					err = client.Generate(b.Context(), &GenerateRequest{Stream: &tc.stream}, func(GenerateResponse) error { return nil })
				}
				if err != nil {
					b.Fatal(err)
				}
			}
		})
	}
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
