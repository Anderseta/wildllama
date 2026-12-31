// Package api implements the client-side API for code wishing to interact
// with the ollama service. The methods of the [Client] type correspond to
// the ollama REST API as described in [the API documentation].
// The ollama command-line client itself uses this package to interact with
// the backend service.
//
// # Examples
//
// Several examples of using this package are available [in the GitHub
// repository].
//
// [the API documentation]: https://github.com/ollama/ollama/blob/main/docs/api.md
// [in the GitHub repository]: https://github.com/ollama/ollama/tree/main/api/examples
package api

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"net/url"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/auth"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/internal/streamio"
	"github.com/ollama/ollama/version"
)

// Client encapsulates client state for interacting with the ollama
// service. Use [ClientFromEnvironment] to create new Clients.
type Client struct {
	base *url.URL
	http *http.Client
}

const maxDiagnostic = 64 << 10

// Read the diagnostic as a single HTTP entity, even for a streaming request.
// Reverse proxies sometimes send a formatted JSON object or a long HTML page.
func responseError(resp *http.Response, stream bool) error {
	body, err := io.ReadAll(io.LimitReader(resp.Body, maxDiagnostic+1))
	if err != nil {
		// The headers are authoritative even when the diagnostic was cut off.
		// Don't parse a partial message or pass on a truncated sign-in URL.
		if resp.StatusCode == http.StatusUnauthorized {
			return errors.Join(AuthorizationError{StatusCode: resp.StatusCode, Status: resp.Status}, err)
		}
		return errors.Join(StatusError{StatusCode: resp.StatusCode, Status: resp.Status}, err)
	}
	var detail struct {
		Message   string `json:"error"`
		SigninURL string `json:"signin_url"`
	}
	if len(body) > maxDiagnostic {
		detail.Message = string(body[:maxDiagnostic]) + "…"
	} else if err := json.Unmarshal(body, &detail); err != nil {
		// Unmarshal can fill individual fields before a later type mismatch.
		detail.SigninURL = ""
		detail.Message = string(bytes.TrimSpace(body))
	}
	if resp.StatusCode == http.StatusUnauthorized {
		return AuthorizationError{StatusCode: resp.StatusCode, Status: resp.Status, SigninURL: detail.SigninURL}
	}
	failure := StatusError{StatusCode: resp.StatusCode, ErrorMessage: detail.Message}
	// Existing non-stream callers display the server's message verbatim.
	if stream || detail.Message == "" {
		failure.Status = resp.Status
	}
	return failure
}

// ClientFromEnvironment creates a new [Client] using configuration from the
// environment variable OLLAMA_HOST, which points to the network host and
// port on which the ollama service is listening. The format of this variable
// is:
//
//	<scheme>://<host>:<port>
//
// If the variable is not specified, a default ollama host and port will be
// used.
func ClientFromEnvironment() (*Client, error) {
	return &Client{
		base: envconfig.Host(),
		http: http.DefaultClient,
	}, nil
}

func NewClient(base *url.URL, http *http.Client) *Client {
	return &Client{
		base: base,
		http: http,
	}
}

func getAuthorizationToken(ctx context.Context, challenge string) (string, error) {
	token, err := auth.Sign(ctx, []byte(challenge))
	if err != nil {
		return "", err
	}
	return token, nil
}

func (c *Client) request(ctx context.Context, method, path string, reqData any, accept string) (*http.Response, error) {
	if ctx != nil && ctx.Err() != nil {
		return nil, ctx.Err()
	}
	var reqBody io.Reader
	var data []byte
	var err error

	switch reqData := reqData.(type) {
	case io.Reader:
		// reqData is already an io.Reader
		reqBody = reqData
	case nil:
		// noop
	default:
		data, err = json.Marshal(reqData)
		if err != nil {
			return nil, err
		}

		reqBody = bytes.NewReader(data)
	}

	requestURL := c.base.JoinPath(path)

	var token string
	if envconfig.UseAuth() || c.base.Hostname() == "ollama.com" {
		now := strconv.FormatInt(time.Now().Unix(), 10)
		chal := fmt.Sprintf("%s,%s?ts=%s", method, path, now)
		token, err = getAuthorizationToken(ctx, chal)
		if err != nil {
			return nil, err
		}

		q := requestURL.Query()
		q.Set("ts", now)
		requestURL.RawQuery = q.Encode()
	}

	request, err := http.NewRequestWithContext(ctx, method, requestURL.String(), reqBody)
	if err != nil {
		return nil, err
	}
	if upload, ok := reqBody.(sizedBlobReader); ok {
		request.ContentLength = upload.size
		if upload.size == 0 {
			request.Body = http.NoBody
		}
	}

	request.Header.Set("Content-Type", "application/json")
	request.Header.Set("Accept", accept)
	request.Header.Set("User-Agent", fmt.Sprintf("ollama/%s (%s %s) Go/%s", version.Version, runtime.GOARCH, runtime.GOOS, runtime.Version()))

	if token != "" {
		request.Header.Set("Authorization", token)
	}

	client := c.http
	if method == http.MethodPost || method == http.MethodDelete {
		// net/http rewrites 301/302/303 into GET, so a landing page could
		// acknowledge a write that never ran. Keep same-method redirects
		// and any caller-supplied policy without changing the shared client.
		local := *client
		local.CheckRedirect = func(next *http.Request, via []*http.Request) error {
			if next.Method != method {
				return http.ErrUseLastResponse
			}
			if check := c.http.CheckRedirect; check != nil {
				return check(next, via)
			}
			if len(via) >= 10 {
				return errors.New("stopped after 10 redirects")
			}
			return nil
		}
		client = &local
	}
	resp, err := client.Do(request)
	if err != nil {
		return nil, err
	}
	// The synchronous API never requests byte ranges or polls a 202 job.
	// Do not consume a partial stream, even if it contains a terminal frame.
	if resp.StatusCode >= 200 && resp.StatusCode < 300 &&
		(resp.StatusCode == http.StatusAccepted || resp.StatusCode == http.StatusPartialContent || len(resp.Header.Values("Content-Range")) > 0) {
		resp.Body.Close()
		return nil, StatusError{StatusCode: resp.StatusCode, Status: resp.Status, ErrorMessage: "incomplete HTTP response"}
	}
	return resp, nil
}

var errEmptyResponse = fmt.Errorf("empty JSON response: %w", io.ErrUnexpectedEOF)

// Skip a second JSON pass over large embeddings and model metadata unless
// a key might match "error". encoding/json accepts case variants and Unicode
// escapes. Leave nesting and the actual key comparison to the decoder.
func mayContainResultError(body []byte) bool {
	const key = `"error"`
	for {
		i := bytes.IndexByte(body, '"')
		if i < 0 || len(body)-i < len(key) {
			return false
		}
		prefix := body[i : i+len(key)]
		switch prefix[1] {
		case 'e', 'E', '\\':
			if bytes.EqualFold(prefix, []byte(key)) || bytes.Contains(prefix, []byte(`\u`)) {
				return true
			}
		}
		body = body[i+1:]
	}
}

// A proxy can preserve the API error document while rewriting the status to
// 200. Only an error at the top level applies to the operation.
func checkResultError(body []byte) error {
	var envelope struct {
		Error *string `json:"error"`
	}
	if err := json.Unmarshal(body, &envelope); err != nil {
		return fmt.Errorf("invalid JSON response: %w", err)
	}
	if envelope.Error == nil {
		return nil
	}
	// A runner can fail without a diagnostic. Never deliver that frame as
	// a token or let a subsequent success marker hide the failure.
	if strings.TrimSpace(*envelope.Error) == "" {
		return errors.New("server returned an error without a message")
	}
	return errors.New(*envelope.Error)
}

func drainAcknowledgement(resp *http.Response) error {
	if resp.Body == http.NoBody {
		return nil
	}
	var source io.Reader = resp.Body
	if media, _, _ := mime.ParseMediaType(resp.Header.Get("Content-Type")); media != "application/json" && !strings.HasSuffix(media, "+json") {
		// Some servers omit the media type or label JSON as plain text.
		// Inspect object acknowledgements even then. Stream arbitrary legacy
		// text to discard without buffering the entire response.
		reader := bufio.NewReaderSize(source, 512)
		for {
			ch, err := reader.ReadByte()
			if err == io.EOF {
				return nil
			}
			if err != nil {
				return err
			}
			if ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' {
				continue
			}
			if ch != '{' {
				_, err := io.Copy(io.Discard, reader)
				return err
			}
			if err := reader.UnreadByte(); err != nil {
				return err
			}
			source = reader
			break
		}
	}
	// These operations have no result payload. Inspect a bounded diagnostic
	// and never turn an incomplete JSON document into success.
	body, err := io.ReadAll(io.LimitReader(source, maxDiagnostic+1))
	if err != nil {
		return err
	}
	if len(body) > maxDiagnostic {
		return errors.New("oversized JSON acknowledgement")
	}
	body = bytes.TrimSpace(body)
	if len(body) == 0 || (body[0] != '{' && json.Valid(body)) {
		return nil
	}
	return checkResultError(body)
}

func (c *Client) do(ctx context.Context, method, path string, reqData, respData any) error {
	respObj, err := c.request(ctx, method, path, reqData, "application/json")
	if err != nil {
		return err
	}
	defer closeResponseOnCancel(ctx, respObj)()

	if respObj.StatusCode < http.StatusOK || respObj.StatusCode >= http.StatusMultipleChoices {
		return responseError(respObj, false)
	}
	if respData == nil {
		return drainAcknowledgement(respObj)
	}

	respBody, err := readResultBody(respObj)
	if err != nil {
		return err
	}

	respBody = bytes.TrimSpace(respBody)
	if len(respBody) == 0 {
		return errEmptyResponse
	}
	if bytes.Equal(respBody, []byte("null")) {
		return errors.New("expected JSON result, received null")
	}
	if mayContainResultError(respBody) {
		if err := checkResultError(respBody); err != nil {
			return err
		}
	}
	return json.Unmarshal(respBody, respData)
}

const maxBufferSize = 8 * format.MegaByte

func readResultBody(resp *http.Response) ([]byte, error) {
	return streamio.ReadReply(resp.Body, resp.ContentLength, false)
}

func operationResponseMode(request any) (single, renderOnly bool) {
	switch r := request.(type) {
	case *GenerateRequest:
		return r != nil && r.Stream != nil && !*r.Stream, r != nil && r.DebugRenderOnly
	case *ChatRequest:
		return r != nil && r.Stream != nil && !*r.Stream, r != nil && r.DebugRenderOnly
	case *PullRequest:
		return r != nil && r.Stream != nil && !*r.Stream, false
	case *PushRequest:
		return r != nil && r.Stream != nil && !*r.Stream, false
	case *CreateRequest:
		return r != nil && r.Stream != nil && !*r.Stream, false
	default:
		return false, false
	}
}

type contextResponseBody struct {
	io.ReadCloser
	ctx context.Context
}

func (b contextResponseBody) Read(p []byte) (int, error) {
	if err := b.ctx.Err(); err != nil {
		return 0, err
	}
	n, err := streamio.ReadSome(b.ReadCloser, p)
	// Closing a pending read may report EOF or a transport-specific error.
	// Translate it here so callback errors and accepted Done frames still win.
	if canceled := b.ctx.Err(); canceled != nil {
		return 0, canceled
	}
	return n, err
}

// A transport may stop observing the context after returning headers. Even
// non-streamed calls can block on the result or error body. Interrupt reads
// and wait for exactly one Close before handing control back to the caller.
func closeResponseOnCancel(ctx context.Context, resp *http.Response) func() {
	body := resp.Body
	if body == http.NoBody {
		return func() { _ = body.Close() }
	}
	resp.Body = contextResponseBody{ReadCloser: body, ctx: ctx}
	if ctx.Done() == nil {
		return func() { _ = body.Close() }
	}
	return streamio.CloseOnCancel(ctx, body)
}

func (c *Client) stream(ctx context.Context, method, path string, data any, fn func([]byte) error) error {
	return c.streamFrames(ctx, method, path, data, func(frame []byte) error {
		// Raw callbacks need a syntax check. Typed operations already get
		// one from json.Unmarshal before they invoke the caller.
		if !json.Valid(frame) {
			return checkResultError(frame)
		}
		return fn(frame)
	})
}

func (c *Client) streamFrames(ctx context.Context, method, path string, data any, fn func([]byte) error) error {
	single, renderOnly := operationResponseMode(data)
	accept := "application/x-ndjson"
	if single || renderOnly {
		accept = "application/json"
	}
	response, err := c.request(ctx, method, path, data, accept)
	if err != nil {
		return err
	}
	defer closeResponseOnCancel(ctx, response)()

	if response.StatusCode < http.StatusOK || response.StatusCode >= http.StatusMultipleChoices {
		return responseError(response, true)
	}
	visit := func(bts []byte) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := visitOperationFrame(bts, fn); err != nil {
			return err
		}
		// A callback may cancel the request. Stop before asking the
		// transport for another token, preserving callback errors and Done.
		return ctx.Err()
	}
	if renderOnly && !single {
		// Older servers can ignore the render-only flag and stream real tokens.
		mediaType, _, _ := mime.ParseMediaType(response.Header.Get("Content-Type"))
		single = mediaType != "application/x-ndjson"
	}
	if single {
		// A non-streamed result is one JSON document. Its formatting and
		// total size are independent of the per-line bound on token frames.
		body, err := readResultBody(response)
		if err != nil {
			return err
		}
		return visit(body)
	}
	return readStreamFrames(response.Body, response.ContentLength, visit)
}

func visitOperationFrame(frame []byte, fn func([]byte) error) error {
	frame = bytes.TrimSpace(frame)
	if len(frame) == 0 {
		return nil
	}
	if frame[0] != '{' {
		const previewLimit = 1024
		return fmt.Errorf("expected a JSON object in response: %s", frame[:min(len(frame), previewLimit)])
	}
	// Server errors take precedence over errors decoding typed fields.
	if mayContainResultError(frame) {
		if err := checkResultError(frame); err != nil {
			return err
		}
	}
	return fn(frame)
}

// Allocate on demand. Separate size classes keep a large tool result out of
// later small requests. The GC can reclaim idle scratch buffers.
var frameScratch = [...]struct {
	size int
	pool sync.Pool
}{
	{size: 16 << 10},
	{size: 128 << 10},
	{size: 1152 << 10},
	{size: maxBufferSize},
}

func growFrame(partial []byte, need int, length int64) []byte {
	size := int(maxBufferSize)
	var next []byte
	for i := range frameScratch {
		tier := &frameScratch[i]
		if need <= tier.size {
			size = tier.size
			if length <= 0 || length >= int64(size) {
				if cached, ok := tier.pool.Get().(*[]byte); ok {
					next = (*cached)[:len(partial)]
				}
			}
			break
		}
	}
	if next == nil {
		if length >= int64(need) && length < int64(size) {
			size = int(length)
		}
		next = make([]byte, len(partial), size)
	}
	copy(next, partial)
	releaseFrame(partial)
	return next
}

func releaseFrame(frame []byte) {
	if frame == nil {
		return
	}
	for i := range frameScratch {
		if cap(frame) == frameScratch[i].size {
			clear(frame[:cap(frame)])
			frameScratch[i].pool.Put(&frame)
			return
		}
	}
}

// Short token frames borrow the reader's buffer. Only a record crossing a
// buffer boundary needs scratch space. Reuse it for consecutive large frames,
// then drop it when normal token traffic resumes.
func readStreamFrames(body io.Reader, length int64, visit func([]byte) error) error {
	reader := bufio.NewReader(body)
	var partial []byte
	defer func() { releaseFrame(partial) }()
	for {
		frame, err := reader.ReadSlice('\n')
		// Only a clean EOF can delimit an unterminated final record. On a
		// transport error the tail may be partial, even if it parses as JSON.
		if err != nil && err != io.EOF && err != bufio.ErrBufferFull {
			return err
		}
		if len(partial) != 0 || err == bufio.ErrBufferFull {
			need := len(partial) + len(frame)
			if need > maxBufferSize || (need == maxBufferSize && !bytes.HasSuffix(frame, []byte{'\n'})) {
				return bufio.ErrTooLong
			}
			if need > cap(partial) {
				partial = growFrame(partial, need, length)
			}
			partial = append(partial, frame...)
			if err == bufio.ErrBufferFull {
				continue
			}
			frame = partial
			partial = partial[:0]
		} else if cap(partial) > 128<<10 {
			releaseFrame(partial)
			partial = nil
		}
		if len(frame) > 0 {
			frame = bytes.TrimSuffix(frame, []byte{'\n'})
			frame = bytes.TrimSuffix(frame, []byte{'\r'})
			if visitErr := visit(frame); visitErr != nil {
				return visitErr
			}
		}
		if err == io.EOF {
			return nil
		}
	}
}

// A closed connection alone does not confirm that inference or a transfer finished.
var errStreamComplete = errors.New("received terminal frame")

func streamOperation[T any](ctx context.Context, client *Client, path string, request any, visit func(T) error, complete func(T) bool) error {
	if visit == nil {
		return fmt.Errorf("%s requires a response callback", path)
	}
	var response T
	var text streamTextDecoder
	err := client.streamFrames(ctx, http.MethodPost, path, request, func(frame []byte) error {
		if !text.decode(frame, &response) {
			if err := json.Unmarshal(frame, &response); err != nil {
				if !json.Valid(frame) {
					return fmt.Errorf("invalid JSON response: %w", err)
				}
				return err
			}
		}
		if err := visit(response); err != nil {
			return err
		}
		if complete(response) {
			return errStreamComplete
		}
		// Reuse only the struct. Drop references before the next read so
		// omitted fields stay zero and retained slices remain independent.
		var zero T
		response = zero
		return nil
	})
	switch err {
	case errStreamComplete:
		return nil
	case nil:
		if err := ctx.Err(); err != nil {
			return err
		}
		return fmt.Errorf("%s ended before completion: %w", path, io.ErrUnexpectedEOF)
	default:
		return err
	}
}

func progressComplete(response ProgressResponse) bool {
	return response.Status == "success"
}

// GenerateResponseFunc is a function that [Client.Generate] invokes every time
// a response is received from the service. If this function returns an error,
// [Client.Generate] will stop generating and return this error.
type GenerateResponseFunc func(GenerateResponse) error

// Generate generates a response for a given prompt. The req parameter should
// be populated with prompt details. fn is called for each response (there may
// be multiple responses, e.g. in case streaming is enabled).
func (c *Client) Generate(ctx context.Context, req *GenerateRequest, fn GenerateResponseFunc) error {
	renderOnly := req != nil && req.DebugRenderOnly
	return streamOperation(ctx, c, "/api/generate", req, fn, func(response GenerateResponse) bool {
		return response.Done || (renderOnly && response.DebugInfo != nil)
	})
}

// ChatResponseFunc is a function that [Client.Chat] invokes every time
// a response is received from the service. If this function returns an error,
// [Client.Chat] will stop generating and return this error.
type ChatResponseFunc func(ChatResponse) error

// Chat generates the next message in a chat. [ChatRequest] may contain a
// sequence of messages which can be used to maintain chat history with a model.
// fn is called for each response (there may be multiple responses, e.g. if case
// streaming is enabled).
func (c *Client) Chat(ctx context.Context, req *ChatRequest, fn ChatResponseFunc) error {
	renderOnly := req != nil && req.DebugRenderOnly
	return streamOperation(ctx, c, "/api/chat", req, fn, func(response ChatResponse) bool {
		return response.Done || (renderOnly && response.DebugInfo != nil)
	})
}

// PullProgressFunc is a function that [Client.Pull] invokes every time there
// is progress with a "pull" request sent to the service. If this function
// returns an error, [Client.Pull] will stop the process and return this error.
type PullProgressFunc func(ProgressResponse) error

// Pull downloads a model from the ollama library. fn is called each time
// progress is made on the request and can be used to display a progress bar,
// etc.
func (c *Client) Pull(ctx context.Context, req *PullRequest, fn PullProgressFunc) error {
	return streamOperation(ctx, c, "/api/pull", req, fn, progressComplete)
}

// PushProgressFunc is a function that [Client.Push] invokes when progress is
// made.
// It's similar to other progress function types like [PullProgressFunc].
type PushProgressFunc func(ProgressResponse) error

// Push uploads a model to the model library; requires registering for ollama.ai
// and adding a public key first. fn is called each time progress is made on
// the request and can be used to display a progress bar, etc.
func (c *Client) Push(ctx context.Context, req *PushRequest, fn PushProgressFunc) error {
	return streamOperation(ctx, c, "/api/push", req, fn, progressComplete)
}

// CreateProgressFunc is a function that [Client.Create] invokes when progress
// is made.
// It's similar to other progress function types like [PullProgressFunc].
type CreateProgressFunc func(ProgressResponse) error

// Create creates a model from a [Modelfile]. fn is a progress function that
// behaves similarly to other methods (see [Client.Pull]).
//
// [Modelfile]: https://github.com/ollama/ollama/blob/main/docs/modelfile.mdx
func (c *Client) Create(ctx context.Context, req *CreateRequest, fn CreateProgressFunc) error {
	return streamOperation(ctx, c, "/api/create", req, fn, progressComplete)
}

// List lists models that are available locally.
func (c *Client) List(ctx context.Context) (*ListResponse, error) {
	var lr ListResponse
	if err := c.do(ctx, http.MethodGet, "/api/tags", nil, &lr); err != nil {
		return nil, err
	}
	return &lr, nil
}

// ModelRecommendationsExperimental lists model recommendations from the local
// server's experimental recommendations endpoint.
func (c *Client) ModelRecommendationsExperimental(ctx context.Context) (*ModelRecommendationsResponse, error) {
	var resp ModelRecommendationsResponse
	if err := c.do(ctx, http.MethodGet, "/api/experimental/model-recommendations", nil, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

// ListRunning lists running models.
func (c *Client) ListRunning(ctx context.Context) (*ProcessResponse, error) {
	var lr ProcessResponse
	if err := c.do(ctx, http.MethodGet, "/api/ps", nil, &lr); err != nil {
		return nil, err
	}
	return &lr, nil
}

// Copy copies a model - creating a model with another name from an existing
// model. Status carries a warning when the copy drops manifest list children
// that are not held locally.
func (c *Client) Copy(ctx context.Context, req *CopyRequest) (*ProgressResponse, error) {
	var resp ProgressResponse
	if err := c.do(ctx, http.MethodPost, "/api/copy", req, &resp); err != nil && err != errEmptyResponse {
		return nil, err
	}
	return &resp, nil
}

// Delete deletes a model and its data.
func (c *Client) Delete(ctx context.Context, req *DeleteRequest) error {
	if err := c.do(ctx, http.MethodDelete, "/api/delete", req, nil); err != nil {
		return err
	}
	return nil
}

// Show obtains model information, including details, modelfile, license etc.
func (c *Client) Show(ctx context.Context, req *ShowRequest) (*ShowResponse, error) {
	var resp ShowResponse
	if err := c.do(ctx, http.MethodPost, "/api/show", req, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

// ShowManifests obtains model information for all manifests in a manifest list.
func (c *Client) ShowManifests(ctx context.Context, req *ShowRequest) (*ShowManifestsResponse, error) {
	showReq := &ShowRequest{AllManifests: true}
	if req != nil {
		*showReq = *req
		showReq.AllManifests = true
	}

	var resp ShowManifestsResponse
	if err := c.do(ctx, http.MethodPost, "/api/show", showReq, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

// Heartbeat checks if the server has started and is responsive; if yes, it
// returns nil, otherwise an error.
func (c *Client) Heartbeat(ctx context.Context) error {
	if err := c.do(ctx, http.MethodHead, "/", nil, nil); err != nil {
		return err
	}
	return nil
}

// SystemOne answers typed questions about a state with a decision model.
func (c *Client) SystemOne(ctx context.Context, req *SystemOneRequest) (*SystemOneResponse, error) {
	var resp SystemOneResponse
	if err := c.do(ctx, http.MethodPost, "/v1/systemone", req, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

// Embed generates embeddings from a model.
func (c *Client) Embed(ctx context.Context, req *EmbedRequest) (*EmbedResponse, error) {
	var resp EmbedResponse
	if err := c.do(ctx, http.MethodPost, "/api/embed", req, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

// Embeddings generates an embedding from a model.
func (c *Client) Embeddings(ctx context.Context, req *EmbeddingRequest) (*EmbeddingResponse, error) {
	var resp EmbeddingResponse
	if err := c.do(ctx, http.MethodPost, "/api/embeddings", req, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

// CreateBlob creates a blob from a file on the server. digest is the
// expected SHA256 digest of the file, and r represents the file.
func (c *Client) CreateBlob(ctx context.Context, digest string, r io.Reader) error {
	resp, err := c.request(ctx, http.MethodPost, fmt.Sprintf("/api/blobs/%s", digest), r, "application/json")
	if err != nil {
		return err
	}
	defer closeResponseOnCancel(ctx, resp)()
	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusCreated {
		return responseError(resp, false)
	}
	return drainAcknowledgement(resp)
}

type sizedBlobReader struct {
	io.Reader
	size int64
}

// CreateBlobWithSize sends the file length for disk admission and repair of a
// short existing blob. Use CreateBlob for streams of unknown length.
func (c *Client) CreateBlobWithSize(ctx context.Context, digest string, r io.Reader, size int64) error {
	if size < 0 || r == nil {
		return errors.New("invalid sized blob upload")
	}
	return c.CreateBlob(ctx, digest, sizedBlobReader{r, size})
}

// HeadBlob checks if a blob exists on the server. It returns false for a 404
// and an error for any unexpected response.
func (c *Client) HeadBlob(ctx context.Context, digest string) (bool, error) {
	return c.HeadBlobWithSize(ctx, digest, -1)
}

// HeadBlobWithSize also compares a known source size to the stored length.
// A negative size or an older server without Content-Length uses only the digest.
func (c *Client) HeadBlobWithSize(ctx context.Context, digest string, size int64) (bool, error) {
	resp, err := c.request(ctx, http.MethodHead, fmt.Sprintf("/api/blobs/%s", digest), nil, "application/json")
	if err != nil {
		return false, err
	}
	defer closeResponseOnCancel(ctx, resp)()
	if resp.StatusCode == http.StatusNotFound {
		return false, nil
	}
	if resp.StatusCode != http.StatusOK {
		return false, responseError(resp, false)
	}
	if _, err := io.Copy(io.Discard, resp.Body); err != nil {
		return false, err
	}
	length := resp.Header.Get("Content-Length")
	return size < 0 || length == "" || length == strconv.FormatInt(size, 10), nil
}

// Version returns the Ollama server version as a string.
func (c *Client) Version(ctx context.Context) (string, error) {
	var version struct {
		Version string `json:"version"`
	}

	if err := c.do(ctx, http.MethodGet, "/api/version", nil, &version); err != nil {
		return "", err
	}

	return version.Version, nil
}

// CloudStatusExperimental returns whether cloud features are disabled on the server.
func (c *Client) CloudStatusExperimental(ctx context.Context) (*StatusResponse, error) {
	var status StatusResponse
	if err := c.do(ctx, http.MethodGet, "/api/status", nil, &status); err != nil {
		return nil, err
	}

	return &status, nil
}

// WebSearchExperimental searches the web through the local server's
// experimental web search endpoint.
func (c *Client) WebSearchExperimental(ctx context.Context, req *WebSearchRequest) (*WebSearchResponse, error) {
	var resp WebSearchResponse
	if err := c.do(ctx, http.MethodPost, "/api/experimental/web_search", req, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

// WebFetchExperimental fetches web page content through the local server's
// experimental web fetch endpoint.
func (c *Client) WebFetchExperimental(ctx context.Context, req *WebFetchRequest) (*WebFetchResponse, error) {
	var resp WebFetchResponse
	if err := c.do(ctx, http.MethodPost, "/api/experimental/web_fetch", req, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}

// Signout will signout a client for a local ollama server.
func (c *Client) Signout(ctx context.Context) error {
	return c.do(ctx, http.MethodPost, "/api/signout", nil, nil)
}

// Disconnect will disconnect an ollama instance from ollama.com.
func (c *Client) Disconnect(ctx context.Context, encodedKey string) error {
	return c.do(ctx, http.MethodDelete, fmt.Sprintf("/api/user/keys/%s", encodedKey), nil, nil)
}

func (c *Client) Whoami(ctx context.Context) (*UserResponse, error) {
	var resp UserResponse
	if err := c.do(ctx, http.MethodPost, "/api/me", nil, &resp); err != nil {
		return nil, err
	}
	return &resp, nil
}
