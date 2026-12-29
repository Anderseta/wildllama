package transfer

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"crypto/md5"
	"crypto/sha256"
	"encoding"
	"errors"
	"fmt"
	"hash"
	"io"
	"log/slog"
	"maps"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/ollama/ollama/internal/streamio"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"

	"golang.org/x/sync/errgroup"
	"golang.org/x/sync/semaphore"
)

type uploader struct {
	client       *http.Client
	baseURL      string
	srcDir       string
	repository   string // Repository path for blob URLs (e.g., "library/model")
	tokenMu      sync.RWMutex
	token        string
	getToken     func(context.Context, AuthChallenge) (string, error)
	userAgent    string
	progress     *progressTracker
	logger       *slog.Logger
	allowPrivate bool
	// bodySem caps the number of simultaneous body-bearing transfers so a
	// modest home uplink isn't saturated. Always set by upload(); nil only
	// when tests build uploader directly (in which case holdBody is a no-op).
	bodySem   *semaphore.Weighted
	makeParts func(int64) []uploadPart // controls how blobs are split for chunked upload
}

var (
	errUploadReceipt        = errors.New("registry confirmed a different blob")
	errUploadSource         = errors.New("invalid local upload source")
	errUploadUnauthorized   = errors.New("upload returned status 401 (unauthorized)")
	errUploadTokenRefreshed = errors.New("retry part with renewed registry token")
)

// ErrUploadRejected indicates a definitive refusal by the model registry.
var ErrUploadRejected = errors.New("registry rejected upload")

// RegistryUploadRejection distinguishes permanent mutation failures from
// temporary errors. Replaying a mutation cannot fix a denied operation,
// malformed request or unsupported payload. Storage URLs may expire, so
// callers apply this only to the original registry. Preserve temporary
// rejections (e.g. 413 with Retry-After), rate limits and server errors.
func RegistryUploadRejection(resp *http.Response) error {
	if resp.Header.Get("Retry-After") == "" {
		switch resp.StatusCode {
		case http.StatusBadRequest, http.StatusForbidden, http.StatusMethodNotAllowed,
			http.StatusRequestEntityTooLarge, http.StatusUnsupportedMediaType, http.StatusUnprocessableEntity:
			return fmt.Errorf("%w: status %d (%s)", ErrUploadRejected, resp.StatusCode, http.StatusText(resp.StatusCode))
		}
	}
	return nil
}

func stopUploadRetry(err error) bool {
	return errors.Is(err, errUploadSource) || errors.Is(err, errUploadReceipt) ||
		errors.Is(err, errUploadUnauthorized) || errors.Is(err, ErrUploadRejected) ||
		errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)
}

type uploadReplyBody struct {
	io.Reader
	finish func()
}

func (r *uploadReplyBody) Close() error {
	r.finish()
	return nil
}

// The registry acknowledges writes in the status and headers. Drain small
// replies for connection reuse, but never spend an unbounded amount of time
// or bandwidth on an optional message. Start the deadline after the upload.
func (u *uploader) request(req *http.Request) (*http.Response, error) {
	resp, err := doSingleRequest(u.client, req)
	if err != nil || resp.Body == http.NoBody {
		return resp, err
	}
	ctx, cancel := context.WithTimeout(req.Context(), 5*time.Second)
	finish := streamio.CloseOnCancel(ctx, resp.Body)
	resp.Body = &uploadReplyBody{
		Reader: io.LimitReader(streamio.ContextReader{Ctx: ctx, R: resp.Body}, 4096),
		finish: func() { finish(); cancel() },
	}
	return resp, nil
}

// metadataRequest can replay a small request once after renewing a registry
// token. Close the rejected response first, including on single-connection
// transports. A storage service uses its own signed session URL.
func (u *uploader) metadataRequest(ctx context.Context, method, address string, headers http.Header, body []byte) (*http.Response, error) {
	base, err := url.Parse(u.baseURL)
	if err != nil {
		return nil, err
	}
	for attempt := 0; ; attempt++ {
		req, err := http.NewRequestWithContext(ctx, method, address, bytes.NewReader(body))
		if err != nil {
			return nil, err
		}
		maps.Copy(req.Header, headers)
		req.Header.Set("User-Agent", u.userAgent)
		local := sameOrigin(req.URL, base)
		var prev string
		if local {
			prev = u.authToken()
			if prev != "" {
				req.Header.Set("Authorization", "Bearer "+prev)
			}
		}
		resp, err := u.request(req)
		if err == nil && local && len(body) == 0 && (method == http.MethodPost || method == http.MethodPut) {
			if rejected := RegistryUploadRejection(resp); rejected != nil {
				resp.Body.Close()
				return nil, rejected
			}
		}
		if err != nil || resp.StatusCode != http.StatusUnauthorized {
			return resp, err
		}
		resp.Body.Close()
		if attempt > 0 || !local || u.getToken == nil {
			return nil, errUploadUnauthorized
		}
		if err := u.refreshToken(ctx, parseAuthChallenge(resp.Header.Get("WWW-Authenticate")), prev); err != nil {
			return nil, fmt.Errorf("%w: %w", errUploadUnauthorized, err)
		}
	}
}

// authToken returns the current bearer token. Safe to call concurrently with
// refreshToken.
func (u *uploader) authToken() string {
	u.tokenMu.RLock()
	defer u.tokenMu.RUnlock()
	return u.token
}

// refreshToken coalesces token fetches so concurrent 401s don't all hit the
// auth server. prev is the token the caller used in the request that got
// rejected: if the stored token has already moved past prev, another
// goroutine has refreshed and we just observe its result; otherwise the
// caller holds the lock and performs the fetch.
func (u *uploader) refreshToken(ctx context.Context, ch AuthChallenge, prev string) error {
	u.tokenMu.Lock()
	defer u.tokenMu.Unlock()
	if u.token != prev {
		return nil
	}
	if u.getToken == nil {
		return errors.New("no token refresh callback")
	}
	t, err := u.getToken(ctx, ch)
	if err != nil {
		return err
	}
	u.token = t
	return nil
}

// holdBody acquires a body-transfer slot. The returned release must be called
// exactly once after the body-bearing request completes (defer is fine).
func (u *uploader) holdBody(ctx context.Context) (func(), error) {
	if u.bodySem == nil {
		return func() {}, nil
	}
	if err := u.bodySem.Acquire(ctx, 1); err != nil {
		return nil, err
	}
	return func() { u.bodySem.Release(1) }, nil
}

func upload(ctx context.Context, opts UploadOptions, totalSize int64) error {
	if len(opts.Blobs) == 0 && len(opts.Manifest) == 0 {
		return nil
	}
	if len(opts.Manifest) > 0 {
		if opts.Repository == "" || opts.ManifestRef == "" {
			return errors.New("manifest push requires a repository and reference")
		}
		if opts.ManifestMediaType == "" {
			return errors.New("manifest push requires a manifest media type")
		}
	}

	client := opts.Client
	if client == nil {
		client = checkedClient(opts.BaseURL, opts.AllowPrivateHosts)
		defer client.CloseIdleConnections()
	}
	u := &uploader{
		client:       client,
		baseURL:      opts.BaseURL,
		srcDir:       opts.SrcDir,
		repository:   cmp.Or(opts.Repository, "library/_"),
		token:        opts.Token,
		getToken:     opts.GetToken,
		userAgent:    cmp.Or(opts.UserAgent, defaultUserAgent),
		logger:       opts.Logger,
		allowPrivate: opts.AllowPrivateHosts,
	}
	// 0 or negative serializes; never unbounded.
	u.bodySem = semaphore.NewWeighted(int64(max(1, opts.BodyConcurrency)))

	if len(opts.Blobs) > 0 {
		// Discover which blobs the server already has so we can skip uploading
		needsUpload := make([]bool, len(opts.Blobs))
		g, gctx := errgroup.WithContext(ctx)
		g.SetLimit(128)
		for i, blob := range opts.Blobs {
			if gctx.Err() != nil {
				break
			}
			g.Go(func() error {
				exists, err := u.exists(gctx, blob)
				if err != nil {
					return err
				}
				if !exists {
					needsUpload[i] = true
				} else if u.logger != nil {
					u.logger.Debug("blob exists", "digest", blob.Digest)
				}
				return nil
			})
		}
		if err := g.Wait(); err != nil {
			return err
		}
		if err := ctx.Err(); err != nil {
			return err
		}

		// Filter to only blobs that need uploading, but track total across all blobs
		toUpload := opts.Blobs[:0]
		var alreadyExists int64
		for i, blob := range opts.Blobs {
			if needsUpload[i] {
				toUpload = append(toUpload, blob)
			} else {
				alreadyExists += blob.Size
			}
		}

		// Progress includes all blobs — already-existing ones start as completed
		u.progress = newProgressTracker(totalSize, opts.Progress)
		u.progress.add(alreadyExists)
		if err := ctx.Err(); err != nil {
			return err
		}

		logutil.Trace("upload plan", "total_blobs", len(opts.Blobs), "need_upload", len(toUpload), "already_exist", len(opts.Blobs)-len(toUpload), "total_bytes", totalSize, "existing_bytes", alreadyExists)

		if len(toUpload) == 0 {
			if u.logger != nil {
				u.logger.Debug("all blobs exist, nothing to upload")
			}
		} else {
			// Upload the blobs the server doesn't already have. Concurrency
			// caps blob-level parallelism.
			concurrency := max(1, cmp.Or(opts.Concurrency, DefaultUploadConcurrency))

			start := time.Now()
			g, gctx := errgroup.WithContext(ctx)
			g.SetLimit(concurrency)
			for _, blob := range toUpload {
				if gctx.Err() != nil {
					break
				}
				g.Go(func() error {
					return u.upload(gctx, blob)
				})
			}
			err := g.Wait()
			elapsed := time.Since(start)
			done := u.progress.completed.Load() - alreadyExists
			mbps := float64(done) / 1e6 / max(0.001, elapsed.Seconds())
			slog.Debug("upload summary",
				"blobs", len(toUpload),
				"bytes", done,
				"duration", elapsed.Round(time.Millisecond),
				"mb_per_sec", fmt.Sprintf("%.1f", mbps),
				"max_transfers", max(1, opts.BodyConcurrency),
			)
			if err != nil {
				return err
			}
			if err := ctx.Err(); err != nil {
				return err
			}
		}
	}

	if len(opts.Manifest) > 0 {
		logutil.Trace("pushing manifest", "repo", opts.Repository, "ref", opts.ManifestRef, "size", len(opts.Manifest))
		if err := u.pushManifest(ctx, opts.Repository, opts.ManifestRef, opts.Manifest, opts.ManifestMediaType); err != nil {
			logutil.Trace("manifest push failed", "error", err)
			return err
		}
		logutil.Trace("manifest push succeeded", "repo", opts.Repository, "ref", opts.ManifestRef)
	}
	return nil
}

func (u *uploader) upload(ctx context.Context, blob Blob) error {
	var lastErr error
	var n int64

	for attempt := range maxRetries {
		if attempt > 0 {
			// Longer backoff for uploads — server-side rate limiting and
			// upload-session bookkeeping need real breathing room.
			// attempt 1: up to 2s, attempt 2: up to 4s, attempt 3: up to 8s, etc.
			if err := backoff(ctx, attempt, 2*time.Second<<uint(attempt-1)); err != nil {
				return err
			}
		}

		var err error
		n, err = u.uploadOnce(ctx, blob)
		if err == nil {
			logutil.Trace("blob upload complete", "digest", blob.Digest, "bytes", n, "attempt", attempt+1)
			return nil
		}

		if n != 0 {
			u.progress.add(-n)
		}
		if stopUploadRetry(err) {
			logutil.Trace("blob upload stopped", "digest", blob.Digest, "error", err)
			return err
		}

		logutil.Trace("blob upload failed, retrying", "digest", blob.Digest, "attempt", attempt+1, "bytes", n, "error", err)
		lastErr = err
	}
	return fmt.Errorf("%w: %w", errMaxRetriesExceeded, lastErr)
}

func (u *uploader) uploadOnce(ctx context.Context, blob Blob) (int64, error) {
	if u.logger != nil {
		u.logger.Debug("uploading blob", "digest", blob.Digest, "size", blob.Size)
	}

	ep, err := u.initUpload(ctx, blob)
	if err != nil {
		return 0, err
	}
	if ep.sessionURL == "" {
		// Server matched ?digest= against existing storage; nothing to
		// upload. Credit the full size to progress so a retry-after-failure
		// (where the prior attempt streamed bytes that were rolled back)
		// still finishes at 100%.
		u.progress.add(blob.Size)
		return blob.Size, nil
	}

	f, err := os.Open(filepath.Join(u.srcDir, digestToPath(blob.Digest)))
	if err != nil {
		return 0, fmt.Errorf("%w: %w", errUploadSource, err)
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return 0, fmt.Errorf("%w: %w", errUploadSource, err)
	}
	if !info.Mode().IsRegular() || info.Size() != blob.Size {
		return 0, fmt.Errorf("%w: expected a regular file of size %d for %s, got %d", errUploadSource, blob.Size, blob.Digest, info.Size())
	}

	if ep.directUploadURL != "" {
		// Body goes straight to the URL the server returned; the server
		// only sees a tiny commit roundtrip.
		return u.putDirect(ctx, ep, f, blob)
	}

	// Body goes to the server in parts via PATCH, followed by a finalize PUT.
	return u.putChunked(ctx, ep.sessionURL, f, blob)
}

// Check exactly the bytes sent, even when a registry does not return a
// digest. A damaged local tensor must not advance to the commit request.
func verifyUploadDigest(blob Blob, h hash.Hash) error {
	if got := fmt.Sprintf("sha256:%x", h.Sum(nil)); !manifest.SameDigest(got, blob.Digest) {
		return fmt.Errorf("%w: digest mismatch, expected %s, got %s", errUploadSource, blob.Digest, got)
	}
	return nil
}

// ValidateBlobLookup requires a full object before a HEAD response can be used
// to choose a resume length or skip an upload.
func ValidateBlobLookup(resp *http.Response, digest string, size int64) error {
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("unexpected blob lookup response: %s", resp.Status)
	}
	if len(resp.Header.Values("Content-Range")) != 0 {
		return fmt.Errorf("%w: unexpected Content-Range on a full blob lookup", errUploadReceipt)
	}
	return ValidateBlobReceipt(resp, digest, size)
}

// ValidatePartReceipt checks the optional cumulative range returned after
// a registry PATCH. A disagreeing offset cannot safely be replayed or committed.
func ValidatePartReceipt(resp *http.Response, end int64) error {
	if resp.StatusCode == http.StatusPartialContent {
		return fmt.Errorf("%w: partial response to upload", errUploadReceipt)
	}
	if ranges := resp.Header.Values("Range"); len(ranges) > 0 {
		want := fmt.Sprintf("0-%d", end)
		if len(ranges) != 1 || strings.TrimPrefix(ranges[0], "bytes=") != want {
			return fmt.Errorf("%w: acknowledged range %q, expected %s", errUploadReceipt, ranges, want)
		}
	}
	return nil
}

// ValidateBlobReceipt checks optional registry metadata for both upload paths.
// Only a HEAD response describes the size of the blob in Content-Length.
func ValidateBlobReceipt(resp *http.Response, digest string, lookupSize int64) error {
	// A proxy can append a second field. A matching first value alone
	// cannot confirm the blob if the rest of the receipt contradicts it.
	for _, got := range resp.Header.Values("Docker-Content-Digest") {
		if !manifest.SameDigest(got, digest) {
			return fmt.Errorf("%w: got %q, expected %q", errUploadReceipt, got, digest)
		}
	}
	if lookupSize > 0 && resp.ContentLength >= 0 && resp.ContentLength != lookupSize {
		return fmt.Errorf("%w: got %d bytes, expected %d", errUploadReceipt, resp.ContentLength, lookupSize)
	}
	return nil
}

func (u *uploader) exists(ctx context.Context, blob Blob) (bool, error) {
	address := fmt.Sprintf("%s/v2/%s/blobs/%s", u.baseURL, u.repository, blob.Digest)
	resp, err := u.metadataRequest(ctx, http.MethodHead, address, nil, nil)
	if err != nil {
		return false, err
	}
	resp.Body.Close()

	switch resp.StatusCode {
	case http.StatusOK:
		if err := ValidateBlobLookup(resp, blob.Digest, blob.Size); err != nil {
			return false, err
		}
		return true, nil
	case http.StatusNotFound, http.StatusMethodNotAllowed, http.StatusNotImplemented:
		return false, nil // Some registries support uploads but not HEAD.
	default:
		return false, fmt.Errorf("check blob %s: status %d", blob.Digest, resp.StatusCode)
	}
}

const maxInitRetries = 12

// uploadEndpoint describes where a blob's body should be uploaded after init.
//
// A zero-valued endpoint (sessionURL == "") means the server already has the
// blob and the caller should skip upload.
//
// When sessionURL is set but directUploadURL is empty, the body goes to the
// server in parts via PATCH, then commits with a finalize PUT.
//
// When directUploadURL is set, the body is PUT directly to that URL with any
// signedHeaders the server provided echoed back as request headers. A
// bodyless commit PUT to sessionURL?digest=... then records the blob.
type uploadEndpoint struct {
	sessionURL      string
	directUploadURL string
	signedHeaders   http.Header // headers the server provided that the client must echo on the direct PUT
}

// initUpload announces the upload to the server and discovers which flow to
// use. The server may return a direct-upload URL alongside the session URL;
// the caller branches on whether one came back.
func (u *uploader) initUpload(ctx context.Context, blob Blob) (uploadEndpoint, error) {
	endpoint, err := url.Parse(fmt.Sprintf("%s/v2/%s/blobs/uploads/", u.baseURL, u.repository))
	if err != nil {
		return uploadEndpoint{}, err
	}
	q := endpoint.Query()
	q.Set("digest", blob.Digest)
	if blob.From != "" {
		// Layer sources can include a registry and tag. Mounts use just
		// the source repository, as in the server's multipart uploader.
		if source := model.ParseName(blob.From); source.IsFullyQualified() {
			q.Set("mount", blob.Digest)
			q.Set("from", source.DisplayNamespaceModel())
		}
	}
	endpoint.RawQuery = q.Encode()
	headers := make(http.Header)
	headers.Set("X-Redirect-Uploads", "2")
	headers.Set("X-Content-Length", fmt.Sprint(blob.Size))

	var lastErr error
	for attempt := range maxInitRetries {
		if attempt > 0 {
			if err := backoff(ctx, attempt, min(5*time.Second<<uint(attempt-1), 30*time.Second)); err != nil {
				return uploadEndpoint{}, err
			}
			logutil.Trace("retrying init upload", "digest", blob.Digest, "attempt", attempt+1, "error", lastErr)
		}

		resp, err := u.metadataRequest(ctx, http.MethodPost, endpoint.String(), headers, nil)
		if err != nil {
			if errors.Is(err, errUploadUnauthorized) || errors.Is(err, ErrUploadRejected) {
				return uploadEndpoint{}, err
			}
			lastErr = err
			continue
		}
		io.Copy(io.Discard, resp.Body)
		resp.Body.Close()

		if resp.StatusCode == http.StatusCreated {
			if err := ValidateBlobReceipt(resp, blob.Digest, 0); err != nil {
				return uploadEndpoint{}, err
			}
			// Server matched our ?digest= against existing storage —
			// nothing to upload.
			return uploadEndpoint{}, nil
		}

		if resp.StatusCode != http.StatusAccepted {
			lastErr = fmt.Errorf("init upload: status %d", resp.StatusCode)
			continue
		}

		loc := resp.Header.Get("Docker-Upload-Location")
		if loc == "" {
			loc = resp.Header.Get("Location")
		}
		if loc == "" {
			lastErr = fmt.Errorf("no upload location (server returned 202 without Location header)")
			continue
		}

		sessionURL, err := endpoint.Parse(loc)
		if err != nil {
			return uploadEndpoint{}, fmt.Errorf("invalid upload location: %w", err)
		}
		base, _ := url.Parse(u.baseURL)
		if err := ValidateRedirectScheme(sessionURL, u.baseURL); err != nil {
			return uploadEndpoint{}, err
		}
		if base != nil && sessionURL.Host != base.Host {
			if err := ValidateRedirectTarget(ctx, sessionURL, u.baseURL, u.allowPrivate); err != nil {
				return uploadEndpoint{}, err
			}
		}

		ep := uploadEndpoint{sessionURL: sessionURL.String()}

		// Opt-in direct-upload path: enabled only when the server returns an
		// upload URL. Any X-Signed-Header-<name> response headers must be
		// echoed back on the direct PUT under <name> — the client doesn't
		// need to know which headers, just to forward whatever was signed.
		if directURL := resp.Header.Get("X-Direct-Upload-URL"); directURL != "" {
			// Validate it parses and is absolute, but keep the original
			// string. url.Parse + String() round-trips with normalization
			// (percent-encoding case, query ordering) which can change the
			// canonical form a signed URL was computed over.
			if d, err := url.Parse(directURL); err == nil && d.IsAbs() {
				if err := ValidateRedirectTarget(ctx, d, u.baseURL, u.allowPrivate); err != nil {
					return uploadEndpoint{}, err
				}
				ep.directUploadURL = directURL
				ep.signedHeaders = make(http.Header)
				const signedPrefix = "X-Signed-Header-"
				for k, vs := range resp.Header {
					name, ok := strings.CutPrefix(k, signedPrefix)
					if !ok {
						continue
					}
					for _, v := range vs {
						ep.signedHeaders.Add(name, v)
					}
				}
			}
		}
		return ep, nil
	}
	return uploadEndpoint{}, lastErr
}

// putDirect PUTs the blob body to the URL the server returned, echoing any
// signed headers it provided. The follow-up commit PUT records the blob on
// the server side with no body.
func (u *uploader) putDirect(ctx context.Context, ep uploadEndpoint, f *os.File, blob Blob) (int64, error) {
	pr, err := u.streamPutBody(ctx, ep, f, blob)
	if err != nil {
		return pr.bytes(), err
	}
	// Body slot is released; commit is bookkeeping (no body) and shouldn't
	// hold the cap from other body uploads.
	if err := u.commit(ctx, ep.sessionURL, blob.Digest); err != nil {
		return pr.bytes(), err
	}
	return pr.bytes(), nil
}

// streamPutBody PUTs the blob body to the server-supplied URL, holding a
// body-transfer slot only for the duration of the body PUT (not the
// follow-up commit). Returns the progressReader so the caller can report
// pr.n on commit failure.
func (u *uploader) streamPutBody(ctx context.Context, ep uploadEndpoint, f *os.File, blob Blob) (*progressReader, error) {
	release, err := u.holdBody(ctx)
	if err != nil {
		return &progressReader{}, err
	}
	defer release()

	br := bufio.NewReaderSize(io.NewSectionReader(f, 0, blob.Size), 256*1024)
	digest := sha256.New()
	pr := &progressReader{reader: io.TeeReader(br, digest), tracker: u.progress}

	body := NewUploadBody(pr)
	req, err := http.NewRequestWithContext(ctx, http.MethodPut, ep.directUploadURL, body)
	if err != nil {
		return pr, err
	}
	req.ContentLength = blob.Size
	req.Header.Set("Content-Type", "application/octet-stream")
	req.Header.Set("User-Agent", u.userAgent)
	// Echo signed headers — overwrite any defaults we set above so the
	// signed value wins. Appending would leave duplicates that change the
	// signature canonical form and the upload would be rejected.
	maps.Copy(req.Header, ep.signedHeaders)
	// No Authorization — the direct-upload URL carries its own credential.

	resp, err := u.sendUploadBody(req)
	if err != nil {
		return pr, fmt.Errorf("direct put: %w", err)
	}
	defer func() { io.Copy(io.Discard, resp.Body); resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusCreated {
		body, _ := streamio.ReadPrefix(resp.Body, 512)
		return pr, fmt.Errorf("direct put: status %d: %s", resp.StatusCode, body)
	}
	if pr.bytes() != blob.Size {
		return pr, fmt.Errorf("incomplete direct upload: sent %d of %d bytes", pr.bytes(), blob.Size)
	}
	return pr, verifyUploadDigest(blob, digest)
}

// commit sends a bodyless PUT to the session URL with ?digest= so the server
// records a blob whose body was uploaded out-of-band.
func (u *uploader) commit(ctx context.Context, sessionURL, digest string) error {
	finalURL, err := url.Parse(sessionURL)
	if err != nil {
		return fmt.Errorf("parse session URL: %w", err)
	}
	q := finalURL.Query()
	q.Set("digest", digest)
	finalURL.RawQuery = q.Encode()

	return u.bodylessRegistryPUT(ctx, finalURL.String(), "commit", digest)
}

// bodylessRegistryPUT sends a zero-body PUT to a registry URL, retrying with
// backoff on transport/server errors and once on auth challenge. op is used
// as the error prefix.
func (u *uploader) bodylessRegistryPUT(ctx context.Context, url, op, digest string) error {
	headers := make(http.Header)
	headers.Set("Content-Type", "application/octet-stream")
	var lastErr error
	for try := range maxRetries {
		if try > 0 {
			if err := backoff(ctx, try, 2*time.Second<<uint(try-1)); err != nil {
				return err
			}
		}

		resp, err := u.metadataRequest(ctx, http.MethodPut, url, headers, nil)
		if err != nil {
			if errors.Is(err, errUploadUnauthorized) || errors.Is(err, ErrUploadRejected) {
				return err
			}
			lastErr = err
			continue
		}

		switch {
		case resp.StatusCode == http.StatusCreated || resp.StatusCode == http.StatusOK:
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
			return ValidateBlobReceipt(resp, digest, 0)
		default:
			// Capture body for the error message before closing.
			body, _ := streamio.ReadPrefix(resp.Body, 512)
			resp.Body.Close()
			lastErr = fmt.Errorf("%s: status %d: %s", op, resp.StatusCode, body)
		}
	}
	return fmt.Errorf("%w: %w", errMaxRetriesExceeded, lastErr)
}

// putChunked is the fallback used when the server doesn't return a
// direct-upload URL. It splits the blob into parts and sends each via
// PATCH with a Content-Range, following any redirect on the response,
// then finalizes with a composite-MD5 etag PUT.
//
// On failure the function rolls back any progress it accumulated for this
// blob and returns 0 bytes written, so the outer per-blob retry can start
// from a clean state.
func (u *uploader) putChunked(ctx context.Context, uploadURL string, f *os.File, blob Blob) (int64, error) {
	if uploadURL == "" {
		return 0, nil
	}

	splitParts := computeParts
	if u.makeParts != nil {
		splitParts = u.makeParts
	}
	parts := splitParts(blob.Size)

	current, err := url.Parse(uploadURL)
	if err != nil {
		return 0, fmt.Errorf("parse upload URL: %w", err)
	}

	composite := md5.New()
	digest := sha256.New()
	var written int64

	for i := range parts {
		part := &parts[i]
		if i > 0 {
			part.prefix, err = digest.(encoding.BinaryMarshaler).MarshalBinary()
			if err != nil {
				u.progress.add(-written)
				return 0, err
			}
		}
		next, partHash, err := u.uploadOnePartWithRetry(ctx, current, part, f)
		if err != nil {
			u.progress.add(-written)
			return 0, err
		}
		composite.Write(partHash)
		digest = part.digest
		written += part.size
		if next != nil {
			current = next
		}
	}

	if err := verifyUploadDigest(blob, digest); err != nil {
		u.progress.add(-written)
		return 0, err
	}
	q := current.Query()
	q.Set("digest", blob.Digest)
	q.Set("etag", fmt.Sprintf("%x-%d", composite.Sum(nil), len(parts)))
	current.RawQuery = q.Encode()
	if err := u.bodylessRegistryPUT(ctx, current.String(), "finalize", blob.Digest); err != nil {
		u.progress.add(-written)
		return 0, err
	}
	return written, nil
}

// uploadOnePartWithRetry sends a single part with up to maxPartRetries
// attempts; rolls back per-attempt progress on transient failures so the
// progress tracker stays consistent.
func (u *uploader) uploadOnePartWithRetry(ctx context.Context, sessionURL *url.URL, part *uploadPart, f *os.File) (*url.URL, []byte, error) {
	const maxPartRetries = 3
	var lastErr error
	authRefreshed := false
	for try := range maxPartRetries {
		if try > 0 {
			if err := backoff(ctx, try, 2*time.Second<<uint(try-1)); err != nil {
				return nil, nil, err
			}
		}
		next, partHash, n, err := u.uploadOnePart(ctx, sessionURL, part, f, !authRefreshed)
		if err == nil {
			return next, partHash, nil
		}
		// Roll back this attempt's progress so retries don't double-count.
		u.progress.add(-n)
		if errors.Is(err, errUploadTokenRefreshed) {
			authRefreshed = true
		}
		if stopUploadRetry(err) {
			return nil, nil, err
		}
		lastErr = err
	}
	return nil, nil, fmt.Errorf("part %d: %w", part.n, lastErr)
}

// uploadOnePart sends one PATCH for a single part and returns the next
// session URL, the part's MD5 sum, the bytes written, and any error. If the
// server replies 307, the body is re-uploaded to the redirect URL via a
// follow-up PUT; the next session URL still comes from the 307 response.
func (u *uploader) uploadOnePart(ctx context.Context, sessionURL *url.URL, part *uploadPart, f *os.File, allowRefresh bool) (*url.URL, []byte, int64, error) {
	// Hold the body slot across both the PATCH and any subsequent CDN PUT —
	// both transfer body bytes and shouldn't double-count against the cap.
	release, err := u.holdBody(ctx)
	if err != nil {
		return nil, nil, 0, err
	}
	defer release()

	sr := io.NewSectionReader(f, part.offset, part.size)
	br := bufio.NewReaderSize(sr, 256*1024)
	partHash := md5.New()
	pr := &progressReader{reader: br, tracker: u.progress}
	body, err := part.body(pr, partHash)
	if err != nil {
		return nil, nil, 0, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPatch, sessionURL.String(), body)
	if err != nil {
		return nil, nil, 0, err
	}
	req.ContentLength = part.size
	req.Header.Set("Content-Type", "application/octet-stream")
	req.Header.Set("Content-Range", fmt.Sprintf("%d-%d", part.offset, part.offset+part.size-1))
	req.Header.Set("X-Redirect-Uploads", "1")
	req.Header.Set("User-Agent", u.userAgent)
	base, _ := url.Parse(u.baseURL)
	registry := sameOrigin(sessionURL, base)
	var prev string
	if registry {
		prev = u.authToken()
		if prev != "" {
			req.Header.Set("Authorization", "Bearer "+prev)
		}
	}

	resp, err := u.sendUploadBody(req)
	if err != nil {
		return nil, nil, pr.bytes(), fmt.Errorf("patch part %d: %w", part.n, err)
	}
	defer resp.Body.Close()

	if registry {
		if rejected := RegistryUploadRejection(resp); rejected != nil {
			return nil, nil, pr.bytes(), fmt.Errorf("patch part %d: %w", part.n, rejected)
		}
	}

	// The server may return either an absolute or a relative URL in
	// Location / Docker-Upload-Location; resolve relative ones against the
	// request URL.
	// A plain redirect specifies a storage URL only. Keep the current
	// registry session for the next part and final commit.
	redirect := resp.StatusCode == http.StatusTemporaryRedirect || resp.StatusCode == http.StatusPermanentRedirect
	loc := resp.Header.Get("Docker-Upload-Location")
	if loc == "" && !redirect {
		loc = resp.Header.Get("Location")
	}
	var next *url.URL
	if loc != "" {
		var parseErr error
		next, parseErr = url.Parse(loc)
		if parseErr != nil {
			return nil, nil, pr.bytes(), fmt.Errorf("patch part %d: invalid next URL: %w", part.n, parseErr)
		}
		if next != nil && !next.IsAbs() {
			next = sessionURL.ResolveReference(next)
		}
		if err := ValidateRedirectScheme(next, u.baseURL); err != nil {
			return nil, nil, pr.bytes(), err
		}
		if !sameOrigin(next, base) {
			if err := ValidateRedirectTarget(ctx, next, u.baseURL, u.allowPrivate); err != nil {
				return nil, nil, pr.bytes(), err
			}
		}
	}

	switch {
	case redirect:
		resp.Body.Close() // release the connection before issuing a nested PUT
		redirectURL, _ := resp.Location()
		if redirectURL == nil {
			return nil, nil, pr.bytes(), fmt.Errorf("patch part %d: %d without Location", part.n, resp.StatusCode)
		}
		if err := ValidateRedirectTarget(ctx, redirectURL, u.baseURL, u.allowPrivate); err != nil {
			return nil, nil, pr.bytes(), err
		}
		// The PATCH attempt's progress is wasted — we re-upload to CDN.
		u.progress.add(-pr.bytes())
		cdnSum, cdnN, err := u.putPartToCDN(ctx, redirectURL, part, f)
		if err != nil {
			return nil, nil, cdnN, err
		}
		return next, cdnSum, cdnN, nil

	case resp.StatusCode == http.StatusUnauthorized:
		resp.Body.Close() // token renewal may use the same host and transport
		if !registry || !allowRefresh || u.getToken == nil {
			return nil, nil, pr.bytes(), errUploadUnauthorized
		}
		ch := parseAuthChallenge(resp.Header.Get("WWW-Authenticate"))
		if err := u.refreshToken(ctx, ch, prev); err != nil {
			return nil, nil, pr.bytes(), fmt.Errorf("%w: %w", errUploadUnauthorized, err)
		}
		return nil, nil, pr.bytes(), errUploadTokenRefreshed

	case resp.StatusCode < 200 || resp.StatusCode >= 300:
		body, _ := streamio.ReadPrefix(resp.Body, 512)
		return nil, nil, pr.bytes(), fmt.Errorf("patch part %d: status %d: %s", part.n, resp.StatusCode, body)
	}

	if err := ValidatePartReceipt(resp, part.offset+part.size-1); err != nil {
		return nil, nil, pr.bytes(), fmt.Errorf("part %d: %w", part.n, err)
	}
	if next == nil {
		return nil, nil, pr.bytes(), fmt.Errorf("patch part %d: no next URL in response", part.n)
	}
	if pr.bytes() != part.size {
		return nil, nil, pr.bytes(), fmt.Errorf("incomplete part %d: sent %d of %d bytes", part.n, pr.bytes(), part.size)
	}
	return next, partHash.Sum(nil), pr.bytes(), nil
}

// A body redirect needs a fresh reader and checksum. In particular, never
// let the HTTP client convert a write into a GET and count it as stored.
func (u *uploader) sendUploadBody(req *http.Request) (*http.Response, error) {
	defer req.Body.Close()
	return u.request(req)
}

// putPartToCDN re-uploads a part's data to a CDN redirect URL via PUT.
// Returns the md5 sum of bytes actually streamed to the CDN, the byte count,
// and any error. The hash is fed inline so the composite etag we eventually
// send to the registry reflects what the storage backend stored, not what the
// client tried to PATCH.
func (u *uploader) putPartToCDN(ctx context.Context, cdnURL *url.URL, part *uploadPart, f *os.File) ([]byte, int64, error) {
	br := bufio.NewReaderSize(nil, 256*1024)
	partHash := md5.New()
	var resp *http.Response
	var pr *progressReader
	for redirects := 0; ; redirects++ {
		br.Reset(io.NewSectionReader(f, part.offset, part.size))
		pr = &progressReader{reader: br, tracker: u.progress}
		partHash.Reset()
		body, err := part.body(pr, partHash)
		if err != nil {
			return nil, 0, err
		}
		req, err := http.NewRequestWithContext(ctx, http.MethodPut, cdnURL.String(), body)
		if err != nil {
			return nil, 0, err
		}
		req.ContentLength = part.size
		req.Header.Set("Content-Type", "application/octet-stream")
		req.Header.Set("User-Agent", u.userAgent)
		// The storage URL carries its own credential.
		resp, err = u.sendUploadBody(req)
		if err != nil {
			return nil, pr.bytes(), fmt.Errorf("cdn put part %d: %w", part.n, err)
		}
		if resp.StatusCode != http.StatusTemporaryRedirect && resp.StatusCode != http.StatusPermanentRedirect {
			break
		}
		resp.Body.Close()
		if redirects >= 10 {
			return nil, pr.bytes(), fmt.Errorf("cdn put part %d: too many redirects", part.n)
		}
		next, err := resp.Location()
		if err != nil {
			return nil, pr.bytes(), err
		}
		if err := ValidateRedirectScheme(next, cdnURL.String()); err != nil {
			return nil, pr.bytes(), err
		}
		if err := ValidateRedirectTarget(ctx, next, u.baseURL, u.allowPrivate); err != nil {
			return nil, pr.bytes(), err
		}
		u.progress.add(-pr.bytes())
		cdnURL = next
	}
	defer func() { io.Copy(io.Discard, resp.Body); resp.Body.Close() }()

	if resp.StatusCode != http.StatusCreated && resp.StatusCode != http.StatusAccepted && resp.StatusCode != http.StatusOK {
		body, _ := streamio.ReadPrefix(resp.Body, 512)
		return nil, pr.bytes(), fmt.Errorf("cdn put part %d: status %d: %s", part.n, resp.StatusCode, body)
	}
	if pr.bytes() != part.size {
		return nil, pr.bytes(), fmt.Errorf("incomplete CDN part %d: sent %d of %d bytes", part.n, pr.bytes(), part.size)
	}
	return partHash.Sum(nil), pr.bytes(), nil
}

// Chunked-upload sizing — when computeParts splits a blob into parts for the
// multipart fallback, parts are sized in [minUploadPartSize, maxUploadPartSize]
// with a target count of numUploadParts. Smaller blobs end up as a single
// sub-minimum part.
const (
	numUploadParts          = 16
	minUploadPartSize int64 = 100 << 20  // 100 MB
	maxUploadPartSize int64 = 1000 << 20 // ~1 GB
)

// uploadPart represents a chunk of a blob for the multipart fallback.
type uploadPart struct {
	n      int
	offset int64
	size   int64
	prefix []byte
	digest hash.Hash
}

// Each PATCH or redirected PUT starts with the SHA-256 state of the
// accepted prefix. Retried bytes never enter the final digest twice.
func (part *uploadPart) body(src io.Reader, partHash hash.Hash) (io.ReadCloser, error) {
	part.digest = sha256.New()
	if part.prefix != nil {
		if err := part.digest.(encoding.BinaryUnmarshaler).UnmarshalBinary(part.prefix); err != nil {
			return nil, err
		}
	}
	return NewUploadBody(io.TeeReader(src, io.MultiWriter(partHash, part.digest))), nil
}

// computeParts divides a blob into upload parts using default limits.
func computeParts(totalSize int64) []uploadPart {
	return computePartsWithLimits(totalSize, numUploadParts, minUploadPartSize, maxUploadPartSize)
}

// computePartsWithLimits divides a blob into upload parts with configurable limits.
func computePartsWithLimits(totalSize int64, nParts int, minPart, maxPart int64) []uploadPart {
	partSize := totalSize / int64(nParts)
	partSize = max(partSize, minPart)
	partSize = min(partSize, maxPart)

	var parts []uploadPart
	var offset int64
	for offset < totalSize {
		size := partSize
		if offset+size > totalSize {
			size = totalSize - offset
		}
		parts = append(parts, uploadPart{n: len(parts), offset: offset, size: size})
		offset += size
	}
	return parts
}

func (u *uploader) pushManifest(ctx context.Context, repo, ref string, manifest []byte, mediaType string) error {
	address := fmt.Sprintf("%s/v2/%s/manifests/%s", u.baseURL, repo, ref)
	headers := make(http.Header)
	headers.Set("Content-Type", mediaType)
	resp, err := u.metadataRequest(ctx, http.MethodPut, address, headers, manifest)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusCreated && resp.StatusCode != http.StatusOK {
		body, _ := streamio.ReadPrefix(resp.Body, 512)
		return fmt.Errorf("status %d: %s", resp.StatusCode, body)
	}
	return ValidateManifestReceipt(resp, manifest)
}

// ValidateManifestReceipt checks the optional registry digest against the
// exact bytes sent to the manifest endpoint, including any JSON whitespace.
func ValidateManifestReceipt(resp *http.Response, data []byte) error {
	if len(resp.Header.Values("Docker-Content-Digest")) == 0 {
		return nil
	}
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256(data))
	if err := ValidateBlobReceipt(resp, digest, 0); err != nil {
		return fmt.Errorf("manifest publication not confirmed: %w", err)
	}
	return nil
}

// NewUploadBody wraps a local file reader. Close it when Do returns, even
// though net/http also closes request bodies. A transport may return before
// its final body read finishes. Finalizing the checksum or rolling back
// progress must wait for that read and prevent any later reads.
func NewUploadBody(src io.Reader) io.ReadCloser { return &uploadBody{src: src} }

type uploadBody struct {
	mu  sync.Mutex
	src io.Reader
}

func (b *uploadBody) Read(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.src == nil {
		return 0, io.ErrClosedPipe
	}
	return b.src.Read(p)
}

func (b *uploadBody) Close() error {
	b.mu.Lock()
	b.src = nil
	b.mu.Unlock()
	return nil
}

// progressReader counts bytes streamed through Read.
type progressReader struct {
	reader  io.Reader
	tracker *progressTracker
	n       atomic.Int64
}

func (r *progressReader) Read(p []byte) (int, error) {
	n, err := r.reader.Read(p)
	if n > 0 {
		r.n.Add(int64(n))
		r.tracker.add(int64(n))
	}
	return n, err
}

func (r *progressReader) bytes() int64 {
	return r.n.Load()
}
