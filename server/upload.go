package server

import (
	"context"
	"crypto/md5"
	"errors"
	"fmt"
	"hash"
	"io"
	"log/slog"
	"math"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/sync/errgroup"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/internal/streamio"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/transfer"
	"github.com/ollama/ollama/types/model"
)

var blobUploadManager sync.Map

var errUploadSession = errors.New("invalid upload session")

type blobUpload struct {
	manifest.Layer

	Total     int64
	Completed atomic.Int64

	Parts []blobUploadPart

	registryURL *url.URL
	nextURL     chan *url.URL

	context.CancelFunc

	file       *os.File
	sourceInfo os.FileInfo

	context     context.Context
	done        chan struct{}
	ready       chan struct{}
	mounted     bool
	err         error // published by closing done
	references  atomic.Int32
	referenceMu sync.Mutex
}

const (
	numUploadParts          = 16
	minUploadPartSize int64 = 100 * format.MegaByte
	maxUploadPartSize int64 = 1000 * format.MegaByte
)

func (b *blobUpload) Prepare(ctx context.Context, requestURL *url.URL, opts *registryOptions) error {
	p, err := manifest.BlobsPath(b.Digest)
	if err != nil {
		return err
	}
	source, err := os.Open(p)
	if err != nil {
		return err
	}
	// Use a handle so SameFile can identify the original file on Windows
	// even if the pathname is replaced while the registry starts a session.
	fi, err := source.Stat()
	source.Close()
	if err != nil {
		return err
	}
	if !fi.Mode().IsRegular() || b.Size > 0 && b.Size != fi.Size() {
		return fmt.Errorf("invalid local blob %s: expected a regular file of size %d, got %d", b.Digest, b.Size, fi.Size())
	}
	// A completed pull can have published this file before a cancellation
	// interrupted its digest check. Verify only those outstanding files.
	if err := verifyPendingBlob(ctx, b.Digest); err != nil {
		return err
	}
	b.Total = fi.Size()
	b.sourceInfo = fi

	if b.From != "" {
		values := requestURL.Query()
		values.Add("mount", b.Digest)
		values.Add("from", model.ParseName(b.From).DisplayNamespaceModel())
		requestURL.RawQuery = values.Encode()
	}

	resp, err := makeRequestWithRetry(ctx, http.MethodPost, requestURL, nil, nil, opts)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	location := resp.Header.Get("Docker-Upload-Location")
	if location == "" {
		location = resp.Header.Get("Location")
	}

	// http.StatusCreated indicates a blob has been mounted
	// ref: https://distribution.github.io/distribution/spec/api/#cross-repository-blob-mount
	if resp.StatusCode == http.StatusCreated {
		if err := confirmRegistryBlob(resp, b.Digest); err != nil {
			return err
		}
		b.Completed.Store(b.Total)
		b.mounted = true
		return nil
	}
	if resp.StatusCode != http.StatusAccepted || location == "" {
		return fmt.Errorf("registry did not provide an upload session: %s", resp.Status)
	}

	size := b.Total / numUploadParts
	switch {
	case size < minUploadPartSize:
		size = minUploadPartSize
	case size > maxUploadPartSize:
		size = maxUploadPartSize
	}

	var offset int64
	for offset < fi.Size() {
		if offset+size > fi.Size() {
			size = fi.Size() - offset
		}

		// set part.N to the current number of parts
		b.Parts = append(b.Parts, blobUploadPart{N: len(b.Parts), Offset: offset, Size: size})
		offset += size
	}

	if len(b.Parts) > 0 {
		slog.Info(fmt.Sprintf("uploading %s in %d %s part(s)", b.Digest[7:19], len(b.Parts), format.HumanBytes(b.Parts[0].Size)))
	}

	b.registryURL = &url.URL{Scheme: requestURL.Scheme, Host: requestURL.Host}
	nextURL, err := b.sessionURL(ctx, resp.Request.URL, location, opts.Insecure)
	if err != nil {
		return err
	}

	b.nextURL = make(chan *url.URL, 1)
	b.nextURL <- nextURL
	return nil
}

func (b *blobUpload) sessionURL(ctx context.Context, current *url.URL, location string, allowPrivate bool) (*url.URL, error) {
	next, err := current.Parse(location)
	if err == nil && !sameRegistryOrigin(next, b.registryURL) {
		err = transfer.ValidateRedirectTarget(ctx, next, current.String(), allowPrivate)
	}
	if err != nil {
		return nil, fmt.Errorf("%w: %w", errUploadSession, err)
	}
	return next, nil
}

func stopUploadRedirect(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }

func confirmRegistryBlob(resp *http.Response, digest string) error {
	if resp.StatusCode != http.StatusOK && resp.StatusCode != http.StatusCreated {
		return fmt.Errorf("blob publication not confirmed: %s", resp.Status)
	}
	return transfer.ValidateBlobReceipt(resp, digest, 0)
}

func (b *blobUpload) checkSource() error {
	info, err := b.file.Stat()
	if err != nil {
		return err
	}
	if !os.SameFile(b.sourceInfo, info) || info.Size() != b.Total || !info.ModTime().Equal(b.sourceInfo.ModTime()) {
		return fmt.Errorf("model blob %s changed during upload", b.Digest)
	}
	return nil
}

// run uploads prepared parts. The shared transfer publishes its result through done.
func (b *blobUpload) run(ctx context.Context, opts *registryOptions) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if b.mounted {
		return nil
	}

	p, err := manifest.BlobsPath(b.Digest)
	if err != nil {
		return err
	}

	b.file, err = os.Open(p)
	if err != nil {
		return err
	}
	defer b.file.Close()
	if err := b.checkSource(); err != nil {
		return err
	}

	g, inner := errgroup.WithContext(ctx)
	g.SetLimit(numUploadParts)
dispatch:
	for i := range b.Parts {
		part := &b.Parts[i]
		select {
		case <-inner.Done():
			break dispatch
		case requestURL := <-b.nextURL:
			if inner.Err() != nil {
				break dispatch
			}
			g.Go(func() error {
				partOpts := *opts // auth retries must not race other parts' tokens
				var err error
				for try := range maxRetries {
					err = b.uploadPart(inner, http.MethodPatch, requestURL, part, &partOpts)
					switch {
					case stopBlobUploadRetry(err):
						return err
					case err != nil:
						if try+1 == maxRetries {
							return fmt.Errorf("%w: %w", errMaxRetriesExceeded, err)
						}
						sleep := time.Second * time.Duration(math.Pow(2, float64(try)))
						slog.Info(fmt.Sprintf("%s part %d attempt %d failed: %v, retrying in %s", b.Digest[7:19], part.N, try, err, sleep))
						if err := waitUploadRetry(inner, sleep); err != nil {
							return err
						}
						continue
					}

					return nil
				}

				return fmt.Errorf("%w: %w", errMaxRetriesExceeded, err)
			})
		}
	}

	if err := g.Wait(); err != nil {
		return err
	}
	// Wait only reports worker errors. Cancellation can leave unstarted
	// parts with no checksum and a session URL still ready to commit.
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := b.checkSource(); err != nil {
		return err
	}

	var requestURL *url.URL
	select {
	case <-ctx.Done():
		return ctx.Err()
	case requestURL = <-b.nextURL:
	}

	// calculate md5 checksum and add it to the commit request
	md5sum := md5.New()
	for _, part := range b.Parts {
		md5sum.Write(part.Sum(nil))
	}

	values := requestURL.Query()
	values.Set("digest", b.Digest)
	values.Set("etag", fmt.Sprintf("%x-%d", md5sum.Sum(nil), len(b.Parts)))
	requestURL.RawQuery = values.Encode()

	headers := make(http.Header)
	headers.Set("Content-Type", "application/octet-stream")
	headers.Set("Content-Length", "0")

	for try := range maxRetries {
		var resp *http.Response
		if sameRegistryOrigin(requestURL, b.registryURL) {
			resp, err = makeRequestWithRetry(ctx, http.MethodPut, requestURL, headers, nil, opts)
		} else {
			// A storage session carries its own authorization. Do not send
			// registry credentials or answer registry challenges there.
			resp, err = makeRequest(ctx, http.MethodPut, requestURL, headers, nil, &registryOptions{CheckRedirect: stopUploadRedirect})
			if err == nil && resp.StatusCode >= http.StatusInternalServerError {
				resp.Body.Close()
				err = fmt.Errorf("commit upload: %s", resp.Status)
			}
		}
		if stopBlobUploadRetry(err) || try+1 == maxRetries && err != nil {
			break
		} else if err != nil {
			sleep := time.Second * time.Duration(math.Pow(2, float64(try)))
			slog.Info(fmt.Sprintf("%s complete upload attempt %d failed: %v, retrying in %s", b.Digest[7:19], try, err, sleep))
			if err := waitUploadRetry(ctx, sleep); err != nil {
				return err
			}
			continue
		}
		defer resp.Body.Close()
		return confirmRegistryBlob(resp, b.Digest)
	}

	return err
}

func stopBlobUploadRetry(err error) bool {
	return errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) ||
		errors.Is(err, errMaxRedirectsExceeded) || errors.Is(err, errMaxRetriesExceeded) ||
		errors.Is(err, errUploadSession) || errors.Is(err, errUnauthorized) ||
		errors.Is(err, errUploadRedirect) || errors.Is(err, transfer.ErrUploadRejected)
}

func waitUploadRetry(ctx context.Context, delay time.Duration) error {
	timer := time.NewTimer(delay)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

func (b *blobUpload) uploadPart(ctx context.Context, method string, requestURL *url.URL, part *blobUploadPart, opts *registryOptions) error {
	return b.sendPart(ctx, method, requestURL, part, opts, opts.Insecure, 0)
}

func (b *blobUpload) sendPart(ctx context.Context, method string, requestURL *url.URL, part *blobUploadPart, opts *registryOptions, allowPrivate bool, redirects int) error {
	headers := make(http.Header)
	headers.Set("Content-Type", "application/octet-stream")
	headers.Set("Content-Length", strconv.FormatInt(part.Size, 10))

	if method == http.MethodPatch {
		headers.Set("X-Redirect-Uploads", "1")
		headers.Set("Content-Range", fmt.Sprintf("%d-%d", part.Offset, part.Offset+part.Size-1))
	}

	sr := io.NewSectionReader(b.file, part.Offset, part.Size)

	md5sum := md5.New()
	w := &progressWriter{blobUpload: b}

	body := transfer.NewUploadBody(io.TeeReader(sr, io.MultiWriter(w, md5sum)))
	// Handle body redirects here so a POST-style redirect cannot silently
	// turn a part upload into a successful GET.
	registry := method == http.MethodPatch && sameRegistryOrigin(requestURL, b.registryURL)
	var partOpts registryOptions
	if registry {
		partOpts = *opts
	}
	partOpts.CheckRedirect = stopUploadRedirect
	resp, err := makeRequest(ctx, method, requestURL, headers, body, &partOpts)
	body.Close()
	if err != nil {
		w.Rollback()
		return err
	}
	defer resp.Body.Close()

	redirect := resp.StatusCode == http.StatusTemporaryRedirect || resp.StatusCode == http.StatusPermanentRedirect
	location := resp.Header.Get("Docker-Upload-Location")
	// On a redirect Location points at storage for this part only. Unless
	// the registry supplies a new session, keep the existing commit URL.
	if location == "" && !redirect {
		location = resp.Header.Get("Location")
	}

	var nextURL *url.URL
	if method == http.MethodPatch && (redirect || resp.StatusCode >= 200 && resp.StatusCode < 300) {
		nextURL, err = b.sessionURL(ctx, requestURL, location, allowPrivate)
		if err != nil {
			w.Rollback()
			return err
		}
	}

	switch {
	case redirect:
		resp.Body.Close()
		w.Rollback()
		if redirects >= 10 {
			return errMaxRedirectsExceeded
		}
		redirectURL, err := resp.Location()
		if err != nil {
			return err
		}
		if err := transfer.ValidateRedirectTarget(ctx, redirectURL, requestURL.String(), allowPrivate); err != nil {
			return err
		}
		// Only the registry PATCH advances the session. A redirected PUT
		// must never enqueue a second commit URL or start a nested retry loop.
		if method == http.MethodPut {
			return b.sendPart(ctx, http.MethodPut, redirectURL, part, &registryOptions{}, allowPrivate, redirects+1)
		}
		select {
		case b.nextURL <- nextURL:
		case <-ctx.Done():
			return ctx.Err()
		}

		// retry uploading to the redirect URL
		for try := range maxRetries {
			err = b.sendPart(ctx, http.MethodPut, redirectURL, part, &registryOptions{}, allowPrivate, redirects+1)
			switch {
			case stopBlobUploadRetry(err):
				return err
			case err != nil:
				if try+1 == maxRetries {
					return fmt.Errorf("%w: %w", errMaxRetriesExceeded, err)
				}
				sleep := time.Second * time.Duration(math.Pow(2, float64(try)))
				slog.Info(fmt.Sprintf("%s part %d attempt %d failed: %v, retrying in %s", b.Digest[7:19], part.N, try, err, sleep))
				if err := waitUploadRetry(ctx, sleep); err != nil {
					return err
				}
				continue
			}

			return nil
		}

		return fmt.Errorf("%w: %w", errMaxRetriesExceeded, err)

	case resp.StatusCode == http.StatusUnauthorized:
		resp.Body.Close()
		w.Rollback()
		if !registry || part.renewed {
			return errUnauthorized
		}
		challenge := parseRegistryChallenge(resp.Header.Get("www-authenticate"))
		token, err := getAuthorizationToken(ctx, challenge, requestURL.Host)
		if err != nil {
			return err
		}

		opts.Token = token
		// A refreshed part can proceed immediately. Repeating a refusal
		// with the same credentials only transfers the part again.
		part.renewed = true
		return b.sendPart(ctx, method, requestURL, part, opts, allowPrivate, redirects)
	case resp.StatusCode < 200 || resp.StatusCode >= 300:
		w.Rollback()
		body, err := streamio.ReadPrefix(resp.Body, 512)
		if registry {
			if rejected := transfer.RegistryUploadRejection(resp); rejected != nil {
				return fmt.Errorf("%w: %s", rejected, body)
			}
		}
		if err != nil {
			return err
		}

		return fmt.Errorf("http status %s: %s", resp.Status, body)
	}

	if method != http.MethodPatch && resp.StatusCode == http.StatusPartialContent {
		w.Rollback()
		return fmt.Errorf("%w: partial response to %s for part %d", errUploadSession, method, part.N)
	}
	if w.written != part.Size {
		w.Rollback()
		return fmt.Errorf("incomplete upload of part %d: %w", part.N, io.ErrUnexpectedEOF)
	}
	if method == http.MethodPatch {
		if err := transfer.ValidatePartReceipt(resp, part.Offset+part.Size-1); err != nil {
			w.Rollback()
			return fmt.Errorf("%w: part %d: %w", errUploadSession, part.N, err)
		}
		select {
		case b.nextURL <- nextURL:
		case <-ctx.Done():
			w.Rollback()
			return ctx.Err()
		}
	}

	part.Hash = md5sum
	return nil
}

func (b *blobUpload) acquire() bool {
	b.referenceMu.Lock()
	defer b.referenceMu.Unlock()
	if b.context.Err() != nil {
		return false
	}
	b.references.Add(1)
	return true
}

func (b *blobUpload) release() {
	b.referenceMu.Lock()
	defer b.referenceMu.Unlock()
	if b.references.Add(-1) == 0 {
		b.CancelFunc()
	}
}

func (b *blobUpload) Wait(ctx context.Context, fn func(api.ProgressResponse)) error {
	finish := func() error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if b.err == nil {
			fn(api.ProgressResponse{Status: fmt.Sprintf("pushing %s", b.Digest[7:19]),
				Digest: b.Digest, Total: b.Total, Completed: b.Completed.Load()})
			return ctx.Err()
		}
		return b.err
	}
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-b.done:
		return finish()
	case <-b.ready:
	}

	ticker := time.NewTicker(60 * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case <-b.done:
			return finish()
		case <-ticker.C:
			if err := ctx.Err(); err != nil {
				return err
			}
		case <-ctx.Done():
			return ctx.Err()
		}

		fn(api.ProgressResponse{
			Status:    fmt.Sprintf("pushing %s", b.Digest[7:19]),
			Digest:    b.Digest,
			Total:     b.Total,
			Completed: b.Completed.Load(),
		})

	}
}

type blobUploadPart struct {
	// N is the part number
	N       int
	Offset  int64
	Size    int64
	renewed bool
	hash.Hash
}

type progressWriter struct {
	written int64
	*blobUpload
}

func (p *progressWriter) Write(b []byte) (n int, err error) {
	n = len(b)
	p.written += int64(n)
	p.Completed.Add(int64(n))
	return n, nil
}

func (p *progressWriter) Rollback() {
	p.Completed.Add(-p.written)
	p.written = 0
}

func uploadBlob(ctx context.Context, n model.Name, layer manifest.Layer, opts *registryOptions, fn func(api.ProgressResponse)) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := manifest.ValidateDigest(layer.Digest); err != nil {
		return err
	}
	if layer.Size < 0 {
		return errors.New("invalid negative blob size")
	}
	if fn == nil {
		fn = func(api.ProgressResponse) {}
	}
	requestURL := n.BaseURL()
	requestURL = requestURL.JoinPath("v2", n.DisplayNamespaceModel(), "blobs", layer.Digest)

	resp, err := makeRequestWithRetry(ctx, http.MethodHead, requestURL, nil, nil, opts)
	switch {
	case errors.Is(err, os.ErrNotExist):
	case err != nil:
		return err
	default:
		defer resp.Body.Close()
		if err := transfer.ValidateBlobLookup(resp, layer.Digest, layer.Size); err != nil {
			return err
		}
		fn(api.ProgressResponse{
			Status:    fmt.Sprintf("pushing %s", layer.Digest[7:19]),
			Digest:    layer.Digest,
			Total:     layer.Size,
			Completed: layer.Size,
		})

		return ctx.Err()
	}

	// A digest alone cannot identify an upload: different repositories/registries
	// each need their own session, even when their model weights are identical.
	key := requestURL.String()
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		shared, cancel := context.WithCancel(context.Background())
		candidate := &blobUpload{Layer: layer, context: shared, CancelFunc: cancel,
			done: make(chan struct{}), ready: make(chan struct{})}
		candidate.acquire() // own the first consumer before publishing
		data, loaded := blobUploadManager.LoadOrStore(key, candidate)
		upload := data.(*blobUpload)
		if loaded {
			cancel()
			if !upload.acquire() {
				select {
				case <-ctx.Done():
					return ctx.Err()
				case <-upload.done:
					continue
				}
			}
		} else {
			// Isolate mutable authentication state from the caller and other parts.
			sharedOpts := *opts
			go func() {
				defer close(upload.done)
				defer blobUploadManager.CompareAndDelete(key, upload)
				defer cancel()
				start := n.BaseURL().JoinPath("v2", n.DisplayNamespaceModel(), "blobs/uploads/")
				if upload.err = upload.Prepare(shared, start, &sharedOpts); upload.err != nil {
					return
				}
				close(upload.ready)
				upload.err = upload.run(shared, &sharedOpts)
			}()
		}
		defer upload.release()
		if err := upload.Wait(ctx, fn); err != nil {
			return err
		}
		if layer.Size > 0 && layer.Size != upload.Total {
			return fmt.Errorf("manifest size %d conflicts with upload size %d for %s", layer.Size, upload.Total, layer.Digest)
		}
		return nil
	}
}
