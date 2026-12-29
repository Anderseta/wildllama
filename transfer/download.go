package transfer

import (
	"cmp"
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"golang.org/x/sync/errgroup"
	"golang.org/x/sync/semaphore"

	"github.com/ollama/ollama/internal/streamio"
	"github.com/ollama/ollama/manifest"
)

var (
	errPartialChanged       = errors.New("partial blob changed during download")
	errStalled              = errors.New("download stalled")
	errSlow                 = errors.New("download too slow")
	errDownloadUnauthorized = errors.New("download returned status 401 (unauthorized)")
)

type downloader struct {
	client         *http.Client
	baseURL        string
	destDir        string
	forceDownload  bool
	repository     string // Repository path for blob URLs (e.g., "library/model")
	tokenMu        sync.RWMutex
	token          string
	getToken       func(context.Context, AuthChallenge) (string, error)
	userAgent      string
	stallTimeout   time.Duration
	progress       *progressTracker
	speeds         *speedTracker
	logger         *slog.Logger
	allowPrivate   bool
	reserveSpace   func(context.Context, string, int64) (DiskReservation, error)
	permanentError func(error) bool
	// bodySem caps the number of simultaneous body-bearing transfers so a
	// modest home downlink isn't saturated. Always set by download(); nil
	// only when tests build downloader directly (in which case holdBody is
	// a no-op).
	bodySem *semaphore.Weighted
}

// authToken returns the current bearer token. Safe to call concurrently with
// refreshToken.
func (d *downloader) authToken() string {
	d.tokenMu.RLock()
	defer d.tokenMu.RUnlock()
	return d.token
}

// refreshToken coalesces token fetches so concurrent 401s don't all hit the
// auth server. prev is the token the caller used in the request that got
// rejected: if the stored token has already moved past prev, another
// goroutine has refreshed and we just observe its result; otherwise the
// caller holds the lock and performs the fetch.
func (d *downloader) refreshToken(ctx context.Context, ch AuthChallenge, prev string) error {
	d.tokenMu.Lock()
	defer d.tokenMu.Unlock()
	if d.token != prev {
		return nil
	}
	if d.getToken == nil {
		return errors.New("no token refresh callback")
	}
	t, err := d.getToken(ctx, ch)
	if err != nil {
		return err
	}
	d.token = t
	return nil
}

// holdBody acquires a body-transfer slot. The returned release must be
// called exactly once after the body-bearing request completes (defer is fine).
func (d *downloader) holdBody(ctx context.Context) (func(), error) {
	if d.bodySem == nil {
		return func() {}, nil
	}
	if err := d.bodySem.Acquire(ctx, 1); err != nil {
		return nil, err
	}
	return func() { d.bodySem.Release(1) }, nil
}

func download(ctx context.Context, opts DownloadOptions, total int64) error {
	if len(opts.Blobs) == 0 {
		return nil
	}

	// planBlobs returned an owned slice, so compact pending work in place.
	blobs := opts.Blobs[:0]
	var alreadyCompleted, remaining int64
	for _, blob := range opts.Blobs {
		if err := ctx.Err(); err != nil {
			return err
		}
		path := filepath.Join(opts.DestDir, digestToPath(blob.Digest))
		if !opts.ForceDownload {
			if fi, err := os.Stat(path); err == nil && fi.Mode().IsRegular() && fi.Size() == blob.Size {
				alreadyCompleted += blob.Size
				continue
			}
		}
		blobs = append(blobs, blob)
		if opts.CheckSpace != nil {
			remaining += blob.Size
			if fi, err := os.Lstat(path + ".tmp"); err == nil && fi.Mode().IsRegular() && fi.Size() <= blob.Size &&
				(fi.Size() == blob.Size || blob.Size >= resumeThreshold) {
				remaining -= fi.Size()
			}
		}
	}
	if remaining > 0 {
		if err := opts.CheckSpace(ctx, opts.DestDir, remaining); err != nil {
			return err
		}
	}
	progress := newProgressTracker(total, opts.Progress)
	progress.add(alreadyCompleted)
	if len(blobs) == 0 {
		return ctx.Err()
	}

	client := opts.Client
	if client == nil {
		client = checkedClient(opts.BaseURL, opts.AllowPrivateHosts)
		defer client.CloseIdleConnections()
	}
	d := &downloader{
		client:         client,
		baseURL:        opts.BaseURL,
		destDir:        opts.DestDir,
		forceDownload:  opts.ForceDownload,
		repository:     cmp.Or(opts.Repository, "library/_"),
		token:          opts.Token,
		getToken:       opts.GetToken,
		userAgent:      cmp.Or(opts.UserAgent, defaultUserAgent),
		stallTimeout:   cmp.Or(opts.StallTimeout, defaultStallTimeout),
		progress:       progress,
		speeds:         &speedTracker{},
		logger:         opts.Logger,
		allowPrivate:   opts.AllowPrivateHosts,
		reserveSpace:   opts.ReserveSpace,
		permanentError: opts.PermanentError,
	}
	// 0 or negative serializes; never unbounded.
	d.bodySem = semaphore.NewWeighted(int64(max(1, opts.BodyConcurrency)))

	concurrency := max(1, cmp.Or(opts.Concurrency, DefaultDownloadConcurrency))
	start := time.Now()
	g, workers := errgroup.WithContext(ctx)
	g.SetLimit(concurrency)
	for _, blob := range blobs {
		if workers.Err() != nil {
			break
		}
		g.Go(func() error { return d.download(workers, blob) })
	}
	err := g.Wait()
	if err == nil {
		err = ctx.Err()
	}
	elapsed := time.Since(start)
	done := d.progress.completed.Load() - alreadyCompleted
	mbps := float64(done) / 1e6 / max(0.001, elapsed.Seconds())
	slog.Debug("download summary",
		"blobs", len(blobs),
		"bytes", done,
		"duration", elapsed.Round(time.Millisecond),
		"mb_per_sec", fmt.Sprintf("%.1f", mbps),
		"max_transfers", max(1, opts.BodyConcurrency),
	)
	return err
}

func (d *downloader) download(ctx context.Context, blob Blob) error {
	// Separate model pulls can share a tensor. The resumable file and its
	// rename need one owner across calls, not just within one manifest.
	dest, err := filepath.Abs(filepath.Join(d.destDir, digestToPath(blob.Digest)))
	if err != nil {
		return err
	}
	key := dest
	if runtime.GOOS == "windows" {
		key = strings.ToLower(key)
	}
	done := make(chan struct{})
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		active, loaded := activeBlobFiles.LoadOrStore(key, done)
		if !loaded {
			break
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-active.(chan struct{}):
		}
	}
	defer func() {
		activeBlobFiles.Delete(key)
		close(done)
	}()
	// Another caller may have published between preflight and acquisition.
	if fi, err := os.Stat(dest); err == nil && !d.forceDownload && fi.Mode().IsRegular() && fi.Size() == blob.Size {
		d.progress.add(blob.Size)
		return nil
	} else if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}

	var lastErr error
	var slowRetries, stallRetries, retries int
	var previous os.FileInfo
	tmp := dest + ".tmp"
	attempt := 0

	for attempt < maxRetries {
		// Keyed to every retry, not just the ones that count against the limit,
		// so repeated stalls cannot spin without pausing.
		if retries > 0 {
			if err := backoff(ctx, retries, time.Second<<uint(min(retries, maxRetries)-1)); err != nil {
				return err
			}
		}

		start := time.Now()
		release, err := d.holdBody(ctx)
		if err != nil {
			return err
		}
		if retries > 0 {
			// Another writer may have taken over during progress reporting,
			// backoff or the wait for a body slot.
			if err := checkDownloadPartial(tmp, previous); err != nil {
				release()
				return err
			}
		}
		n, err := d.downloadOnce(ctx, blob)
		release()
		if err == nil {
			// Skip speed recording for tiny blobs — their transfer time is
			// dominated by HTTP overhead, not throughput, and would pollute
			// the median used for stall detection.
			if n >= smallBlobSpeedThreshold {
				if s := time.Since(start).Seconds(); s > 0 {
					d.speeds.record(float64(n) / s)
				}
			}
			return nil
		}

		partial, statErr := snapshotDownloadPartial(tmp)
		d.progress.add(-n) // rollback
		if errors.Is(err, ErrInvalidDownloadRange) || errors.Is(err, errPartialChanged) || errors.Is(err, errDownloadUnauthorized) {
			return err
		}
		if d.permanentError != nil && d.permanentError(err) {
			return err
		}
		if statErr != nil {
			return errors.Join(err, statErr)
		}
		previous = partial

		// Clean up only after writing data. A failed discovery doesn't own
		// a partial, and a complete file may just need verification on retry.
		if n > 0 && blob.Size < resumeThreshold && previous != nil && previous.Size() != blob.Size {
			if changed := checkDownloadPartial(tmp, previous); changed != nil {
				return errors.Join(err, changed)
			}
			if removeErr := os.Remove(tmp); removeErr != nil {
				return errors.Join(err, removeErr)
			}
			previous = nil
		}

		retries++

		switch {
		case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
			return err
		case errors.Is(err, errStalled):
			if stallRetries++; stallRetries >= maxTransientRetries {
				attempt++
			}
		case errors.Is(err, errSlow):
			if slowRetries++; slowRetries >= maxTransientRetries {
				attempt++
			}
		default:
			attempt++
		}
		lastErr = err
	}
	return fmt.Errorf("%w: %w", errMaxRetriesExceeded, lastErr)
}

var activeBlobFiles sync.Map // absolute destination -> chan struct{} closed after publication or failure

func (d *downloader) downloadOnce(ctx context.Context, blob Blob) (written int64, result error) {
	if d.logger != nil {
		d.logger.Debug("downloading blob", "digest", blob.Digest, "size", blob.Size)
	}

	var existingSize int64
	dest := filepath.Join(d.destDir, digestToPath(blob.Digest))
	tmp := dest + ".tmp"
	before, err := snapshotDownloadPartial(tmp)
	if err != nil {
		return 0, err
	}
	if before != nil && before.Size() == blob.Size {
		// A previous process may have finished writing just before publication.
		valid, err := verifyCompletePartial(ctx, tmp, blob, before)
		if err != nil {
			return 0, err
		}
		if valid {
			if err := os.Rename(tmp, dest); err != nil {
				return 0, err
			}
			d.progress.add(blob.Size)
			return 0, nil // no network bytes for the speed estimate
		}
		if err := os.Remove(tmp); err != nil {
			return 0, err
		}
		before = nil
	} else if before != nil && blob.Size >= resumeThreshold && before.Size() < blob.Size {
		existingSize = before.Size()
	}

	// On discovery failure a retry must not adopt a file another writer
	// created while we waited. Once saving starts it checks ownership itself.
	saving := false
	defer func() {
		if !saving && result != nil {
			if err := checkDownloadPartial(tmp, before); err != nil {
				result = errors.Join(result, err)
			}
		}
	}()
	address := fmt.Sprintf("%s/v2/%s/blobs/%s", d.baseURL, d.repository, blob.Digest)
	var u *url.URL
	if existingSize > 0 {
		// Some registries sign a storage URL only for the initial, unranged
		// GET. Discover that URL before asking it for the missing suffix.
		u, err = d.resolve(ctx, address)
	} else {
		// A fresh transfer already needs the entire response. Follow the
		// same redirect and authentication rules without discarding a body.
		u, err = url.Parse(address)
	}
	if err != nil {
		return 0, err
	}

	// The body read is cancelled through this context, so the stall watchdog in
	// copy can actually interrupt a request that has stopped delivering bytes.
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)

	resp, _, err := d.requestBlob(ctx, cancel, u, existingSize, false)
	if err != nil {
		return 0, err
	}
	defer closeDownloadResource(tmp, &result, streamio.CloseOnCancel(ctx, resp.Body))

	responseOffset := existingSize
	if resp.StatusCode == http.StatusOK {
		responseOffset = 0
	}
	if err := ValidateDownloadResponse(resp, responseOffset, blob.Size-responseOffset, blob.Size); err != nil {
		return 0, err
	}

	saving = true
	n, err := d.save(ctx, cancel, blob, resp.Body, existingSize, responseOffset, before)
	if err != nil {
		return n, err // bytes credited to progress, to roll back on failure
	}
	return n - responseOffset, nil
}

// The body watchdog begins after the response opens. Bound the preceding
// wait independently so a silent registry cannot hold a transfer slot.
func (d *downloader) getHeaders(req *http.Request, cancel context.CancelCauseFunc) (*http.Response, error) {
	if d.stallTimeout <= 0 {
		return doSingleRequest(d.client, req)
	}
	timer := time.AfterFunc(d.stallTimeout, func() { cancel(errStalled) })
	resp, err := doSingleRequest(d.client, req)
	if !timer.Stop() {
		if resp != nil {
			resp.Body.Close()
		}
		if cause := context.Cause(req.Context()); cause != nil {
			return nil, cause
		}
		return nil, errStalled
	}
	return resp, err
}

type partialFileReader struct {
	ctx  context.Context
	file *os.File
}

func (r partialFileReader) Read(p []byte) (int, error) {
	if err := r.ctx.Err(); err != nil {
		return 0, err
	}
	return r.file.Read(p)
}

func verifyCompletePartial(ctx context.Context, path string, blob Blob, expected os.FileInfo) (bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return false, err
	}
	defer f.Close()
	before, err := f.Stat()
	if err != nil {
		return false, err
	}
	if !samePartial(expected, before) {
		return false, errPartialChanged
	}
	h := sha256.New()
	n, err := io.Copy(h, partialFileReader{ctx, f})
	if err != nil {
		return false, err
	}
	if err := ctx.Err(); err != nil {
		return false, err
	}
	current, err := os.Lstat(path)
	if err != nil {
		return false, err
	}
	if !samePartial(before, current) {
		return false, errPartialChanged
	}
	return n == blob.Size && manifest.SameDigest(fmt.Sprintf("sha256:%x", h.Sum(nil)), blob.Digest), nil
}

func samePartial(before, current os.FileInfo) bool {
	return before != nil && current != nil && current.Mode().IsRegular() && os.SameFile(before, current) &&
		current.Size() == before.Size() && current.ModTime().Equal(before.ModTime())
}

// On Windows Lstat can obtain a file ID lazily. Capture the ID from an
// open handle before a registry request or an external progress callback.
func snapshotDownloadPartial(path string) (os.FileInfo, error) {
	fi, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if !fi.Mode().IsRegular() {
		return nil, fmt.Errorf("partial blob is not a regular file: %s", path)
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	before, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !samePartial(before, fi) {
		return nil, errPartialChanged
	}
	return before, nil
}

func checkDownloadPartial(path string, before os.FileInfo) error {
	current, err := os.Lstat(path)
	if before == nil && errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil || !samePartial(before, current) {
		return errors.Join(errPartialChanged, err)
	}
	return nil
}

// Releasing a reservation or closing a response can block after our file
// handle has closed. On failure, cleanup and retries must not adopt a file
// another writer placed there during either callback.
func closeDownloadResource(tmp string, result *error, release func()) {
	if *result == nil || errors.Is(*result, errPartialChanged) {
		release()
		return
	}
	before, err := snapshotDownloadPartial(tmp)
	release()
	if err != nil {
		*result = errors.Join(*result, errPartialChanged, err)
	} else if err := checkDownloadPartial(tmp, before); err != nil {
		*result = errors.Join(*result, err)
	}
}

func (d *downloader) save(ctx context.Context, cancel context.CancelCauseFunc, blob Blob, r io.Reader, existingSize, responseOffset int64, before os.FileInfo) (credited int64, result error) {
	dest := filepath.Join(d.destDir, digestToPath(blob.Digest))
	tmp := dest + ".tmp"
	var reservation DiskReservation
	if err := os.MkdirAll(filepath.Dir(dest), 0o755); err != nil {
		return 0, err
	}

	h := sha256.New()

	var f *os.File
	var err error

	if d.reserveSpace != nil {
		reservation, err = d.reserveSpace(ctx, tmp, max(0, blob.Size-existingSize))
		if err != nil {
			// A retry must not adopt a file created while admission waited.
			return 0, errors.Join(err, checkDownloadPartial(tmp, before))
		}
		if reservation != nil {
			defer closeDownloadResource(tmp, &result, reservation.Close)
		}
	}
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	if before != nil {
		if err := checkDownloadPartial(tmp, before); err != nil {
			return 0, err
		}
		if existingSize == 0 {
			// A small or oversized partial cannot contribute any bytes.
			// Only retire it after disk admission and response validation.
			if err := os.Remove(tmp); err != nil {
				return 0, err
			}
		}
	}
	if existingSize > 0 {
		f, err = os.OpenFile(tmp, os.O_RDWR, 0)
		if err != nil {
			return 0, errors.Join(errPartialChanged, err)
		}
		opened, err := f.Stat()
		if err != nil || !samePartial(before, opened) {
			f.Close()
			return 0, errors.Join(errPartialChanged, err)
		}
		if _, err := io.CopyN(h, partialFileReader{ctx, f}, existingSize); err != nil {
			f.Close()
			return 0, err // a range response cannot replace a missing prefix
		}
		if fi, err := f.Stat(); err != nil || fi.Size() != existingSize {
			f.Close()
			if err != nil {
				return 0, err
			}
			return 0, errPartialChanged
		}
	} else {
		f, err = os.OpenFile(tmp, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o666)
		if errors.Is(err, os.ErrExist) {
			return 0, errors.Join(errPartialChanged, err)
		}
		if err != nil {
			return 0, err
		}
		setSparse(f)
	}
	defer f.Close()

	if responseOffset > 0 {
		d.progress.add(responseOffset)
	}
	if replay := existingSize - responseOffset; replay > 0 {
		// The registry ignored Range. Drain the repeated bytes under the same
		// stall policy, preserving the local prefix even on a short response.
		// The final digest still covers exactly the bytes kept on disk.
		n, err := d.copy(ctx, cancel, io.Discard, io.LimitReader(r, replay), io.Discard, replay)
		if err != nil {
			return responseOffset + n, errors.Join(err, checkDownloadPartial(tmp, before))
		}
	}
	destination := &downloadWriter{file: f, reservation: reservation, offset: existingSize}
	if existingSize > 0 {
		destination.prefix = before
	}
	n, err := d.copy(ctx, cancel, destination, r, h, blob.Size-existingSize)
	if err != nil {
		// A short or oversized response must not authorize rollback,
		// deletion or a retry against another writer's partial.
		written, statErr := f.Stat()
		current, pathErr := os.Lstat(tmp)
		if statErr != nil || pathErr != nil || !current.Mode().IsRegular() ||
			!os.SameFile(written, current) || written.Size() != existingSize+n || current.Size() != written.Size() {
			return existingSize + n, errors.Join(errPartialChanged, err, statErr, pathErr)
		}
		if errors.Is(err, ErrInvalidDownloadRange) {
			// This response exceeded its declared range. Retain only the
			// verified offset from before this attempt.
			err = errors.Join(err, f.Truncate(existingSize))
		}
		// Don't remove .tmp here — download() handles cleanup based on blob size
		return existingSize + n, err
	}
	written, err := f.Stat()
	if err != nil {
		return existingSize + n, err
	}
	if err := f.Close(); err != nil {
		return existingSize + n, err
	}

	if err := ctx.Err(); err != nil {
		return existingSize + n, err
	}
	// The streaming digest only covers our own writes. A second process
	// can extend or replace a new partial just as it can a resumed one.
	fi, err := os.Lstat(tmp)
	if err != nil {
		return existingSize + n, err
	}
	if !fi.Mode().IsRegular() || !os.SameFile(written, fi) || fi.Size() != blob.Size || written.Size() != blob.Size {
		return existingSize + n, errPartialChanged
	}
	if got := fmt.Sprintf("sha256:%x", h.Sum(nil)); !manifest.SameDigest(got, blob.Digest) {
		os.Remove(tmp)
		return existingSize + n, fmt.Errorf("digest mismatch")
	}
	totalWritten := existingSize + n
	if totalWritten != blob.Size {
		os.Remove(tmp)
		return totalWritten, fmt.Errorf("size mismatch")
	}
	return totalWritten, os.Rename(tmp, dest)
}

// copy streams src to dst, cancelling the caller's request context when the
// transfer stalls or falls far behind the median speed.
func (d *downloader) copy(ctx context.Context, cancel context.CancelCauseFunc, dst io.Writer, src io.Reader, h io.Writer, size int64) (int64, error) {
	var n atomic.Int64
	var lastRead atomic.Int64
	start := time.Now()

	// The watchdog cancels the caller's context, so it has to stop when this
	// copy ends rather than when that context does.
	done := make(chan struct{})
	defer close(done)

	go func() {
		// Keep the one-second speed checks, but wake sooner when the
		// inactivity deadline falls between them. Track monotonic time.
		nextCheck := func(idle time.Duration) time.Duration {
			if d.stallTimeout > 0 {
				return min(time.Second, d.stallTimeout-idle)
			}
			return time.Second
		}
		timer := time.NewTimer(nextCheck(time.Since(start)))
		defer timer.Stop()
		for {
			select {
			case <-done:
				return
			case <-ctx.Done():
				return
			case <-timer.C:
				elapsed := time.Since(start)
				idle := elapsed - time.Duration(lastRead.Load())
				if d.stallTimeout > 0 && idle >= d.stallTimeout {
					cancel(errStalled)
					return
				}
				if elapsed > 5*time.Second {
					if m := d.speeds.median(); m > 0 && float64(n.Load())/elapsed.Seconds() < m*0.1 {
						cancel(errSlow)
						return
					}
				}
				timer.Reset(nextCheck(idle))
			}
		}
	}()

	buf := make([]byte, 32*1024)
	for {
		if err := ctx.Err(); err != nil {
			if c := context.Cause(ctx); c != nil {
				return n.Load(), c
			}
			return n.Load(), err
		}

		remaining := size - n.Load()
		// Read at most one byte past the advertised end, even for chunked
		// responses. Never charge or write that byte to the partial file.
		nr, err := streamio.ReadSome(src, buf[:min(int64(len(buf))-1, remaining)+1])
		overlong := int64(nr) > remaining
		if overlong {
			nr = int(remaining)
		}
		if nr > 0 {
			lastRead.Store(int64(time.Since(start)))
			nw, writeErr := dst.Write(buf[:nr])
			if nw > 0 {
				if _, hashErr := h.Write(buf[:nw]); hashErr != nil {
					return n.Load(), hashErr
				}
				d.progress.add(int64(nw))
				n.Add(int64(nw))
			}
			if writeErr != nil {
				return n.Load(), writeErr
			}
			if nw != nr {
				return n.Load(), io.ErrShortWrite
			}
		}
		if overlong {
			return n.Load(), fmt.Errorf("%w: body exceeds expected size", ErrInvalidDownloadRange)
		}
		if cause := context.Cause(ctx); cause != nil {
			return n.Load(), cause
		}
		if err == io.EOF {
			if n.Load() != size {
				return n.Load(), io.ErrUnexpectedEOF
			}
			return n.Load(), nil
		}
		if err != nil {
			return n.Load(), err
		}
	}
}

// resolve follows redirects to find the final download URL.
// Uses GET (not HEAD) because registries may return 200 for HEAD without
// redirecting to CDN, while GET triggers the actual CDN redirect.
func (d *downloader) resolve(ctx context.Context, rawURL string) (*url.URL, error) {
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	u, err := url.Parse(rawURL)
	if err != nil {
		return nil, err
	}
	_, resolved, err := d.requestBlob(ctx, cancel, u, 0, true)
	return resolved, err
}

// Discovery stops at the first storage URL without consuming the blob.
// The subsequent GET may itself redirect or require fresh authorization,
// particularly when a registry only redirects requests with a Range.
func (d *downloader) requestBlob(ctx context.Context, cancel context.CancelCauseFunc, u *url.URL, offset int64, discovery bool) (*http.Response, *url.URL, error) {
	base, err := url.Parse(d.baseURL)
	if err != nil {
		return nil, nil, err
	}
	refreshed := false
	for range 10 {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.String(), nil)
		if err != nil {
			return nil, nil, err
		}
		req.Header.Set("User-Agent", d.userAgent)
		if offset > 0 {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-", offset))
		}
		registry := sameOrigin(u, base)
		var prev string
		if registry {
			prev = d.authToken()
			if prev != "" {
				req.Header.Set("Authorization", "Bearer "+prev)
			}
		}

		resp, err := d.getHeaders(req, cancel)
		if err != nil {
			return nil, nil, err
		}
		switch resp.StatusCode {
		case http.StatusUnauthorized:
			resp.Body.Close()
			if !registry {
				// A signed storage URL can expire. Rediscover it on retry,
				// without answering the challenge with registry credentials.
				return nil, nil, errors.New("storage returned status 401 (unauthorized)")
			}
			if d.getToken == nil || refreshed {
				return nil, nil, errDownloadUnauthorized
			}
			ch := parseAuthChallenge(resp.Header.Get("WWW-Authenticate"))
			if err := d.refreshToken(ctx, ch, prev); err != nil {
				return nil, nil, err
			}
			refreshed = true
		case http.StatusTemporaryRedirect, http.StatusPermanentRedirect, http.StatusFound, http.StatusSeeOther, http.StatusMovedPermanently:
			resp.Body.Close()
			loc, err := resp.Location()
			if err != nil {
				return nil, nil, err
			}
			if err := ValidateRedirectScheme(loc, u.String()); err != nil {
				return nil, nil, err
			}
			if !sameOrigin(loc, base) {
				if err := ValidateRedirectTarget(ctx, loc, d.baseURL, d.allowPrivate); err != nil {
					return nil, nil, err
				}
				if discovery {
					return nil, loc, nil
				}
			}
			u = loc
		default:
			if !discovery {
				return resp, u, nil
			}
			resp.Body.Close()
			if resp.StatusCode != http.StatusOK {
				return nil, nil, fmt.Errorf("status %d", resp.StatusCode)
			}
			return nil, u, nil
		}
	}
	return nil, nil, fmt.Errorf("%w: too many redirects", errRedirectNotAllowed)
}

type downloadWriter struct {
	file        *os.File
	prefix      os.FileInfo
	reservation DiskReservation
	offset      int64
}

func (w *downloadWriter) Write(p []byte) (int, error) {
	if w.reservation != nil {
		if err := w.reservation.Check(); err != nil {
			return 0, err
		}
	}
	// A replayed prefix or a stalled first read can take minutes. Check
	// ownership again before the first write can overwrite a new tail.
	if w.prefix != nil {
		if err := checkDownloadPartial(w.file.Name(), w.prefix); err != nil {
			return 0, err
		}
		w.prefix = nil
	}
	// A later network read or progress callback can also stall. Check the
	// end of this handle before writing, so an intervening append cannot be
	// overwritten or a truncation silently filled with sparse zeroes.
	end, err := w.file.Seek(0, io.SeekEnd)
	if err != nil {
		return 0, err
	}
	if end != w.offset {
		return 0, errPartialChanged
	}
	n, err := w.file.Write(p)
	w.offset += int64(n)
	if n > 0 && w.reservation != nil {
		w.reservation.Written(int64(n))
	}
	return n, err
}

type speedTracker struct {
	mu     sync.Mutex
	speeds []float64
}

func (s *speedTracker) record(v float64) {
	s.mu.Lock()
	s.speeds = append(s.speeds, v)
	if len(s.speeds) > 30 {
		s.speeds = s.speeds[1:]
	}
	s.mu.Unlock()
}

func (s *speedTracker) median() float64 {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.speeds) < 5 {
		return 0
	}
	sorted := make([]float64, len(s.speeds))
	copy(sorted, s.speeds)
	slices.Sort(sorted)
	return sorted[len(sorted)/2]
}

const defaultStallTimeout = 10 * time.Second
