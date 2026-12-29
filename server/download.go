package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"math/rand/v2"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"golang.org/x/sync/errgroup"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/imagegen"
	"github.com/ollama/ollama/internal/streamio"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/transfer"
	"github.com/ollama/ollama/types/model"
)

const maxRetries = 6

var (
	errMaxRetriesExceeded   = errors.New("max retries exceeded")
	errPartStalled          = errors.New("part stalled")
	errDownloadCheckpoint   = errors.New("could not save blob download progress")
	errMaxRedirectsExceeded = errors.New("maximum redirects exceeded (10) for directURL")
)

var blobDownloadManager sync.Map

type blobDownload struct {
	Name   string
	Digest string

	Total     int64
	Completed atomic.Int64

	Parts []*blobDownloadPart

	context.CancelFunc
	context context.Context

	done        chan struct{}
	ready       chan struct{}
	err         error
	references  atomic.Int32
	referenceMu sync.Mutex
	disk        *modelDiskReservation
	partialInfo os.FileInfo // file whose extents were used to restore progress
}

type blobDownloadPart struct {
	N         int
	Offset    int64
	Size      int64
	Completed atomic.Int64

	diskWritten int64 // physical high-water mark, owned by this part's worker

	*blobDownload `json:"-"`
}

type jsonBlobDownloadPart struct {
	N         int
	Offset    int64
	Size      int64
	Completed int64
}

const (
	numDownloadParts              = 16
	minDownloadPartSize     int64 = 100 * format.MegaByte
	maxDownloadPartSize     int64 = 1000 * format.MegaByte
	maxDownloadCheckpoints        = 4096
	downloadCheckpointBytes int64 = 16 << 20
)

var downloadStallTimeout = 30 * time.Second

func (p *blobDownloadPart) Name() string {
	return strings.Join([]string{
		p.blobDownload.Name, "partial", strconv.Itoa(p.N),
	}, "-")
}

func (p *blobDownloadPart) StartsAt() int64 {
	return p.Offset + p.Completed.Load()
}

func (p *blobDownloadPart) StopsAt() int64 {
	return p.Offset + p.Size
}

// Prepare runs before disk admission. Keep the established checkpoint
// boundaries for ordinary blobs, but don't allocate billions of parts or
// look up as many files for an implausibly large manifest/HEAD length.
func downloadPartSize(total int64) int64 {
	size := max(minDownloadPartSize, min(total/numDownloadParts, maxDownloadPartSize))
	if total > maxDownloadCheckpoints*maxDownloadPartSize {
		return 1 + (total-1)/maxDownloadCheckpoints
	}
	return size
}

func (b *blobDownload) Prepare(ctx context.Context, requestURL *url.URL, opts *registryOptions) error {
	// The manifest (or HEAD for older manifests) defines the complete blob.
	// A checkpoint can be missing or interrupted independently of its siblings.
	if b.Total == 0 {
		resp, err := makeRequestWithRetry(ctx, http.MethodHead, requestURL, nil, nil, opts)
		if err != nil {
			return err
		}
		defer resp.Body.Close()

		if err := transfer.ValidateBlobLookup(resp, b.Digest, 0); err != nil {
			return err
		}
		b.Total, err = strconv.ParseInt(resp.Header.Get("Content-Length"), 10, 64)
		if err != nil {
			return fmt.Errorf("invalid blob Content-Length: %w", err)
		}
	}
	if b.Total < 0 {
		return errors.New("invalid negative blob size")
	}
	var partialSize int64
	if info, err := os.Lstat(b.Name + "-partial"); err == nil {
		if !info.Mode().IsRegular() {
			return errors.New("partial model blob is not a regular file")
		}
		// A handle-based Stat captures the file identity immediately on
		// Windows. A pathname-only Stat may look it up later, after a swap.
		f, err := os.Open(b.Name + "-partial")
		if err != nil {
			return err
		}
		b.partialInfo, err = f.Stat()
		f.Close()
		if err != nil {
			return err
		}
		partialSize = b.partialInfo.Size()
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	size := downloadPartSize(b.Total)
	for offset := int64(0); offset < b.Total; {
		if err := ctx.Err(); err != nil {
			return err
		}
		part := &blobDownloadPart{blobDownload: b, N: len(b.Parts), Offset: offset, Size: min(size, b.Total-offset)}
		if err := part.restore(partialSize); err != nil {
			return err
		}
		b.Completed.Add(part.Completed.Load())
		b.Parts = append(b.Parts, part)
		offset += part.Size
	}

	if len(b.Parts) > 0 {
		slog.Info(fmt.Sprintf("downloading %s in %d %s part(s)", b.Digest[7:19], len(b.Parts), format.HumanBytes(b.Parts[0].Size)))
	}

	return nil
}

func newBackoff(maxBackoff time.Duration) func(ctx context.Context) error {
	var n int
	return func(ctx context.Context) error {
		if ctx.Err() != nil {
			return ctx.Err()
		}

		n++

		// n^2 backoff timer is a little smoother than the
		// common choice of 2^n.
		d := min(time.Duration(n*n)*10*time.Millisecond, maxBackoff)
		// Randomize the delay between 0.5-1.5 x msec, in order
		// to prevent accidental "thundering herd" problems.
		d = time.Duration(float64(d) * (rand.Float64() + 0.5))
		t := time.NewTimer(d)
		defer t.Stop()
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-t.C:
			return nil
		}
	}
}

func (b *blobDownload) run(ctx context.Context, requestURL *url.URL, opts *registryOptions) error {
	reservation, err := modelTransfersDisk.reserve(ctx, b.Name, max(0, b.Total-b.Completed.Load()))
	if err != nil {
		return err
	}
	defer reservation.close()
	b.disk = reservation
	flags := os.O_RDWR
	if b.partialInfo == nil {
		flags |= os.O_CREATE | os.O_EXCL
	}
	file, err := os.OpenFile(b.Name+"-partial", flags, 0o644)
	if err != nil {
		return err
	}
	defer file.Close()
	opened, err := file.Stat()
	if err != nil {
		return err
	}
	// Do not trust a checkpoint for a different file, or turn a
	// truncated prefix into apparently completed sparse zeroes.
	if before := b.partialInfo; before != nil && (!os.SameFile(before, opened) ||
		before.Size() != opened.Size() || !before.ModTime().Equal(opened.ModTime())) {
		return errors.New("partial model blob changed before resume")
	}
	setSparse(file)

	if err := file.Truncate(b.Total); err != nil {
		return err
	}

	if b.Completed.Load() < b.Total {
		if err := b.downloadParts(ctx, requestURL, opts, file); err != nil {
			return err
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := file.Close(); err != nil {
		return err
	}
	current, err := os.Lstat(file.Name())
	if err != nil {
		return err
	}
	if !current.Mode().IsRegular() || !os.SameFile(opened, current) || current.Size() != b.Total || b.Completed.Load() != b.Total {
		return errors.New("partial model blob changed before publication")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := os.Rename(file.Name(), b.Name); err != nil {
		return err
	}
	// Keep every checkpoint until the complete file is published.
	for _, part := range b.Parts {
		if err := os.Remove(part.Name()); err != nil && !errors.Is(err, os.ErrNotExist) {
			slog.Warn("could not remove completed blob checkpoint", "path", part.Name(), "error", err)
		}
	}
	return nil
}

type blobSource struct {
	client *http.Client
	url    *url.URL
}

func resolveBlobSource(ctx context.Context, original *url.URL, opts *registryOptions) (*blobSource, error) {
	// The request builder may select HTTP for a local registry.
	address := *original
	requestURL := &address
	var registryAuth string
	directURL, err := func() (*url.URL, error) {
		ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
		defer cancel()

		backoff := newBackoff(10 * time.Second)
		for {
			// shallow clone opts to be used in the closure
			// without affecting the outer opts.
			newOpts := new(registryOptions)
			*newOpts = *opts

			newOpts.CheckRedirect = downloadDiscoveryRedirect(requestURL)

			resp, err := makeRequestWithRetry(ctx, http.MethodGet, requestURL, nil, nil, newOpts)
			if err != nil {
				if errors.Is(err, os.ErrNotExist) || errors.Is(err, errUnauthorized) {
					return nil, err
				}
				slog.Warn("failed to get direct URL; backing off and retrying", "err", err)
				if err := backoff(ctx); err != nil {
					return nil, err
				}
				continue
			}
			defer resp.Body.Close()
			switch resp.StatusCode {
			case http.StatusOK:
				// A registry can serve the blob itself, including after a
				// same-origin redirect. Its range requests need the same auth.
				registryAuth = resp.Request.Header.Get("Authorization")
				if resp.Header.Get("Location") == "" {
					return resp.Request.URL, nil
				}
			case http.StatusMovedPermanently, http.StatusFound,
				http.StatusSeeOther, http.StatusTemporaryRedirect, http.StatusPermanentRedirect:
			default:
				return nil, fmt.Errorf("unexpected status code %d", resp.StatusCode)
			}
			loc, err := resp.Location()
			if err != nil {
				return nil, err
			}
			if err := transfer.ValidateRedirectTarget(ctx, loc, requestURL.String(), opts.Insecure); err != nil {
				return nil, err
			}
			return loc, nil
		}
	}()
	if err != nil {
		return nil, err
	}

	var client *http.Client
	if sameRegistryOrigin(directURL, requestURL) {
		client = transfer.NewRegistryBlobClient(requestURL.String(), opts.Insecure, registryAuth)
	} else {
		client = transfer.NewRedirectClient(requestURL.String(), opts.Insecure)
	}
	return &blobSource{client: client, url: directURL}, nil
}

func (b *blobDownload) downloadParts(ctx context.Context, requestURL *url.URL, opts *registryOptions, file *os.File) error {
	initial, err := resolveBlobSource(ctx, requestURL, opts)
	if err != nil {
		return err
	}
	defer initial.client.CloseIdleConnections()
	g, inner := errgroup.WithContext(ctx)
	// All parts of a large file can hit the same expired storage URL.
	// Refresh through the original registry once, under the same redirect
	// policy. Leave other transfers running and never replay a denied refresh.
	var current atomic.Pointer[blobSource]
	current.Store(initial)
	renew := sync.OnceValues(func() (*blobSource, error) {
		src, err := resolveBlobSource(inner, requestURL, opts)
		if err == nil {
			current.Store(src)
		}
		return src, err
	})
	defer func() {
		if src := current.Load(); src != initial {
			src.client.CloseIdleConnections()
		}
	}()
	g.SetLimit(numDownloadParts)
	for i := range b.Parts {
		if inner.Err() != nil {
			break
		}
		part := b.Parts[i]
		part.diskWritten = part.Completed.Load()
		if part.Completed.Load() == part.Size {
			continue
		}

		g.Go(func() error {
			var err error
			for try := 0; try < maxRetries; try++ {
				start := part.Completed.Load()
				var w io.Writer = io.NewOffsetWriter(file, part.StartsAt())
				if b.disk != nil {
					w = &modelDiskWriter{writer: w, reservation: b.disk, part: part, position: part.Completed.Load()}
				}
				src := current.Load()
				err = b.downloadChunk(inner, src.client, src.url, w, part)
				switch {
				case errors.Is(err, errBlobAccess):
					if src != initial {
						return err
					}
					if _, refreshErr := renew(); refreshErr != nil {
						return refreshErr
					}
					try-- // refresh does not count as a transfer failure
					continue
				case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded), errors.Is(err, syscall.ENOSPC), imagegen.IsDiskSpaceError(err), errors.Is(err, transfer.ErrInvalidDownloadRange), errors.Is(err, errDownloadCheckpoint):
					// Do not retry cancellation, disk exhaustion or a response that
					// cannot safely advance this byte range.
					return err
				case errors.Is(err, errPartStalled):
					slog.Info("download part stalled", "digest", b.Digest, "part", part.N, "attempt", try+1)
					// A slow but advancing connection may keep resuming.
					// Repeated stalls at the same byte must exhaust the budget.
					if part.Completed.Load() > start {
						try = -1
					}
					continue
				case err != nil:
					if try+1 == maxRetries {
						break
					}
					sleep := time.Second * time.Duration(math.Pow(2, float64(try)))
					slog.Info(fmt.Sprintf("%s part %d attempt %d failed: %v, retrying in %s", b.Digest[7:19], part.N, try, err, sleep))
					timer := time.NewTimer(sleep)
					select {
					case <-inner.Done():
						timer.Stop()
						return inner.Err()
					case <-timer.C:
					}
					continue
				default:
					return nil
				}
			}

			return fmt.Errorf("%w: %w", errMaxRetriesExceeded, err)
		})
	}

	if err := g.Wait(); err != nil {
		return err
	}
	return ctx.Err()
}

// downloadDiscoveryRedirect follows only redirects within the original
// registry origin. A new scheme, host, or port must first pass the redirect
// target policy before the blob downloader makes another request.
func downloadDiscoveryRedirect(base *url.URL) func(*http.Request, []*http.Request) error {
	return func(req *http.Request, via []*http.Request) error {
		if len(via) > 10 {
			return errMaxRedirectsExceeded
		}
		if err := transfer.ValidateRedirectScheme(req.URL, base.String()); err != nil {
			return err
		}
		if sameRegistryOrigin(req.URL, base) {
			return nil
		}
		return http.ErrUseLastResponse
	}
}

func sameRegistryOrigin(a, b *url.URL) bool {
	if a == nil || b == nil || a.Scheme != b.Scheme || !strings.EqualFold(a.Hostname(), b.Hostname()) {
		return false
	}
	port := func(u *url.URL) string {
		if p := u.Port(); p != "" {
			return p
		}
		if u.Scheme == "https" {
			return "443"
		}
		return "80"
	}
	return port(a) == port(b)
}

var errBlobAccess = errors.New("blob storage denied access")

func (b *blobDownload) downloadChunk(ctx context.Context, client *http.Client, requestURL *url.URL, w io.Writer, part *blobDownloadPart) error {
	small := 0
	for {
		before := part.Completed.Load()
		if err := b.downloadRange(ctx, client, requestURL, w, part); err != nil {
			return err
		}
		after := part.Completed.Load()
		if after == part.Size {
			return nil
		}
		// Permit capped HTTP ranges without letting a server turn a large
		// download into millions of one-byte requests. Keep the checkpoint.
		if after-before < 64<<10 {
			small++
			if after <= before || small >= 8 {
				return fmt.Errorf("%w: repeated tiny ranges, resume is available", transfer.ErrInvalidDownloadRange)
			}
		} else {
			small = 0
		}
	}
}

func (b *blobDownload) downloadRange(ctx context.Context, client *http.Client, requestURL *url.URL, w io.Writer, part *blobDownloadPart) error {
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, requestURL.String(), nil)
	if err != nil {
		return err
	}
	req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", part.StartsAt(), part.StopsAt()-1))
	// Cover connection setup and headers separately from the body. Do not
	// count slow local writes and checkpoint saves as a stalled connection.
	headerTimer := time.AfterFunc(downloadStallTimeout, func() { cancel(errPartStalled) })
	resp, err := client.Do(req)
	if !headerTimer.Stop() {
		if err == nil {
			_ = resp.Body.Close()
		}
		<-ctx.Done()
		return context.Cause(ctx)
	}
	if err != nil {
		return err
	}
	defer streamio.CloseOnCancel(ctx, resp.Body)()
	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden {
		return fmt.Errorf("%w: HTTP %d", errBlobAccess, resp.StatusCode)
	}
	start := part.StartsAt()
	// A registry without Range support can replay a single-part blob on
	// resume. Validate the entire response and discard the repeated prefix
	// without writing or crediting it again. Keep multipart ranges strict.
	if resp.StatusCode == http.StatusOK && part.Offset == 0 && part.Size == b.Total &&
		len(resp.Header.Values("Content-Range")) == 0 {
		start = 0
	}
	span, err := transfer.DownloadResponseSize(resp, start, part.StopsAt()-start, b.Total)
	if err != nil {
		return err
	}
	remaining := span - (part.StartsAt() - start)
	// Remember errors returned with the last replayed byte (CopyN may
	// suppress them) and bound empty reads across all three phases.
	reader := &streamio.IdleReader{Ctx: ctx, Cancel: cancel, Source: resp.Body, Timeout: downloadStallTimeout, Cause: errPartStalled}
	body := &streamio.Reader{Reader: reader}
	if replay := part.StartsAt() - start; replay > 0 {
		if _, err := io.CopyN(io.Discard, body, replay); err != nil {
			return err
		}
	}

	progress := &downloadProgressWriter{writer: w, part: part}
	n, err := io.Copy(progress, io.LimitReader(body, remaining))
	if n < remaining && err == nil {
		err = io.EOF
	}
	if n == remaining {
		// CopyN suppresses errors at exactly the requested length. A
		// chunked reply must also finish cleanly at this boundary. Never
		// write the extra byte into the adjacent worker's range.
		if err == nil && resp.ContentLength < 0 {
			var extra [1]byte
			if got, tailErr := io.ReadFull(body, extra[:]); got > 0 {
				err = fmt.Errorf("%w: body exceeds requested byte range", transfer.ErrInvalidDownloadRange)
			} else if tailErr != io.EOF {
				err = tailErr
			}
		}
		if err != nil {
			b.Completed.Add(-n)
			// A malformed ending invalidates this attempt, including
			// any intermediate checkpoint saved during the copy.
			if progress.checkpointed {
				if restoreErr := part.checkpoint(); restoreErr != nil {
					return errors.Join(err, fmt.Errorf("%w: %w", errDownloadCheckpoint, restoreErr))
				}
			}
			return err
		}
	}
	if n > 0 {
		// The range was validated before copying. Even after a connection
		// reset the prefix accepted by the file writer can be resumed.
		part.Completed.Add(n)
		if err := part.checkpoint(); err != nil {
			return fmt.Errorf("%w: %w", errDownloadCheckpoint, err)
		}
	}
	return err
}

type downloadProgressWriter struct {
	writer       io.Writer
	part         *blobDownloadPart
	written      int64
	checkpointed bool
}

func (w *downloadProgressWriter) Write(p []byte) (int, error) {
	n, err := w.writer.Write(p)
	if n > 0 {
		w.part.blobDownload.Completed.Add(int64(n))
		// A single response can span a gigabyte. Save accepted prefixes
		// across process restarts, but only checkpoint the last byte once
		// the response ending has been validated by downloadChunk.
		before := w.part.Completed.Load() + w.written
		w.written += int64(n)
		after := before + int64(n)
		if err == nil && after < w.part.Size && before/downloadCheckpointBytes != after/downloadCheckpointBytes {
			if saveErr := w.part.checkpointAt(after); saveErr != nil {
				return n, fmt.Errorf("%w: %w", errDownloadCheckpoint, saveErr)
			}
			w.checkpointed = true
		}
	}
	return n, err
}

func (part *blobDownloadPart) restore(partialSize int64) error {
	path := part.Name()
	info, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() {
		return errors.New("blob download checkpoint is not a regular file")
	}
	// A checkpoint contains four integers. A damaged file must not make
	// resuming a download allocate memory proportional to its size.
	const maxCheckpointBytes = 4 << 10
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	data, err := io.ReadAll(io.LimitReader(f, maxCheckpointBytes+1))
	f.Close()
	if err != nil {
		return err
	}
	var saved jsonBlobDownloadPart
	if len(data) <= maxCheckpointBytes && json.Unmarshal(data, &saved) == nil && saved.N == part.N && saved.Offset == part.Offset &&
		saved.Size == part.Size && saved.Completed >= 0 && saved.Completed <= part.Size {
		available := max(0, partialSize-part.Offset)
		part.Completed.Store(min(saved.Completed, available))
		if saved.Completed <= available {
			return nil
		}
		if available > 0 {
			return part.checkpoint()
		}
	}
	// Clear stale progress before run grows the sparse file to its full size.
	return os.Remove(path)
}

func (part *blobDownloadPart) checkpoint() error {
	return part.checkpointAt(part.Completed.Load())
}

func (part *blobDownloadPart) checkpointAt(completed int64) error {
	path := part.Name()
	file, err := os.CreateTemp(filepath.Dir(path), filepath.Base(path)+".*.tmp")
	if err != nil {
		return err
	}
	defer os.Remove(file.Name())
	err = json.NewEncoder(file).Encode(jsonBlobDownloadPart{N: part.N, Offset: part.Offset, Size: part.Size, Completed: completed})
	closeErr := file.Close()
	if err != nil || closeErr != nil {
		return errors.Join(err, closeErr)
	}
	return os.Rename(file.Name(), path)
}

func (b *blobDownload) acquire() bool {
	b.referenceMu.Lock()
	defer b.referenceMu.Unlock()
	if b.context != nil && b.context.Err() != nil {
		return false
	}
	b.references.Add(1)
	return true
}

func (b *blobDownload) release() {
	b.referenceMu.Lock()
	defer b.referenceMu.Unlock()
	if b.references.Add(-1) == 0 && b.CancelFunc != nil {
		b.CancelFunc()
	}
}

func (b *blobDownload) Wait(ctx context.Context, fn func(api.ProgressResponse)) error {
	// Small and resumed downloads can finish before the first timer tick.
	last := int64(-1)
	report := func() {
		if fn != nil {
			last = b.Completed.Load()
			fn(api.ProgressResponse{
				Status: fmt.Sprintf("pulling %s", b.Digest[7:19]),
				Digest: b.Digest, Total: b.Total, Completed: last,
			})
		}
	}
	finish := func() error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if b.err == nil && last != b.Completed.Load() {
			report()
			return ctx.Err()
		}
		return b.err
	}
	// Prepare mutates Total and Parts. Do not read progress until it has
	// published its result; preparation errors complete done for every waiter.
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
			report()
		case <-ctx.Done():
			return ctx.Err()
		}
	}
}

type downloadOpts struct {
	pinnedSource *url.URL
	n            model.Name
	digest       string
	size         int64
	regOpts      *registryOptions
	fn           func(api.ProgressResponse)
}

// downloadBlob downloads a blob from the registry and stores it in the blobs directory
func downloadBlob(ctx context.Context, opts downloadOpts) (cacheHit bool, _ error) {
	if err := ctx.Err(); err != nil {
		return false, err
	}
	if opts.digest == "" {
		return false, fmt.Errorf("%s: %s", opts.n.DisplayNamespaceModel(), "digest is empty")
	}
	if opts.size < 0 {
		return false, errors.New("invalid negative blob size")
	}

	fp, err := manifest.BlobsPath(opts.digest)
	if err != nil {
		return false, err
	}

	// Manifest and filename spellings share a partial file. On Windows
	// differing hex case also refers to the same file. Keep the original
	// registry URL and progress digest while sharing exactly one writer.
	key := strings.Replace(opts.digest, "-", ":", 1)
	if runtime.GOOS == "windows" {
		key = strings.ToLower(key)
	}
	for {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		// A transfer we waited for may have completed while its context was
		// closing. Recheck the published blob before starting another download.
		fi, err := os.Stat(fp)
		switch {
		case errors.Is(err, os.ErrNotExist):
		case err != nil:
			return false, err
		case !fi.Mode().IsRegular():
			return false, fmt.Errorf("blob path is not a regular file: %s", fp)
		case opts.size == 0 || fi.Size() == opts.size:
			pending, err := blobVerificationPending(opts.digest)
			if err != nil {
				return false, err
			}
			if opts.fn != nil {
				opts.fn(api.ProgressResponse{Status: fmt.Sprintf("pulling %s", opts.digest[7:19]),
					Digest: opts.digest, Total: fi.Size(), Completed: fi.Size()})
			}
			if err := ctx.Err(); err != nil {
				return false, err
			}
			return !pending, nil
		default:
			// A stale manifest can advertise a different length for a valid
			// shared blob. Only replace it if its contents actually mismatch.
			err := verifyBlobContext(ctx, opts.digest)
			if err == nil {
				return false, fmt.Errorf("manifest size %d conflicts with verified blob size %d for %s", opts.size, fi.Size(), opts.digest)
			}
			if !errors.Is(err, errDigestMismatch) && !errors.Is(err, os.ErrNotExist) {
				return false, err
			}
		}
		shared, cancel := context.WithCancel(context.Background())
		candidate := &blobDownload{Name: fp, Digest: opts.digest, Total: opts.size, context: shared,
			CancelFunc: cancel, done: make(chan struct{}), ready: make(chan struct{})}
		// Own the first reference before publishing, so cancellation cannot
		// race startup and leave a background transfer without any consumers.
		candidate.acquire()
		data, loaded := blobDownloadManager.LoadOrStore(key, candidate)
		download := data.(*blobDownload)
		if loaded {
			cancel()
			if !download.acquire() {
				select {
				case <-ctx.Done():
					return false, ctx.Err()
				case <-download.done:
					continue
				}
			}
		} else {
			// Other consumers may have joined since LoadOrStore. Only release
			// can cancel the worker on behalf of a departing caller. Copy the
			// mutable token and URL before the worker outlives this caller.
			var sharedOpts registryOptions
			if opts.regOpts != nil {
				sharedOpts = *opts.regOpts
			}
			requestURL := opts.n.BaseURL().JoinPath("v2", opts.n.DisplayNamespaceModel(), "blobs", opts.digest)
			if opts.pinnedSource != nil {
				source := *opts.pinnedSource
				requestURL = &source
			}
			go func() {
				defer close(download.done)
				defer blobDownloadManager.CompareAndDelete(key, download)
				defer download.CancelFunc()
				// A previous owner can publish between Stat and LoadOrStore.
				// Let the caller verify that file instead of replacing it.
				if fi, err := os.Stat(fp); err == nil && fi.Mode().IsRegular() && (opts.size == 0 || fi.Size() == opts.size) {
					download.Total = fi.Size()
					download.Completed.Store(fi.Size())
					return
				}
				if download.err = markBlobVerificationPending(opts.digest); download.err != nil {
					return
				}
				if download.err = download.Prepare(shared, requestURL, &sharedOpts); download.err != nil {
					return
				}
				close(download.ready)
				download.err = download.run(shared, requestURL, &sharedOpts)
			}()
		}
		defer download.release()
		if err := download.Wait(ctx, opts.fn); err != nil {
			return false, err
		}
		// Consumers of a shared transfer may have different manifests.
		if opts.size > 0 && opts.size != download.Total {
			return false, fmt.Errorf("manifest size %d conflicts with download size %d for %s", opts.size, download.Total, opts.digest)
		}
		return false, nil
	}
}
