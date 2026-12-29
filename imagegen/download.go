package imagegen

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/internal/filesnapshot"
	"github.com/ollama/ollama/internal/streamio"
)

var installSlot = func() chan struct{} { c := make(chan struct{}, 1); c <- struct{}{}; return c }()
var downloadClient = &http.Client{Timeout: 12 * time.Hour, Transport: &http.Transport{Proxy: http.ProxyFromEnvironment, ResponseHeaderTimeout: 45 * time.Second}}

func Install(ctx context.Context, modelsDir, recipeID string, includeVision bool, progress func(DownloadProgress)) (Bundle, error) {
	for _, recipe := range Recipes() {
		if recipe.ID == recipeID {
			return installRecipe(ctx, modelsDir, recipe, includeVision, downloadClient, "https://huggingface.co", progress)
		}
	}
	return Bundle{}, errors.New("unknown image pipeline recipe")
}

func installRecipe(ctx context.Context, modelsDir string, recipe Recipe, includeVision bool, client *http.Client, base string, progress func(DownloadProgress)) (Bundle, error) {
	if err := validateWritePath(modelsDir); err != nil {
		return Bundle{}, err
	}
	select {
	case <-ctx.Done():
		return Bundle{}, ctx.Err()
	case <-installSlot:
	}
	defer func() { installSlot <- struct{}{} }()
	directory := filepath.Join(modelsDir, recipe.ID)
	if err := validateWritePath(directory); err != nil {
		return Bundle{}, err
	}
	release, err := reserveBundle(directory)
	if err != nil {
		return Bundle{}, err
	}
	defer release()
	if err := ctx.Err(); err != nil {
		return Bundle{}, err
	}
	if err := os.MkdirAll(directory, 0700); err != nil {
		return Bundle{}, err
	}
	manifest := filepath.Join(directory, ManifestName)
	existing, err := readBundle(manifest)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return Bundle{}, fmt.Errorf("cannot update existing image manifest: %w", err)
	}
	if err == nil {
		if existing.ID != recipe.ID || existing.RecipeID != recipe.ID {
			return Bundle{}, errors.New("an imported image pipeline already uses this recipe id")
		}
		refreshBundle(&existing)
	}
	b := Bundle{ID: recipe.ID, Name: recipe.Name, RecipeID: recipe.ID, Directory: directory, Profile: recipe.DefaultProfile}
	for _, c := range recipe.Components {
		if !c.Required && !includeVision {
			// Refreshing the base weights is not an uninstall. Preserve an
			// already verified optional projector without requesting a new one.
			for _, previous := range existing.Components {
				if previous.Ready && previous.Component == c && sameComponentPath(previous.Path, filepath.Join(directory, c.Role, filepath.Base(c.Filename))) {
					b.Components = append(b.Components, previous)
					break
				}
			}
			continue
		}
		b.Components = append(b.Components, InstalledComponent{Component: c, Path: filepath.Join(directory, c.Role, filepath.Base(c.Filename))})
	}
	// Count existing files toward free space even before verifying them.
	refreshBundleState(&b, false)
	var remaining int64
	for _, component := range b.Components {
		if component.Ready {
			continue
		}
		needed := component.Size
		if info, err := os.Stat(component.Path + ".part"); err == nil && info.Size() >= 0 && info.Size() <= needed {
			needed -= info.Size()
		}
		if needed < 0 || needed > (1<<62)-remaining {
			return b, errors.New("invalid image pipeline download size")
		}
		remaining += needed
	}
	if err := CheckDiskSpace(ctx, directory, remaining); err != nil {
		return b, err
	}
	// Expose missing files for resumption, but never advertise a new set of
	// local files as ready before hashing or replace a working pipeline early.
	if !existing.Ready && !b.Ready {
		if err := writeBundle(manifest, b); err != nil {
			return b, err
		}
	}
	for i, c := range b.Components {
		callback := func(v DownloadProgress) {
			v.Role = c.Role
			v.Filename = c.Filename
			v.FileIndex = i + 1
			v.FileCount = len(b.Components)
			if progress != nil {
				progress(v)
			}
		}
		if err := downloadComponent(ctx, client, base, c, callback); err != nil {
			refreshBundleState(&b, true)
			return b, fmt.Errorf("%s: %w", c.Role, err)
		}
	}
	refreshBundleState(&b, true)
	if !b.Ready {
		return b, fmt.Errorf("incomplete image pipeline: %s", strings.Join(b.Missing, "; "))
	}
	if err := ctx.Err(); err != nil {
		return b, err
	}
	if err := writeBundle(manifest, b); err != nil {
		return b, err
	}
	return b, nil
}

type receipt struct {
	SHA256   string `json:"sha256"`
	Size     int64  `json:"size"`
	Modified int64  `json:"modified"`
	Stamp    string `json:"stamp,omitempty"`
}

func downloadComponent(ctx context.Context, client *http.Client, base string, c InstalledComponent, progress func(DownloadProgress)) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := validateWritePath(c.Path); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(c.Path), 0700); err != nil {
		return err
	}
	emit := func(phase, message string, n int64) {
		if progress != nil {
			progress(DownloadProgress{Phase: phase, Message: message, Completed: n, Total: c.Size})
		}
	}
	if existing, err := filesnapshot.Stat(c.Path); err == nil {
		if err := validateBundleComponent(c); err != nil {
			return fmt.Errorf("existing component: %w", err)
		}
		if c.matchesReceipt(true) {
			emit("completed", "Component already verified", c.Size)
			return ctx.Err()
		}
		emit("verifying", "Verifying existing component", 0)
		if err := VerifyComponentFile(ctx, c.Path, c.Size, c.SHA256, func(n int64) { emit("verifying", "Verifying existing component", n) }); err != nil {
			return fmt.Errorf("existing component: %w", err)
		}
		if err := writeReceipt(c, existing); err != nil {
			return err
		}
		emit("completed", "Component verified", c.Size)
		return ctx.Err()
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	part := c.Path + ".part"
	var offset int64
	info, err := os.Lstat(part)
	if err == nil {
		if !info.Mode().IsRegular() || info.Size() > c.Size {
			return errors.New("invalid partial component size")
		}
		info, err = filesnapshot.Capture(part, info)
		if err != nil {
			return err
		}
		offset = info.Size()
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if offset < c.Size {
		parts := strings.Split(c.Repo, "/")
		if len(parts) != 2 || c.Revision == "" {
			return errors.New("invalid pinned model repository")
		}
		address := strings.TrimRight(base, "/") + "/" + url.PathEscape(parts[0]) + "/" + url.PathEscape(parts[1]) + "/resolve/" + url.PathEscape(c.Revision) + "/" + strings.Join(escapeParts(c.Filename), "/")
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, address, nil)
		if err != nil {
			return err
		}
		if req.URL.Scheme == "https" && req.URL.Hostname() == "huggingface.co" && req.URL.Port() == "" {
			token, _ := ctx.Value(downloadTokenKey{}).(string)
			if token == "" {
				token = os.Getenv("HF_TOKEN")
			}
			if token != "" {
				// net/http can forward a request header to subdomains on
				// redirect. Attach credentials only to the exact origin on
				// each round trip, without changing the shared client.
				authorized := *client
				next := authorized.Transport
				if next == nil {
					next = http.DefaultTransport
				}
				authorized.Transport = credentialTransport{next: next, token: token}
				client = &authorized
			}
		}
		// Preserve the client's overall deadline across capped responses.
		if client.Timeout > 0 {
			rangeCtx, cancel := context.WithTimeout(ctx, client.Timeout)
			defer cancel()
			req = req.WithContext(rangeCtx)
		}
		buffer := make([]byte, min(c.Size-offset, 1<<20))
		smallRanges := 0
		for offset < c.Size {
			if err := CheckDiskSpace(req.Context(), part, c.Size-offset); err != nil {
				return err
			}
			next, err := appendComponentRange(client, req.Clone(req.Context()), c, info, buffer, emit)
			if err != nil {
				if offset > 0 {
					return fmt.Errorf("component resume failed: %w", err)
				}
				return err
			}
			// Do not generate a storm of tiny requests for multi-GiB weights.
			if next.Size() < c.Size && next.Size()-offset < 64<<10 {
				smallRanges++
				if smallRanges >= 8 {
					return errors.New("download server repeatedly returned tiny ranges; resume is available")
				}
			} else {
				smallRanges = 0
			}
			info, offset = next, next.Size()
		}
	}
	emit("verifying", "Verifying component SHA256", 0)
	if !samePartialComponent(part, info) {
		return errors.New("partial component changed before verification")
	}
	if err := VerifyComponentFile(ctx, part, c.Size, c.SHA256, func(n int64) { emit("verifying", "Verifying component SHA256", n) }); err != nil {
		if errors.Is(err, errComponentChecksum) && samePartialComponent(part, info) {
			_ = os.Remove(part)
		}
		return err
	}
	if err := validateBundleComponentAt(c, part); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if !samePartialComponent(part, info) {
		return errors.New("partial component changed before publication")
	}
	if err := publishOutput(part, c.Path); err != nil {
		return err
	}
	if err := writeReceipt(c, info); err != nil {
		return err
	}
	emit("completed", "Component verified", c.Size)
	return ctx.Err()
}

const componentReadTimeout = 2 * time.Minute

var errComponentStalled = fmt.Errorf("component download stalled for %s; resume is available", componentReadTimeout)

// Installers share one slot. A connection stuck after headers must not
// block every other installation for the entire multi-hour client timeout.
type componentBody struct {
	ctx    context.Context
	cancel context.CancelCauseFunc
	src    io.Reader
	timer  *time.Timer
}

func (b *componentBody) Read(p []byte) (int, error) {
	if err := b.ctx.Err(); err != nil {
		return 0, err
	}
	// Arm only around the read. Disk flushes, verification and callbacks
	// never count as network inactivity. Reuse one timer for the whole body.
	if b.timer == nil {
		b.timer = time.AfterFunc(componentReadTimeout, func() { b.cancel(errComponentStalled) })
	} else {
		b.timer.Reset(componentReadTimeout)
	}
	n, err := streamio.ReadSome(b.src, p)
	if !b.timer.Stop() {
		<-b.ctx.Done() // never rearm a timer whose callback is already running
	}
	if cancelled := b.ctx.Err(); cancelled != nil {
		if context.Cause(b.ctx) == errComponentStalled {
			return 0, errComponentStalled
		}
		return 0, cancelled
	}
	return n, err
}

// Close every response before the next request or the potentially long SHA-256
// pass. Only a complete, contiguous advertised span can advance the loop.
func appendComponentRange(client *http.Client, req *http.Request, c InstalledComponent, previous os.FileInfo, buffer []byte, emit func(string, string, int64)) (os.FileInfo, error) {
	ctx, cancel := context.WithCancelCause(req.Context())
	defer cancel(nil)
	part := c.Path + ".part"
	var offset int64
	if previous != nil {
		offset = previous.Size()
	}
	if offset > 0 {
		req.Header.Set("Range", "bytes="+strconv.FormatInt(offset, 10)+"-")
	}
	response, err := client.Do(req.WithContext(ctx))
	if err != nil {
		var requestError *url.Error
		if errors.As(err, &requestError) {
			return nil, fmt.Errorf("component network request failed: %w", requestError.Err)
		}
		return nil, err
	}
	defer streamio.CloseOnCancel(ctx, response.Body)()
	endExclusive := c.Size
	start := offset
	ranges := response.Header.Values("Content-Range")
	if response.StatusCode == http.StatusOK {
		if len(ranges) != 0 {
			return nil, errors.New("unexpected Content-Range on a complete response")
		}
		start = 0
	} else if response.StatusCode == http.StatusPartialContent {
		// Some servers cap open-ended ranges. Retain a valid contiguous
		// chunk, but never accept data past the advertised end.
		if len(ranges) != 1 {
			return nil, errors.New("expected exactly one Content-Range for a partial response")
		}
		header := strings.TrimSpace(ranges[0])
		var first, last, total int64
		if _, err := fmt.Sscanf(strings.ToLower(header), "bytes %d-%d/%d", &first, &last, &total); err != nil ||
			first != offset || last < first || last >= c.Size || total != c.Size ||
			!strings.EqualFold(header, fmt.Sprintf("bytes %d-%d/%d", first, last, total)) {
			return nil, errors.New("download server returned an inconsistent Content-Range")
		}
		endExclusive = last + 1
	} else {
		return nil, fmt.Errorf("component download returned HTTP %d; check repository access", response.StatusCode)
	}
	if response.ContentLength >= 0 && response.ContentLength != endExclusive-start {
		return nil, errors.New("download server returned an inconsistent Content-Length")
	}
	body := &componentBody{ctx: ctx, cancel: cancel, src: response.Body}
	if start < offset {
		// A server ignoring Range sends the pinned object from byte 0.
		// Preserve the existing prefix even when this reply is interrupted.
		emit("downloading", "Server restarted transfer; skipping saved bytes", offset)
		if _, err := io.CopyN(io.Discard, body, offset-start); err != nil {
			return nil, fmt.Errorf("download interrupted before reaching saved bytes: %w", err)
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// The request may have waited for a long time. Never create a
	// sparse prefix or write over a concurrent transfer's progress.
	flags := os.O_WRONLY | os.O_APPEND
	if previous == nil {
		flags |= os.O_CREATE | os.O_EXCL
	}
	file, err := os.OpenFile(part, flags, 0600)
	if err != nil {
		return nil, err
	}
	if previous != nil {
		current, statErr := file.Stat()
		if statErr != nil || !filesnapshot.Same(previous, current) {
			file.Close()
			return nil, errors.New("partial component changed while waiting for download")
		}
	}
	emit("downloading", "Downloading component", offset)
	total := offset
	last := time.Now()
	lastSpaceCheck := last
	for {
		n, readErr := body.Read(buffer)
		if n > 0 {
			if time.Since(lastSpaceCheck) >= time.Second {
				if err := CheckDiskSpace(ctx, part, c.Size-total); err != nil {
					file.Close()
					return nil, err
				}
				lastSpaceCheck = time.Now()
			}
			if int64(n) > endExclusive-total {
				file.Close()
				return nil, errors.New("download exceeded the declared range or component size")
			}
			written, err := file.Write(buffer[:n])
			total += int64(written)
			if err != nil {
				file.Close()
				return nil, err
			}
			if time.Since(last) > 250*time.Millisecond {
				emit("downloading", "Downloading component", total)
				last = time.Now()
			}
		}
		if readErr == io.EOF {
			break
		}
		if readErr != nil {
			file.Close()
			return nil, readErr
		}
	}
	if err := file.Sync(); err != nil {
		file.Close()
		return nil, err
	}
	written, statErr := file.Stat()
	if err := file.Close(); err != nil {
		return nil, err
	}
	if statErr != nil {
		return nil, statErr
	}
	if total != endExclusive {
		return nil, errors.New("download interrupted before the expected size; resume is available")
	}
	// Windows may only finalize the modification time on close. Keep
	// the original handle identity while sampling the settled metadata.
	info, err := filesnapshot.Stat(part)
	if err != nil || !os.SameFile(written, info) || written.Size() != total || info.Size() != total {
		return nil, errors.New("partial component changed during download")
	}
	return info, nil
}

func escapeParts(path string) []string {
	parts := strings.Split(path, "/")
	for i := range parts {
		parts[i] = url.PathEscape(parts[i])
	}
	return parts
}
func samePartialComponent(path string, expected os.FileInfo) bool {
	current, err := os.Lstat(path)
	return err == nil && filesnapshot.Same(expected, current)
}

func writeReceipt(c InstalledComponent, verified os.FileInfo) error {
	file, err := os.Open(c.Path)
	if err != nil {
		return err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return err
	}
	if !filesnapshot.Same(verified, info) || info.Size() != c.Size {
		return errors.New("component changed before recording verification")
	}
	stamp, _ := conditioningFileStamp(file, info)
	data, err := json.Marshal(receipt{SHA256: c.SHA256, Size: c.Size, Modified: info.ModTime().UnixNano(), Stamp: stamp})
	if err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(c.Path), ".verified-")
	if err != nil {
		return err
	}
	name := f.Name()
	defer os.Remove(name)
	if _, err = f.Write(data); err == nil {
		err = f.Sync()
	}
	if err != nil {
		f.Close()
		return err
	}
	if err = f.Close(); err != nil {
		return err
	}
	return os.Rename(name, c.Path+".verified.json")
}
