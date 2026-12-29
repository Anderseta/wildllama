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
	if _, err := os.Stat(c.Path); err == nil {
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
		if err := writeReceipt(c); err != nil {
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
		offset = info.Size()
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if offset < c.Size {
		if err := CheckDiskSpace(ctx, part, c.Size-offset); err != nil {
			return err
		}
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
		if offset > 0 {
			req.Header.Set("Range", "bytes="+strconv.FormatInt(offset, 10)+"-")
		}
		response, err := client.Do(req)
		if err != nil {
			var requestError *url.Error
			if errors.As(err, &requestError) {
				return fmt.Errorf("component network request failed: %w", requestError.Err)
			}
			return err
		}
		defer response.Body.Close()
		endExclusive := c.Size
		start := offset
		if response.StatusCode == http.StatusOK {
			start = 0
		} else if response.StatusCode == http.StatusPartialContent {
			// Some servers cap open-ended ranges. Retain a valid contiguous
			// chunk, but never accept data past the advertised end.
			header := strings.TrimSpace(response.Header.Get("Content-Range"))
			var first, last, total int64
			if _, err := fmt.Sscanf(strings.ToLower(header), "bytes %d-%d/%d", &first, &last, &total); err != nil ||
				first != offset || last < first || last >= c.Size || total != c.Size ||
				!strings.EqualFold(header, fmt.Sprintf("bytes %d-%d/%d", first, last, total)) {
				return errors.New("download server returned an inconsistent Content-Range")
			}
			endExclusive = last + 1
		} else {
			return fmt.Errorf("component download returned HTTP %d; check repository access", response.StatusCode)
		}
		if response.ContentLength >= 0 && response.ContentLength != endExclusive-start {
			return errors.New("download server returned an inconsistent Content-Length")
		}
		if start < offset {
			// A server ignoring Range sends the pinned object from byte 0.
			// Preserve the existing prefix even when this reply is interrupted.
			emit("downloading", "Server restarted transfer; skipping saved bytes", offset)
			if _, err := io.CopyN(io.Discard, response.Body, offset-start); err != nil {
				return fmt.Errorf("download interrupted before reaching saved bytes: %w", err)
			}
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		// The request may have waited for a long time. Never create a
		// sparse prefix or write over a concurrent transfer's progress.
		flags := os.O_WRONLY | os.O_APPEND
		if info == nil {
			flags |= os.O_CREATE | os.O_EXCL
		}
		file, err := os.OpenFile(part, flags, 0600)
		if err != nil {
			return err
		}
		if info != nil {
			current, statErr := file.Stat()
			if statErr != nil || !os.SameFile(info, current) || current.Size() != offset || !current.ModTime().Equal(info.ModTime()) {
				file.Close()
				return errors.New("partial component changed while waiting for download")
			}
		}
		emit("downloading", "Downloading component", offset)
		buffer := make([]byte, max(1, min(c.Size-offset, 1<<20)))
		total := offset
		last := time.Now()
		lastSpaceCheck := time.Now()
		for {
			n, readErr := response.Body.Read(buffer)
			if n > 0 {
				if time.Since(lastSpaceCheck) >= time.Second {
					if err := CheckDiskSpace(ctx, part, c.Size-total); err != nil {
						file.Close()
						return err
					}
					lastSpaceCheck = time.Now()
				}
				if int64(n) > endExclusive-total {
					file.Close()
					return errors.New("download exceeded the declared range or component size")
				}
				written, err := file.Write(buffer[:n])
				total += int64(written)
				if err != nil {
					file.Close()
					return err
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
				return readErr
			}
			if err := ctx.Err(); err != nil {
				file.Close()
				return err
			}
		}
		if err := file.Sync(); err != nil {
			file.Close()
			return err
		}
		if err := file.Close(); err != nil {
			return err
		}
		if total != c.Size {
			return errors.New("download interrupted before the expected size; resume is available")
		}
	}
	emit("verifying", "Verifying component SHA256", 0)
	if err := VerifyComponentFile(ctx, part, c.Size, c.SHA256, func(n int64) { emit("verifying", "Verifying component SHA256", n) }); err != nil {
		if errors.Is(err, errComponentChecksum) {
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
	if err := publishOutput(part, c.Path); err != nil {
		return err
	}
	if err := writeReceipt(c); err != nil {
		return err
	}
	emit("completed", "Component verified", c.Size)
	return ctx.Err()
}
func escapeParts(path string) []string {
	parts := strings.Split(path, "/")
	for i := range parts {
		parts[i] = url.PathEscape(parts[i])
	}
	return parts
}
func writeReceipt(c InstalledComponent) error {
	file, err := os.Open(c.Path)
	if err != nil {
		return err
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil {
		return err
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
