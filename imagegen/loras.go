package imagegen

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

const loraManifestName = "wildimage-lora.json"
const maxLoRARecordSize = 64 << 10
const maxLoRALibraryEntries = 1024

type LoRAAsset struct {
	ID       string `json:"id"`
	Name     string `json:"name"`
	Path     string `json:"path"`
	Size     int64  `json:"size"`
	Ready    bool   `json:"ready"`
	Origin   string `json:"origin"`
	Error    string `json:"error,omitempty"`
	Repo     string `json:"repo"`
	Revision string `json:"revision"`
	Filename string `json:"filename"`
	SHA256   string `json:"sha256"`
	MOSSEdit bool   `json:"moss_edit,omitempty"`
}

type downloadTokenKey struct{}

// Library downloads are named after their SHA256. The name identifies
// the expected digest, not whether these bytes were actually verified.
func managedLoRADigest(modelsDir, path string) string {
	name, dir := filepath.Base(path), filepath.Dir(path)
	if (name != "adapter.safetensors" && name != "adapter.gguf") ||
		!filepath.IsAbs(modelsDir) || !sameComponentPath(filepath.Dir(dir), filepath.Join(modelsDir, "loras")) {
		return ""
	}
	id := filepath.Base(dir)
	if len(id) != 64 {
		return ""
	}
	if _, err := hex.DecodeString(id); err != nil {
		return ""
	}
	return strings.ToLower(id)
}

// Only expose names chosen by the installer in the native prompt and output
// metadata. Imported paths keep their private, tag-safe job aliases.
func installedLoRAName(modelsDir, path string) bool {
	if managedLoRADigest(modelsDir, path) != "" {
		return true
	}
	if !filepath.IsAbs(modelsDir) || !filepath.IsAbs(path) {
		return false
	}
	for _, c := range conditioningComponents() {
		if c.Role == "lora" && sameComponentPath(path, filepath.Join(modelsDir, c.Path)) {
			return true
		}
	}
	return false
}

// Creating and removing a job hard link changes the original adapter's NTFS
// change time. The next prompt-cache check would rehash every weight. Use the
// installed name only when we can pin that exact file against edits and removal.
func prepareRunnerLoRAs(ctx context.Context, loras []LoRA, modelsDir, jobDir string) (string, *os.File, error) {
	if err := ctx.Err(); err != nil {
		return "", nil, err
	}
	var selected *LoRA
	for i := range loras {
		if loras[i].Scale == 0 {
			continue
		}
		if selected != nil {
			// Preserve the alias order used by native multi-adapter accumulation.
			selected = nil
			break
		}
		selected = &loras[i]
	}
	if selected != nil && installedLoRAName(modelsDir, selected.Path) {
		if pin := pinRunnerFile(selected.Path); pin != nil {
			return "\n<lora:" + filepath.Base(selected.Path) + ":" + strconv.FormatFloat(selected.Scale, 'g', -1, 64) + ">", pin, nil
		}
	}
	tags, err := prepareLoRAs(ctx, loras, jobDir)
	return tags, nil, err
}

// A cross-volume adapter can be larger than the image itself. Reserve space
// for the copy and reject replacements before the runner consumes its alias.
func stageJobLoRA(ctx context.Context, path, target string) error {
	// Linking a relative symlink would rebase its target into the job
	// directory. Link the actual adapter and keep the selected tag name.
	info, err := os.Lstat(path)
	if err != nil {
		return err
	}
	if info.Mode()&os.ModeSymlink != 0 {
		path, err = filepath.EvalSymlinks(path)
		if err != nil {
			return err
		}
		info, err = os.Stat(path)
		if err != nil {
			return err
		}
	}
	if !info.Mode().IsRegular() {
		return errors.New("LoRA must be a regular file")
	}
	if err := os.Link(path, target); err != nil {
		return copyJobLoRA(ctx, path, target)
	}
	linked, err := os.Lstat(target)
	if err != nil {
		return err
	}
	if !linked.Mode().IsRegular() || !os.SameFile(info, linked) || linked.Size() != info.Size() || !linked.ModTime().Equal(info.ModTime()) {
		return errors.New("LoRA changed while preparing the job")
	}
	return nil
}

func copyJobLoRA(ctx context.Context, path, target string) (err error) {
	if err := ctx.Err(); err != nil {
		return err
	}
	source, info, err := openModelFile(path)
	if err != nil {
		return err
	}
	defer source.Close()
	if err := CheckDiskSpace(ctx, target, info.Size()); err != nil {
		return err
	}
	stamp, reliable := conditioningFileStamp(source, info)
	output, err := os.OpenFile(target, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	defer func() {
		if closeErr := output.Close(); err == nil {
			err = closeErr
		}
		if err != nil {
			os.Remove(target)
		}
	}()
	buf := make([]byte, min(1<<20, info.Size()))
	for left := info.Size(); left > 0; {
		if err := ctx.Err(); err != nil {
			return err
		}
		n, err := io.ReadFull(source, buf[:min(int64(len(buf)), left)])
		if err != nil {
			return err
		}
		if _, err := output.Write(buf[:n]); err != nil {
			return err
		}
		left -= int64(n)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	current, err := os.Stat(path)
	if err != nil {
		return err
	}
	after, ok := conditioningFileStamp(source, current)
	if !os.SameFile(info, current) || current.Size() != info.Size() || !current.ModTime().Equal(info.ModTime()) || reliable && (!ok || after != stamp) {
		return errors.New("LoRA changed while preparing the job")
	}
	return nil
}

// WithDownloadToken carries an ephemeral HF credential; it is never placed in
// an asset manifest, command line, progress event, or process environment.
func WithDownloadToken(ctx context.Context, token string) context.Context {
	return context.WithValue(ctx, downloadTokenKey{}, token)
}

type credentialTransport struct {
	next  http.RoundTripper
	token string
}

func (t credentialTransport) RoundTrip(request *http.Request) (*http.Response, error) {
	clone := request.Clone(request.Context())
	clone.Header = request.Header.Clone()
	if clone.URL.Scheme == "https" && strings.EqualFold(clone.URL.Hostname(), "huggingface.co") && clone.URL.Port() == "" {
		if t.token != "" {
			clone.Header.Set("Authorization", "Bearer "+t.token)
		}
	} else {
		clone.Header.Del("Authorization")
	}
	return t.next.RoundTrip(clone)
}

// InstallLoRA downloads only an explicitly selected, immutable server-resolved
// component. Publication follows SHA256 and native-compatible header checks.
func InstallLoRA(ctx context.Context, modelsDir string, component Component, progress func(DownloadProgress)) (LoRAAsset, error) {
	return installLoRA(ctx, modelsDir, component, progress, downloadClient, "https://huggingface.co")
}

var repositoryID = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$`)

func installLoRA(ctx context.Context, modelsDir string, c Component, progress func(DownloadProgress), client *http.Client, baseURL string) (LoRAAsset, error) {
	asset := LoRAAsset{Name: filepath.Base(c.Filename), Size: c.Size, Repo: c.Repo, Revision: c.Revision, Filename: c.Filename, SHA256: strings.ToLower(c.SHA256)}
	if !repositoryID.MatchString(c.Repo) || len(c.Revision) < 40 || len(c.Revision) > 64 {
		return asset, errors.New("LoRA install requires an immutable repository revision")
	}
	if _, err := hex.DecodeString(c.Revision); err != nil {
		return asset, errors.New("invalid LoRA repository revision")
	}
	digest, err := hex.DecodeString(c.SHA256)
	if err != nil || len(digest) != 32 || c.Size <= 0 {
		return asset, errors.New("LoRA install requires verified size and SHA256")
	}
	parts := strings.Split(c.Filename, "/")
	for _, part := range parts {
		if part == "" || part == "." || part == ".." || strings.ContainsAny(part, "\\\x00\r\n:") {
			return asset, errors.New("invalid LoRA repository filename")
		}
	}
	ext := strings.ToLower(filepath.Ext(c.Filename))
	if ext != ".safetensors" && ext != ".gguf" {
		return asset, errors.New("LoRA library supports safetensors and GGUF files")
	}
	if err := validateWritePath(modelsDir); err != nil {
		return asset, err
	}
	select {
	case <-ctx.Done():
		return asset, ctx.Err()
	case <-installSlot:
	}
	defer func() { installSlot <- struct{}{} }()
	library := filepath.Join(modelsDir, "loras")
	directory := filepath.Join(library, asset.SHA256)
	stage := filepath.Join(library, ".incoming-"+asset.SHA256)
	if err := validateWritePath(stage); err != nil {
		return asset, err
	}
	if err := validateWritePath(directory); err != nil {
		return asset, err
	}
	asset.ID = asset.SHA256
	asset.Path = filepath.Join(directory, "adapter"+ext)
	asset.Origin = "https://huggingface.co/" + c.Repo + "/blob/" + c.Revision + "/" + strings.Join(escapeParts(c.Filename), "/")
	// An already published identity stays in place and is revalidated. A new
	// identity remains hidden/resumable until its directory is atomically moved.
	writeDir := stage
	if info, err := os.Stat(directory); err == nil {
		if !info.IsDir() {
			return asset, errors.New("LoRA library identity is not a directory")
		}
		writeDir = directory
	} else if !errors.Is(err, os.ErrNotExist) {
		return asset, err
	}
	if err := os.MkdirAll(writeDir, 0700); err != nil {
		return asset, err
	}
	c.Role = "lora"
	c.Required = true
	component := InstalledComponent{Component: c, Path: filepath.Join(writeDir, "adapter"+ext)}
	callback := func(p DownloadProgress) {
		p.Role = "lora"
		p.Filename = c.Filename
		p.FileIndex = 1
		p.FileCount = 1
		if progress != nil {
			progress(p)
		}
	}
	if err := downloadComponent(ctx, client, baseURL, component, callback); err != nil {
		asset.Error = err.Error()
		return asset, err
	}
	inspection, err := InspectLocalComponent(component.Path, "lora")
	if err != nil {
		asset.Error = err.Error()
		return asset, err
	}
	if inspection.Compatibility != "supported" {
		asset.Error = inspection.Hint
		return asset, errors.New(inspection.Hint)
	}
	if err := ctx.Err(); err != nil {
		return asset, err
	}
	// An adapter can be replaced between the transfer's final callback
	// and inspection. A valid LoRA header does not prove the selected hash.
	if !component.RecordedDownload() {
		asset.Error = "LoRA changed after verification"
		return asset, errors.New(asset.Error)
	}
	asset.Ready = true
	asset.MOSSEdit = inspection.MOSSEdit
	if err := writeLoRAAsset(filepath.Join(writeDir, loraManifestName), asset); err != nil {
		asset.Ready = false
		return asset, err
	}
	if writeDir != directory {
		if err := ctx.Err(); err != nil {
			asset.Ready = false
			return asset, err
		}
		if err := os.Rename(writeDir, directory); err != nil {
			asset.Ready = false
			return asset, err
		}
	}
	callback(DownloadProgress{Phase: "completed", Message: "LoRA verified and available for explicit profile selection", Completed: asset.Size, Total: asset.Size})
	return asset, nil
}

func writeLoRAAsset(path string, asset LoRAAsset) error {
	data, err := json.MarshalIndent(asset, "", "  ")
	if err != nil {
		return err
	}
	if len(data) > maxLoRARecordSize {
		return errors.New("LoRA record exceeds 64 KiB")
	}
	file, err := os.CreateTemp(filepath.Dir(path), ".lora-record-")
	if err != nil {
		return err
	}
	temporary := file.Name()
	defer os.Remove(temporary)
	if _, err = file.Write(data); err == nil {
		err = file.Sync()
	}
	closeErr := file.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	return os.Rename(temporary, path)
}

func LoRALibrary(modelsDir string) ([]LoRAAsset, error) {
	library := filepath.Join(modelsDir, "loras")
	entries, err := os.ReadDir(library)
	if errors.Is(err, os.ErrNotExist) {
		return []LoRAAsset{}, nil
	}
	if err != nil {
		return nil, err
	}
	assets := []LoRAAsset{}
	for _, entry := range entries {
		if len(assets) >= maxLoRALibraryEntries {
			break
		}
		if !entry.IsDir() || strings.HasPrefix(entry.Name(), ".") {
			continue
		}
		file, err := os.Open(filepath.Join(library, entry.Name(), loraManifestName))
		if err != nil {
			continue
		}
		data, err := io.ReadAll(io.LimitReader(file, maxLoRARecordSize+1))
		file.Close()
		var asset LoRAAsset
		if err != nil || len(data) > maxLoRARecordSize || json.Unmarshal(data, &asset) != nil {
			continue
		}
		ext := strings.ToLower(filepath.Ext(asset.Filename))
		if asset.ID != entry.Name() || len(asset.ID) != 64 || !strings.EqualFold(asset.SHA256, asset.ID) || asset.Size <= 0 || (ext != ".gguf" && ext != ".safetensors") {
			continue
		}
		if _, err := hex.DecodeString(asset.ID); err != nil {
			continue
		}
		expected := filepath.Join(library, entry.Name(), "adapter"+ext)
		if !sameComponentPath(expected, asset.Path) {
			continue
		}
		asset.Ready = false
		asset.Error = ""
		if info, err := os.Stat(asset.Path); err != nil || !info.Mode().IsRegular() || info.Size() != asset.Size {
			asset.Error = "LoRA file is missing or has changed size"
		} else if inspection, err := InspectLocalComponent(asset.Path, "lora"); err != nil {
			asset.Error = err.Error()
		} else if inspection.Size != asset.Size {
			asset.Error = "LoRA file changed during inspection"
		} else if inspection.Compatibility != "supported" {
			asset.Error = inspection.Hint
		} else {
			asset.Ready = true
			asset.MOSSEdit = inspection.MOSSEdit
		}
		assets = append(assets, asset)
	}
	return assets, nil
}
