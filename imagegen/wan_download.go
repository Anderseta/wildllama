package imagegen

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"strings"
)

const WanI2VPackageID = "wan-rapid-v10-i2v-fp8"

// VideoComponentPath keeps common files in the original MiniMax directory
// regardless of the order in which the user installs the two packages.
func VideoComponentPath(modelsDir, packageID string, part Component) string {
	if packageID == MiniMaxTinyPackageID && part.Role != "diffusion" {
		packageID = MiniMaxVideoPackageID
	}
	return filepath.Join(modelsDir, "videos", packageID, filepath.Base(part.Filename))
}

// Try an explicit choice first. If it moved, MiniMax can still use the
// image pipeline's encoder before downloading another copy.
func videoComponentCandidates(modelsDir, packageID string, c Component, configured, target string) []string {
	var paths []string
	if filepath.IsAbs(configured) {
		paths = append(paths, configured)
	}
	if c.Role == "text_encoder" && IsMiniMaxVideoRecipe(packageID) {
		if shared := SharedMiniMaxEncoder(modelsDir); !sameComponentPath(shared, configured) {
			paths = append(paths, shared)
		}
	}
	if !sameComponentPath(target, configured) {
		paths = append(paths, target)
	}
	return paths
}

// VideoComponentRemaining estimates transfer bytes using metadata only.
// A full .part needs verification but no transfer. It is not an installed file.
func VideoComponentRemaining(modelsDir, packageID string, c Component, configured string) (remaining int64, local bool) {
	target := VideoComponentPath(modelsDir, packageID, c)
	for _, path := range videoComponentCandidates(modelsDir, packageID, c, configured, target) {
		if info, err := os.Stat(path); err == nil && info.Mode().IsRegular() && info.Size() == c.Size {
			return 0, true
		}
	}
	if info, err := os.Lstat(target + ".part"); err == nil && info.Mode().IsRegular() && info.Size() <= c.Size {
		return c.Size - info.Size(), false
	}
	return c.Size, false
}

// Check all missing weights before starting the first transfer. Tiny's
// diffusion and shared H3 files may be on different filesystems. The regular
// per-transfer checks still cover failed reuse and changes in free space.
func checkVideoPackageSpace(ctx context.Context, modelsDir, packageID string, configured map[string]string, components []Component, volume func(string) (string, error), available func(string) (uint64, error)) error {
	reserve, _ := ctx.Value(diskReserveKey{}).(int)
	if reserve <= 0 {
		return ctx.Err()
	}
	type budget struct {
		path      string
		remaining int64
	}
	volumes := make(map[string]budget)
	for _, c := range components {
		if err := ctx.Err(); err != nil {
			return err
		}
		needed, _ := VideoComponentRemaining(modelsDir, packageID, c, configured[c.Role])
		if needed == 0 {
			continue
		}
		target := VideoComponentPath(modelsDir, packageID, c)
		id, err := volume(target)
		if err != nil {
			return err
		}
		b := volumes[id]
		if needed < 0 || needed > math.MaxInt64-b.remaining {
			return errors.New("invalid video package download size")
		}
		volumes[id] = budget{path: target, remaining: b.remaining + needed}
	}
	for _, b := range volumes {
		if err := checkDiskSpace(b.path, b.remaining, int64(reserve)<<20, available); err != nil {
			return err
		}
	}
	return ctx.Err()
}

// VideoPackageFiles lists the managed targets without touching model weights.
// A configured profile may point elsewhere (e.g. a shared image encoder).
func VideoPackageFiles(modelsDir string) []InstalledComponent {
	var files []InstalledComponent
	seen := make(map[string]bool)
	for _, pkg := range []struct {
		id    string
		parts []Component
	}{
		{WanI2VPackageID, wanComponents()},
		{MiniMaxVideoPackageID, MiniMaxVideoComponents()},
		{MiniMaxTinyPackageID, MiniMaxVideoComponentsFor(MiniMaxTinyPackageID)},
	} {
		for _, part := range pkg.parts {
			path := VideoComponentPath(modelsDir, pkg.id, part)
			if seen[path] {
				continue // MiniMax packages share the encoder and both VAEs.
			}
			seen[path] = true
			files = append(files, InstalledComponent{Component: part, Path: path})
		}
	}
	return files
}

// RecordedDownload checks only the small local download receipt. A filename
// alone is insufficient evidence for an origin link on a user-supplied file.
func (c InstalledComponent) RecordedDownload() bool {
	return c.matchesReceipt(false)
}

// Legacy receipts retain download provenance but cannot skip verification.
// The size and modification time alone survive a same-size file replacement.
func (c InstalledComponent) matchesReceipt(forReuse bool) bool {
	info, err := os.Lstat(c.Path)
	if err != nil {
		return false
	}
	expected, valid := c.receiptStamp(info)
	if !valid || expected == "" {
		return valid && !forReuse
	}
	file, err := os.Open(c.Path)
	if err != nil {
		return false
	}
	defer file.Close()
	current, err := file.Stat()
	if err != nil {
		return false
	}
	stamp, reliable := conditioningFileStamp(file, current)
	return reliable && stamp == expected && (!forReuse || conditioningStampCanReuse(stamp))
}

// The caller must also compare the returned stamp to its open file before
// reusing a digest. Legacy receipts only establish download provenance.
func (c InstalledComponent) receiptStamp(info os.FileInfo) (string, bool) {
	if !info.Mode().IsRegular() || info.Size() != c.Size {
		return "", false
	}
	meta, err := os.Lstat(c.Path + ".verified.json")
	if err != nil || !meta.Mode().IsRegular() || meta.Size() > 4096 {
		return "", false
	}
	record, err := os.Open(c.Path + ".verified.json")
	if err != nil {
		return "", false
	}
	defer record.Close()
	data, err := io.ReadAll(io.LimitReader(record, 4097))
	var r receipt
	if err != nil || len(data) > 4096 || json.Unmarshal(data, &r) != nil || !strings.EqualFold(r.SHA256, c.SHA256) || r.Size != c.Size || r.Modified != info.ModTime().UnixNano() {
		return "", false
	}
	return r.Stamp, true
}

func wanComponents() []Component {
	const comfy = "Comfy-Org/Wan-2.1"
	const comfyRev = "d6258323e18f14c60d37899da97ca555f3118259"
	const encoder = "rzgar/NSFW-Wan-UMT5-XXL-V2"
	const encoderRev = "f89480ab2f3ed3da9561ca886a0f2cc25f90bd94"
	return []Component{
		{Role: "diffusion", Repo: "desirel/WAN2.2-14B-Rapid-AllInOne-GGUF-NSFW-v10", Revision: "4502c7f3de51fd728d851b37eda262f2be2a5628", Filename: "wan2.2-i2v-rapid-aio-v10-nsfw-Q6_K.gguf", Size: 13741647616, SHA256: "0b0180e2fb46e8ded9af200c7670fedc5eacf5ad679d9b63e177bc56fab8d880"},
		{Role: "text_encoder", Repo: encoder, Revision: encoderRev, Filename: "encoders/nsfw_wan_umt5_xxl_v2_fp8_e4m3fn_scaled.safetensors", Size: 6741537445, SHA256: "8da6e259cfeb986dcff327364146089711c989c546d81cedd70c3e87e9cfee26"},
		{Role: "wan_vocabulary", Repo: encoder, Revision: encoderRev, Filename: "new_tokens_v4.json", Size: 10752, SHA256: "992dd94a5a0a89b724c0c745f43958e6bc9fcf351c631149649242ade96b647d"},
		{Role: "vision_encoder", Repo: "olivv-cs/wan_nsfw_clip_vision_h", Revision: "4003d23664991a62f59351224a63e527fc356190", Filename: "wan21NSFWClipVisionH_v10.safetensors", Size: 3944517804, SHA256: "be3da981f2e6a94700aeefb49fb9d84cba724ace7ea0ced110ccda95a5b2fc56"},
		{Role: "vae", Repo: comfy, Revision: comfyRev, Filename: "split_files/vae/wan_2.1_vae.safetensors", Size: 253815318, SHA256: "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b"},
	}
}

func validateWanVocabulary(path string) error {
	return validateWanVocabularyAt(path, path)
}

func validateWanVocabularyAt(path, target string) error {
	if !isTokenizerPath(target) || !filepath.IsAbs(path) {
		return errors.New("expected an absolute UMT5 vocabulary JSON path")
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || info.Size() < 4 || info.Size() > 1<<20 {
		return errors.New("invalid UMT5 vocabulary size")
	}
	var words []string
	decoder := json.NewDecoder(io.LimitReader(f, (1<<20)+1))
	if err := decoder.Decode(&words); err != nil {
		return err
	}
	if err := decoder.Decode(new(json.RawMessage)); err != io.EOF {
		return errors.New("unexpected trailing UMT5 vocabulary data")
	}
	if len(words) == 0 {
		return errors.New("empty UMT5 vocabulary")
	}
	seen := make(map[string]bool, len(words))
	for _, word := range words {
		if word == "" || len(word) > 512 || strings.ContainsRune(word, 0) || seen[word] {
			return errors.New("invalid or duplicate UMT5 token")
		}
		seen[word] = true
	}
	return nil
}

func InstallWanI2V(ctx context.Context, modelsDir string, configured map[string]string, progress func(DownloadProgress)) (map[string]string, error) {
	return downloadVideoPackage(ctx, modelsDir, WanI2VPackageID, configured, wanComponents(), downloadClient, "https://huggingface.co", progress)
}

func downloadVideoPackage(ctx context.Context, modelsDir, packageID string, configured map[string]string, components []Component, client *http.Client, base string, progress func(DownloadProgress)) (map[string]string, error) {
	if err := validateWritePath(modelsDir); err != nil {
		return nil, err
	}
	select {
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-installSlot:
	}
	defer func() { installSlot <- struct{}{} }()
	dir := filepath.Join(modelsDir, "videos", packageID)
	if err := validateWritePath(dir); err != nil {
		return nil, err
	}
	if err := checkVideoPackageSpace(ctx, modelsDir, packageID, configured, components, DiskFilesystem, availableDiskSpace); err != nil {
		return nil, err
	}
	paths := make(map[string]string, len(components))
	reused := make(map[string]videoFileSnapshot)
	for i, c := range components {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		target := VideoComponentPath(modelsDir, packageID, c)
		report := func(p DownloadProgress) {
			p.FileIndex, p.FileCount, p.Filename, p.Role = i+1, len(components), filepath.Base(c.Filename), c.Role
			if progress != nil {
				progress(p)
			}
		}
		var targetErr error
		for _, existing := range videoComponentCandidates(modelsDir, packageID, c, configured[c.Role], target) {
			snap, err := snapshotModelComponent(existing)
			if err != nil || snap.info.Size() != c.Size {
				continue
			}
			if sameComponentPath(existing, target) {
				// A configured managed encoder can have the expected size but
				// the wrong hash. Still try the shared H3 image encoder, without
				// overwriting the suspect file or hashing it twice.
				targetErr = downloadComponent(ctx, client, base, InstalledComponent{Component: c, Path: target}, report)
				if targetErr != nil {
					if ctx.Err() != nil {
						return nil, ctx.Err()
					}
					continue
				}
				paths[c.Role] = target
				break
			}
			candidate := InstalledComponent{Component: c, Path: existing}
			if validateBundleComponent(candidate) != nil {
				continue
			}
			// Reuse a managed pipeline's receipt without rereading GBs.
			if !within(modelsDir, existing) || !candidate.matchesReceipt(true) {
				verifying := func(n int64) {
					report(DownloadProgress{Phase: "verifying", Message: "Verificando componente local", Completed: n, Total: c.Size})
				}
				verifying(0)
				if err := VerifyComponentFile(ctx, existing, c.Size, c.SHA256, verifying); err != nil {
					if ctx.Err() != nil {
						return nil, ctx.Err()
					}
					continue
				}
			}
			report(DownloadProgress{Phase: "completed", Message: "Componente local verificado", Completed: c.Size, Total: c.Size})
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			paths[c.Role] = existing
			reused[c.Role] = snap
			break
		}
		if paths[c.Role] != "" {
			continue
		}
		if targetErr != nil {
			return nil, fmt.Errorf("%s: %w", filepath.Base(c.Filename), targetErr)
		}
		if err := downloadComponent(ctx, client, base, InstalledComponent{Component: c, Path: target}, report); err != nil {
			return nil, fmt.Errorf("%s: %w", filepath.Base(c.Filename), err)
		}
		paths[c.Role] = target
	}
	// An earlier file can move or change during a later multi-GB transfer.
	// Check the verified identity again without re-reading any weights.
	for _, c := range components {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		path := paths[c.Role]
		if snap, ok := reused[c.Role]; ok {
			if current, err := snapshotModelComponent(path); err == nil && snap.same(current) {
				continue
			}
		} else if (InstalledComponent{Component: c, Path: path}).RecordedDownload() {
			continue
		}
		return nil, fmt.Errorf("%s: video component changed after verification", filepath.Base(c.Filename))
	}
	return paths, nil
}
