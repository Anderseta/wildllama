package imagegen

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"time"

	"github.com/ollama/ollama/internal/filesnapshot"
)

type conditioningDigestEntry struct {
	scope        string
	stamp        string
	hash         string
	used         uint64
	pendingIndex bool // verified before a conditioning work directory was selected
}

var conditioningDigests = struct {
	sync.Mutex
	entries map[string]conditioningDigestEntry
	clock   uint64
}{entries: make(map[string]conditioningDigestEntry)}

// Cache fingerprints include the filesystem's change time and file identity,
// so modifying weights invalidates them even when mtime is restored manually.
func conditioningFileIdentity(ctx context.Context, path string, content bool, reports ...func(int64, int64)) (string, error) {
	return (*conditioningDigestMemo)(nil).fileIdentity(ctx, path, content, reports...)
}

func (memo *conditioningDigestMemo) fileIdentity(ctx context.Context, path string, content bool, reports ...func(int64, int64)) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() {
		return "", errors.New("conditioning component must be a regular file")
	}
	stamp, reliable := conditioningFileStamp(f, info)
	if reliable && !content {
		return stamp, nil
	}
	if reliable && conditioningStampCanReuse(stamp) {
		if digest := memo.cachedDigest(path, stamp); digest != "" {
			return digest, nil
		}
		if digest := memo.get(path, stamp); digest != "" {
			// A persisted digest is local to this work directory. Never use
			// it for standalone runner validation or a different library.
			rememberConditioningDigest(path, stamp, digest, memo.root.Name())
			return digest, nil
		}
		// Consult download receipts only on a cold miss in this library's
		// conditioning cache. Executables and private inputs never use them.
		if memo != nil && memo.root != nil && memo.managed != nil {
			if c := memo.managed(path, info.Size()); c != nil && c.Path == path {
				if digest := c.verifiedConditioningDigest(info, stamp); digest != "" {
					rememberConditioningDigest(path, stamp, digest, memo.root.Name())
					return digest, nil
				}
			}
		}
	}
	hash := sha256.New()
	// Small manifests and references need only their own size. Keep a
	// nonempty read buffer for empty files and the final EOF check.
	size := int(max(1, min(info.Size(), 1<<20)))
	var buffer []byte
	if memo != nil && cap(memo.scratch) >= size {
		buffer = memo.scratch[:size]
	} else {
		buffer = make([]byte, size)
		if memo != nil {
			memo.scratch = buffer
		}
	}
	var copied int64
	lastReport := time.Now()
	if len(reports) > 0 && reports[0] != nil {
		reports[0](0, info.Size())
	}
	for {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		n, readErr := f.Read(buffer)
		if n > 0 {
			_, _ = hash.Write(buffer[:n])
			copied += int64(n)
			if len(reports) > 0 && reports[0] != nil && (copied == info.Size() || time.Since(lastReport) >= 250*time.Millisecond) {
				reports[0](copied, info.Size())
				lastReport = time.Now()
			}
		}
		if readErr == io.EOF {
			break
		}
		if readErr != nil {
			return "", readErr
		}
	}
	after, err := f.Stat()
	if err != nil {
		return "", err
	}
	afterStamp, afterReliable := conditioningFileStamp(f, after)
	// A path can be replaced without changing the open handle. Refuse to
	// associate hashes of an old file with a newly selected model.
	current, err := os.Stat(path)
	if err != nil {
		return "", err
	}
	if copied != info.Size() || !filesnapshot.Same(info, current) || info.Size() != after.Size() || !info.ModTime().Equal(after.ModTime()) || reliable && (!afterReliable || afterStamp != stamp) {
		return "", errors.New("conditioning component changed while hashing")
	}
	digest := hex.EncodeToString(hash.Sum(nil))
	if reliable {
		rememberConditioningDigest(path, stamp, digest, "")
		memo.put(path, stamp, digest)
	}
	return digest, nil
}

// Recipes pin the expected digests independently of the receipt. Match the
// same relative paths as installRecipe and VideoComponentPath, including
// the H3 image encoder shared with the video pipeline.
var conditioningComponents = sync.OnceValue(func() []InstalledComponent {
	var components []InstalledComponent
	for _, recipe := range Recipes() {
		for _, c := range recipe.Components {
			switch c.Role {
			case "text_encoder", "vision_encoder", "tokenizer", "lora":
				components = append(components, InstalledComponent{Component: c, Path: filepath.Join(recipe.ID, c.Role, filepath.Base(c.Filename))})
			}
		}
	}
	encoder := miniMaxVideoEncoder()
	return append(components, InstalledComponent{Component: encoder, Path: VideoComponentPath("", MiniMaxVideoPackageID, encoder)})
})

type conditioningLibrary string

func (library conditioningLibrary) component(path string, size int64) *InstalledComponent {
	modelsDir := string(library)
	if !filepath.IsAbs(modelsDir) || !filepath.IsAbs(path) || size <= 0 {
		return nil
	}
	if digest := managedLoRADigest(modelsDir, path); digest != "" {
		return &InstalledComponent{Component: Component{Role: "lora", SHA256: digest, Size: size}, Path: path}
	}
	relative, err := filepath.Rel(modelsDir, path)
	if err != nil {
		return nil
	}
	for _, c := range conditioningComponents() {
		if c.Size == size && sameComponentPath(relative, c.Path) {
			return &InstalledComponent{Component: c.Component, Path: path}
		}
	}
	return nil
}

func (c InstalledComponent) verifiedConditioningDigest(opened os.FileInfo, stamp string) string {
	if opened.Size() != c.Size || stamp == "" {
		return ""
	}
	want, valid := c.receiptStamp(opened)
	if !valid || want != stamp {
		return ""
	}
	if real, err := ResolveMediaPath(c.Path); err != nil || !sameComponentPath(real, c.Path) {
		return ""
	}
	current, err := os.Lstat(c.Path)
	if err != nil || !filesnapshot.Same(opened, current) {
		return ""
	}
	return c.SHA256
}

// A retry can change both placement and staged inputs. Keep the identities
// local to one child, shared only with that child's visual history cache.
type conditioningAttempt struct {
	stagedDigests []string
}

func (attempt *conditioningAttempt) environment(ctx context.Context, config Config, profile Profile, request Request, runtimeRevision string, reports ...func(Progress)) ([]string, error) {
	if config.ConditioningCacheMiB <= 0 || config.ConditioningCacheMiB > 8192 {
		return nil, nil
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	directory := filepath.Join(config.WorkDir, "conditioning-cache")
	if err := validateWritePath(directory); err != nil {
		return nil, err
	}
	// Never write through a cache symlink that escapes the configured work root.
	root, err := resolvedWritePath(config.WorkDir)
	if err != nil {
		return nil, err
	}
	resolved, err := resolvedWritePath(directory)
	if err != nil || !within(root, resolved) {
		return nil, errors.New("conditioning cache resolves outside the work directory")
	}
	memo := &conditioningDigestMemo{directory: root, managed: conditioningLibrary(config.ModelsDir).component}
	defer memo.close(ctx)
	components := make(map[string]string)
	if config.RunnerPath != "" {
		// The pinned manifest contains the native DLL, patch and header hashes.
		// A rebuilt runtime therefore cannot reuse old embeddings accidentally,
		// even when the upstream revision string itself has not changed.
		identity, err := conditioningFileIdentity(ctx, filepath.Join(filepath.Dir(config.RunnerPath), "wildimage-runtime.json"), true)
		if err != nil {
			return nil, err
		}
		components["runtime-manifest"] = identity
	}
	report := func(current, total int64) {
		if len(reports) == 0 || reports[0] == nil {
			return
		}
		// MiB counters also remain representable on 32-bit hosts.
		end := int((total + (1 << 20) - 1) >> 20)
		now := int(current >> 20)
		if current == total {
			now = end
		}
		reports[0](Progress{Phase: "conditioning_cache_prepare", Message: "Checking prompt cache model signatures", Current: now, Total: end})
	}
	for role, path := range map[string]string{"diffusion": profile.DiffusionModel, "encoder": profile.TextEncoder, "vae": profile.VAE} {
		identity, err := memo.fileIdentity(ctx, path, role == "encoder", report)
		if err != nil {
			return nil, err
		}
		components[role] = identity
	}
	if profile.Tokenizer != "" {
		identity, err := memo.fileIdentity(ctx, profile.Tokenizer, true, report)
		if err != nil {
			return nil, err
		}
		components["tokenizer"] = identity
	}
	if len(request.ReferenceImages) > 0 && !profile.UsesMOSSEdit() && !sameComponentPath(profile.VisionEncoder, profile.TextEncoder) {
		identity, err := memo.fileIdentity(ctx, profile.VisionEncoder, true, report)
		if err != nil {
			return nil, err
		}
		components["vision"] = identity
	}
	// Inactive adapters neither decorate the prompt nor load any weights.
	// Use the active order for both the content hashes and profile metadata.
	conditioningProfile := profile
	conditioningProfile.LoRAs = slices.DeleteFunc(slices.Clone(profile.LoRAs), func(lora LoRA) bool { return lora.Scale == 0 })
	if len(request.ReferenceImages) == 0 || !profile.UsesMOSSEdit() {
		conditioningProfile.MOSSEditLoRA = nil
	}
	// Reuse scratch space without putting private inputs or one-off job
	// aliases into the persistent digest index.
	jobFiles := conditioningDigestMemo{scratch: memo.scratch}
	for i, lora := range conditioningProfile.requestLoRAs(request.ReferenceImages) {
		reader, path := memo, lora.Path
		if request.loraAliases {
			// The library path may already point to the next adapter. Hash
			// the bytes the child actually opens, keeping its ephemeral name
			// out of the serialized profile and cache namespace.
			reader, path = &jobFiles, filepath.Join(request.loraDir, jobLoRAName(i, lora.Path))
		}
		identity, err := reader.fileIdentity(ctx, path, true, report)
		if err != nil {
			return nil, err
		}
		components[fmt.Sprintf("lora-%d", i)] = identity
		if request.loraAliases && request.Video != nil && request.Video.History != nil {
			// Pass only content hashes, never a job-specific filename or the
			// original path that may already point at a different adapter.
			attempt.stagedDigests = append(attempt.stagedDigests, identity)
		}
	}
	if !request.crop.Empty() {
		components["reference-crop"] = request.crop.String()
	}
	if cap(memo.scratch) > cap(jobFiles.scratch) {
		jobFiles.scratch = memo.scratch
	}
	for i, path := range request.ReferenceImages {
		identity, err := jobFiles.fileIdentity(ctx, path, true, report)
		if err != nil {
			return nil, err
		}
		components[fmt.Sprintf("reference-%d", i)] = identity
	}
	// Sampling seed/output path do not affect deterministic prompt encoding.
	// Native code additionally hashes every actual ConditionerParams field and
	// reference tensor before accepting any serialized conditioning result.
	// Profile notes do not affect conditioning. Clear them on a copy.
	for i := range conditioningProfile.LoRAs {
		conditioningProfile.LoRAs[i].Description = ""
		conditioningProfile.LoRAs[i].Preset = ""
	}
	if conditioningProfile.MOSSEditLoRA != nil {
		edit := *profile.MOSSEditLoRA
		edit.Description = ""
		conditioningProfile.MOSSEditLoRA = &edit
	}
	conditioningProfile.Steps = 0
	conditioningProfile.CFGScale = 0
	conditioningProfile.Sampler = ""
	conditioningProfile.Sigmas = ""
	conditioningProfile.Scheduler = ""
	conditioningProfile.SageAttention = false // Applies only to the diffusion model.
	// Admission clamps these to live free memory on every request. They bound
	// allocations, not the encoder math, and must not invalidate identical input
	// when unrelated desktop/GPU activity changes. The native cache loader still
	// enforces the current RAM budget; CPU retries use a different placement key.
	conditioningProfile.MaxVRAMMiB = 0
	conditioningProfile.MaxRAMMiB = 0
	conditioningProfile.VRAMReserveMiB = 0
	conditioningProfile.ID = ""
	conditioningProfile.ModelID = ""
	if request.Video != nil {
		conditioningProfile.ModelID = profile.ModelID
	}
	// Hash the same validated model and reference identities for both caches.
	// The VAE runs before prompt conditioning, so a chapter edit only needs
	// to invalidate the text cache. No model or image is read a second time.
	namespace := func() (string, error) {
		encoded, err := json.Marshal(struct {
			Schema     int               `json:"schema"`
			Runtime    string            `json:"runtime"`
			Profile    Profile           `json:"profile"`
			Components map[string]string `json:"components"`
		}{1, runtimeRevision, conditioningProfile, components})
		if err != nil {
			return "", err
		}
		digest := sha256.Sum256(encoded)
		return hex.EncodeToString(digest[:]), nil
	}
	var env []string
	if request.Video != nil {
		if profile.IsMiniMaxVideo() && request.VoiceReference == nil && len(request.ReferenceImages) > 0 {
			still, err := namespace()
			if err != nil {
				return nil, err
			}
			env = append(env, "WILDIMAGE_CONDITION_STILL_NAMESPACE="+still)
		}
		// Keep the full video conditioning specific to the final prompts.
		components["video-prompt"] = request.Prompt
		components["video-negative"] = request.NegativePrompt
	}
	stamp, err := namespace()
	if err != nil {
		return nil, err
	}
	return append(env,
		"WILDIMAGE_CONDITION_CACHE_DIR="+directory,
		"WILDIMAGE_CONDITION_NAMESPACE="+stamp,
		fmt.Sprintf("WILDIMAGE_CONDITION_CACHE_BYTES=%d", int64(config.ConditioningCacheMiB)<<20),
	), nil
}

func (memo *conditioningDigestMemo) cachedDigest(path, stamp string) string {
	scope := ""
	if memo != nil {
		scope = memo.directory
		if memo.root != nil {
			scope = memo.root.Name()
		}
	}
	conditioningDigests.Lock()
	entry, ok := conditioningDigests.entries[path]
	if !ok || entry.stamp != stamp || entry.scope != "" && scope != entry.scope {
		conditioningDigests.Unlock()
		return ""
	}
	index := entry.pendingIndex && scope != ""
	if index {
		entry.pendingIndex = false
	}
	conditioningDigests.clock++
	entry.used = conditioningDigests.clock
	conditioningDigests.entries[path] = entry
	conditioningDigests.Unlock()
	if index {
		// Persist on first use as if this request had read the weights.
		// Disk access and index eviction must run outside the process lock.
		memo.put(path, stamp, entry.hash)
	}
	return entry.hash
}

func forgetConditioningDigest(path string) {
	conditioningDigests.Lock()
	delete(conditioningDigests.entries, path)
	conditioningDigests.Unlock()
}

func rememberConditioningDigest(path, stamp, digest, scope string) {
	rememberDigestEntry(path, conditioningDigestEntry{stamp: stamp, hash: digest, scope: scope})
}

func rememberDigestEntry(path string, entry conditioningDigestEntry) {
	conditioningDigests.Lock()
	conditioningDigests.clock++
	entry.used = conditioningDigests.clock
	conditioningDigests.entries[path] = entry
	if len(conditioningDigests.entries) > conditioningDigestLimit {
		oldest, used := "", ^uint64(0)
		for name, entry := range conditioningDigests.entries {
			if entry.used < used {
				oldest, used = name, entry.used
			}
		}
		delete(conditioningDigests.entries, oldest)
	}
	conditioningDigests.Unlock()
}
