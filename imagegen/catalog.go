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
	"reflect"
	"regexp"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/internal/filesnapshot"
)

func miniMaxVideoEncoder() Component {
	return Component{Role: "text_encoder", Repo: "pottokao/MiniMax-H3-TextEncoder-16GB-abliterated-GGUF", Revision: "58964486de6d8954974b4b02aac8b8885666cc6e", Filename: "MiniMax-H3-TextEncoder-Qwen3VL-32B-abliterated-12.5G_vis.gguf", SHA256: "0fae39d7618ef442d87667bd63ca1989c415656f35f892505cb207050a338fe2", Size: 13698284224, Required: true}
}

func Recipes() []Recipe {
	encoder := Component{Role: "text_encoder", Repo: "AtomicChat/Qwen-Image-2.1-Turbo-Uncensored-GGUF", Revision: "881a778e306c44920e42536def3e52c3a3ecc7cd", Filename: "Qwen-Image-2.1-Turbo-Uncensored-AD-Q4_K.gguf", SHA256: "8123f36d2b3e562deef164dffdae33bdb1d152797ad10bb630827eaa7bce795d", Size: 5287517120, Required: true}
	vae := Component{Role: "vae", Repo: "Comfy-Org/Qwen-Image-2.1", Revision: "aacf31a6d48e707f352ecba714cee0680da3479b", Filename: "vae/qwen_image_2.1_vae_bf16.safetensors", SHA256: "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9", Size: 675509688, Required: true}
	vision := Component{Role: "vision_encoder", Repo: encoder.Repo, Revision: encoder.Revision, Filename: "mmproj-Qwen-Image-2.1-Turbo-Uncensored-F16.gguf", SHA256: "d9870a1f168db3d814596216aaf35702154147b443572c7939acca1802621ac6", Size: 1159029984, Required: false}
	var result []Recipe
	for _, q := range []struct {
		tag, file, sha string
		size           int64
	}{
		{"q5", "Qwen-Image-2.1-Turbo-AD-Q5_K.gguf", "c56db41508c4c3c0d5782e40e4f153c38a1154ac9466c1c5c50a6e4bd09f6a69", 5399168736},
		{"q4", "Qwen-Image-2.1-Turbo-AD-Q4_K.gguf", "4bb73c53cbe284bbd6d69b9fdc59539c531f0389dd2aa567663d777f8130bc59", 4201694944},
	} {
		id := "qwen-image-2.1-turbo-uncensored-" + q.tag
		diffusion := Component{Role: "diffusion_model", Repo: "AtomicChat/Qwen-Image-2.1-Turbo-GGUF", Revision: "cbcb9ff83b17e1eeef693479a8d34cea355a0ee4", Filename: q.file, SHA256: q.sha, Size: q.size, Required: true}
		result = append(result, Recipe{ID: id, Name: "Qwen Image 2.1 Turbo · " + strings.ToUpper(q.tag) + " + Uncensored encoder Q4", Family: "qwen-image-2.1-turbo", Capabilities: []string{"generate", "edit"}, Components: []Component{diffusion, encoder, vae, vision}, DefaultProfile: DefaultProfile(id)})
	}
	result = append(result, Recipe{
		ID: OmniFP8RecipeID, Name: "Qwen Image 2.1 Uncensored Omni · FP8 (ChatR Labs)", Family: "qwen-image-2.1",
		Capabilities: []string{"generate", "edit"}, DefaultProfile: DefaultProfile(OmniFP8RecipeID),
		Components: []Component{
			{Role: "diffusion_model", Repo: "chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized", Revision: "af0343c259513913de8056af85819c70f627d681", Filename: "qwen-image-2.1-step90000-FP8-comfy.safetensors", SHA256: "ff341f9485d8f8e57ea4dbb4817eac5f8fddfd3c95299b20b66e691732cd698e", Size: 7116789419, Required: true},
			{Role: "text_encoder", Repo: vae.Repo, Revision: vae.Revision, Filename: "text_encoders/qwen3vl_8b_int8_convrot.safetensors", SHA256: "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f", Size: 9350798360, Required: true},
			vae,
		},
	})
	result = append(result, Recipe{
		ID: MiniMaxH3RecipeID, Name: "MiniMax H3 Image · Q5_K_M + encoder 12.5G com visão", Family: "minimax-h3-image",
		Capabilities: []string{"generate", "edit"}, DefaultProfile: DefaultProfile(MiniMaxH3RecipeID),
		Components: []Component{
			{Role: "diffusion_model", Repo: "Abiray/MiniMax-H3-Image-GGUF", Revision: "fec7ec774db49d0c785bdc2174a488576b7396dd", Filename: "MiniMax-H3-Image-Pruned-Q5_K_M.gguf", SHA256: "f4e139d7aa5cd67727b6645a5b1c17d1c931f7289d46a3b1ea183d7a9b8ce44b", Size: 14077892224, Required: true},
			miniMaxVideoEncoder(),
			{Role: "vae", Repo: "Comfy-Org/MiniMax-H3-Image", Revision: "0bb149f51e3156ed4b90dd45d5620346bfe1df8f", Filename: "vae/minimax_h3_image_vae_fp16.safetensors", SHA256: "d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af", Size: 1168505312, Required: true},
		},
	})
	return append(result, mossRecipe())
}

var bundleID = regexp.MustCompile(`^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$`)

func Catalog(modelsDir string) ([]Bundle, []Recipe, error) {
	entries, err := os.ReadDir(modelsDir)
	if errors.Is(err, os.ErrNotExist) {
		return []Bundle{}, Recipes(), nil
	}
	if err != nil {
		return nil, Recipes(), err
	}
	models := []Bundle{}
	for _, entry := range entries {
		if !entry.IsDir() || strings.HasPrefix(entry.Name(), ".") {
			continue
		}
		if len(models) >= 512 {
			break
		}
		manifest := filepath.Join(modelsDir, entry.Name(), ManifestName)
		if _, err := os.Stat(manifest); errors.Is(err, os.ErrNotExist) {
			continue
		}
		model, err := readBundle(manifest)
		if err != nil {
			models = append(models, Bundle{ID: entry.Name(), Name: entry.Name(), Directory: filepath.Dir(manifest), Ready: false, Missing: []string{err.Error()}})
			continue
		}
		refreshBundle(&model)
		models = append(models, model)
	}
	return models, Recipes(), nil
}

const maxBundleBytes = 1 << 20

func readBundle(path string) (Bundle, error) {
	f, err := os.Open(path)
	if err != nil {
		return Bundle{}, err
	}
	defer f.Close()
	var b Bundle
	// Defer the profile until we know which recipe supplies missing settings.
	manifest := struct {
		*Bundle
		Profile json.RawMessage `json:"profile"`
	}{Bundle: &b}
	reader := &io.LimitedReader{R: f, N: maxBundleBytes + 1}
	decoder := json.NewDecoder(reader)
	if err := decoder.Decode(&manifest); err != nil {
		return b, fmt.Errorf("invalid image model manifest: %w", err)
	}
	var extra any
	if err := decoder.Decode(&extra); err != io.EOF || reader.N == 0 {
		return b, errors.New("image manifest exceeds the size limit or contains trailing data")
	}
	if !bundleID.MatchString(b.ID) || b.ID == "." || b.ID == ".." {
		return b, errors.New("invalid image model id")
	}
	if len(b.Components) < 3 || len(b.Components) > 8 {
		return b, errors.New("image bundle must contain between three and eight components")
	}
	b.Directory = filepath.Dir(path)
	roles := map[string]bool{}
	for i := range b.Components {
		c := &b.Components[i]
		switch c.Role {
		case "diffusion_model", "text_encoder", "vae", "vision_encoder", "tokenizer", "lora":
		default:
			return b, errors.New("unknown image component role")
		}
		if c.Role != "lora" && roles[c.Role] {
			return b, errors.New("duplicate image component role")
		}
		roles[c.Role] = true
		if !filepath.IsAbs(c.Path) {
			c.Path = filepath.Join(b.Directory, c.Path)
		}
		c.Path = filepath.Clean(c.Path)
		if c.Role == "lora" {
			for _, previous := range b.Components[:i] {
				if previous.Role == "lora" && sameComponentPath(previous.Path, c.Path) {
					return b, errors.New("duplicate image LoRA component")
				}
			}
		}
		if c.Role != "vision_encoder" {
			c.Required = true
		}
	}
	for _, role := range []string{"diffusion_model", "text_encoder", "vae"} {
		if !roles[role] {
			return b, fmt.Errorf("missing %s component", role)
		}
	}
	profileID := b.RecipeID
	if profileID == "" {
		profileID = b.ID
	}
	b.Profile, err = bundleProfile(manifest.Profile, profileID)
	if err != nil {
		return b, fmt.Errorf("invalid image model profile: %w", err)
	}
	bindProfile(&b)
	if err := ValidateProfile(b.Profile); err != nil {
		return b, err
	}
	return b, nil
}

// A manifest may specify only an adapter, a memory limit or another override.
// Complete saved profiles keep the existing Profile.UnmarshalJSON semantics.
func bundleProfile(data json.RawMessage, id string) (Profile, error) {
	defaults := DefaultProfile(id)
	if len(data) == 0 {
		return defaults, nil
	}
	var shape struct {
		Width, Height, Steps *int
		Sampler              *string
	}
	if err := json.Unmarshal(data, &shape); err != nil {
		return Profile{}, err
	}
	type fields Profile
	if shape.Width != nil && shape.Height != nil && shape.Steps != nil && shape.Sampler != nil {
		if *shape.Width == 0 {
			// Legacy manifests also serialized a completely empty Profile{}.
			var supplied fields
			if err := json.Unmarshal(data, &supplied); err != nil {
				return Profile{}, err
			}
			if reflect.ValueOf(supplied).IsZero() {
				return defaults, nil
			}
		}
		var p Profile
		err := json.Unmarshal(data, &p)
		return p, err
	}
	p := defaults
	if shape.Steps != nil && *shape.Steps != defaults.Steps {
		// The recipe's fixed schedule is valid only at its original step count.
		p.Sigmas = ""
	}
	// Bypass the regular unmarshaler, which would zero unspecified fields.
	if err := json.Unmarshal(data, (*fields)(&p)); err != nil {
		return Profile{}, err
	}
	return p, nil
}

func bindProfile(b *Bundle) {
	b.Profile.ModelID = b.ID
	// Resolve profile-only references before moving the imported manifest.
	// Declared components below remain authoritative.
	resolve := func(path string) string {
		if path != "" && !filepath.IsAbs(path) {
			return filepath.Join(b.Directory, path)
		}
		return path
	}
	b.Profile.VisionEncoder = resolve(b.Profile.VisionEncoder)
	b.Profile.Tokenizer = resolve(b.Profile.Tokenizer)
	embedded := b.Profile.VisionEncoder != "" && sameComponentPath(b.Profile.VisionEncoder, resolve(b.Profile.TextEncoder))
	explicitVision := false
	for i := range b.Profile.LoRAs {
		b.Profile.LoRAs[i].Path = resolve(b.Profile.LoRAs[i].Path)
	}
	if b.Profile.MOSSEditLoRA != nil {
		b.Profile.MOSSEditLoRA.Path = resolve(b.Profile.MOSSEditLoRA.Path)
	}
	for _, c := range b.Components {
		switch c.Role {
		case "diffusion_model":
			b.Profile.DiffusionModel = c.Path
		case "text_encoder":
			b.Profile.TextEncoder = c.Path
		case "vae":
			b.Profile.VAE = c.Path
		case "vision_encoder":
			explicitVision = true
			b.Profile.VisionEncoder = c.Path
		case "tokenizer":
			b.Profile.Tokenizer = c.Path
		}
	}
	// Follow a relocated text encoder if the old profile used its embedded
	// tower. An explicitly listed standalone projector always takes priority.
	integratedRecipe := b.RecipeID == MiniMaxH3RecipeID || b.RecipeID == OmniFP8RecipeID
	if !explicitVision && (embedded || b.Profile.VisionEncoder == "" && integratedRecipe) {
		b.Profile.VisionEncoder = b.Profile.TextEncoder
	}
}
func refreshBundle(b *Bundle) {
	// A recipe manifest is written early to expose resumable downloads.
	// Files appearing later may have the right header and size even though
	// their hash failed or the installer never reached them.
	refreshBundleState(b, b.RecipeID != "" && !b.Ready)
	if b.Ready {
		if err := b.checkProfileFiles(nil); err != nil {
			b.Ready = false
			b.Missing = append(b.Missing, err.Error())
		}
	}
}

func refreshBundleState(b *Bundle, requireReceipts bool) {
	bindProfile(b)
	b.Ready = true
	b.Missing = []string{}
	for i := range b.Components {
		c := &b.Components[i]
		err := validateBundleComponent(*c)
		info, statErr := os.Stat(c.Path)
		if err == nil && (statErr != nil || c.Size > 0 && info.Size() != c.Size) {
			err = errors.New("component size differs from its manifest")
		}
		pending := err == nil && requireReceipts && !c.RecordedDownload()
		if pending {
			err = errors.New("component verification is pending")
		}
		if err != nil && c.Required {
			b.Ready = false
			role := c.Role
			if role == "lora" {
				role += ": " + c.Filename
			}
			b.Missing = append(b.Missing, role+": "+err.Error())
		}
		c.Ready = err == nil
		c.Error = ""
		c.DownloadedBytes = 0
		c.DownloadState = "missing"
		if statErr == nil && info.Mode().IsRegular() {
			c.DownloadedBytes = info.Size()
			if c.Ready {
				c.DownloadState = "ready"
			} else if pending {
				c.DownloadState = "pending_verification"
			} else {
				c.DownloadState = "invalid"
			}
		} else if info, statErr := os.Lstat(c.Path + ".part"); statErr == nil && info.Mode().IsRegular() {
			c.DownloadedBytes = info.Size()
			if info.Size() > 0 {
				c.DownloadState = "partial"
			}
			if c.Size > 0 && info.Size() == c.Size {
				c.DownloadState = "pending_verification"
			}
		}
		if err != nil {
			c.Error = err.Error()
		}
		if err != nil && c.Role == "vision_encoder" {
			b.Profile.VisionEncoder = ""
		}
	}
}

func validateBundleComponent(c InstalledComponent) error {
	return validateBundleComponentAt(c, c.Path)
}

// Validate .part contents before publication, applying extension checks to
// the intended final name instead of exposing an invalid file to the catalog.
func validateBundleComponentAt(c InstalledComponent, path string) error {
	if c.Role == "wan_vocabulary" {
		return validateWanVocabularyAt(path, c.Path)
	}
	if c.Role == "tokenizer" {
		return validateTokenizerFileAt(path, c.Path)
	}
	return validateModelFileAt(path, c.Path)
}
func writeBundle(path string, b Bundle) error {
	data, err := json.MarshalIndent(b, "", "  ")
	if err != nil {
		return err
	}
	if len(data) > maxBundleBytes {
		return errors.New("image manifest exceeds the size limit")
	}
	f, err := os.CreateTemp(filepath.Dir(path), ".wildimage-manifest-")
	if err != nil {
		return err
	}
	temp := f.Name()
	defer os.Remove(temp)
	if _, err = f.Write(data); err == nil {
		err = f.Sync()
	}
	closeErr := f.Close()
	if err != nil {
		return err
	}
	if closeErr != nil {
		return closeErr
	}
	return os.Rename(temp, path)
}

// A transfer and a local import can run simultaneously. Only writers updating
// the same manifest need to exclude each other during their read/commit cycle.
var bundleWriters sync.Map

func reserveBundle(directory string) (func(), error) {
	key, err := resolvedWritePath(directory)
	if err != nil {
		return nil, err
	}
	if runtime.GOOS == "windows" {
		key = strings.ToLower(key)
	}
	if _, busy := bundleWriters.LoadOrStore(key, struct{}{}); busy {
		return nil, errors.New("this image pipeline is already being updated")
	}
	return func() { bundleWriters.Delete(key) }, nil
}

func snapshotModelComponent(path string) (videoFileSnapshot, error) {
	// Check before opening a path that could have been replaced by a FIFO.
	if info, err := os.Stat(path); err != nil {
		return videoFileSnapshot{}, err
	} else if !info.Mode().IsRegular() {
		return videoFileSnapshot{}, errors.New("expected a regular model component")
	}
	f, err := os.Open(path)
	if err != nil {
		return videoFileSnapshot{}, err
	}
	defer f.Close()
	snap, err := snapshotOpenVideo(f)
	if err == nil && !snap.info.Mode().IsRegular() {
		return videoFileSnapshot{}, errors.New("expected a regular model component")
	}
	return snap, err
}

func inspectImportComponent(role, path string, p Profile) error {
	if role == "tokenizer" {
		return validateTokenizerFile(path)
	}
	inspection, err := InspectLocalComponent(path, role)
	if err != nil {
		return err
	}
	if inspection.Compatibility != "supported" {
		return errors.New(inspection.Hint)
	}
	if role == "text_encoder" && sameComponentPath(p.VisionEncoder, path) && !inspection.SupportsEditing {
		return errors.New("the shared encoder file has no recognized embedded vision tower")
	}
	return nil
}

// A profile can reference auxiliary files that are not declared components.
// Pin these before inspecting them, then check again after long hash passes.
type importSidecars map[string]videoFileSnapshot

func (files importSidecars) capture(role, path string) error {
	if _, ok := files[path]; ok {
		return nil
	}
	snap, err := snapshotModelComponent(path)
	if err != nil {
		return fmt.Errorf("%s: %w", role, err)
	}
	files[path] = snap
	return nil
}

func (files importSidecars) check() error {
	for path, original := range files {
		current, err := snapshotModelComponent(path)
		if err != nil || !original.same(current) {
			return fmt.Errorf("profile component %q changed during import", filepath.Base(path))
		}
	}
	return nil
}

// Profile-only files are not covered by the component loop. Check them both
// at import and on later catalog reads, without rehashing installed weights.
func (b Bundle) checkProfileFiles(files importSidecars) error {
	declared := func(role, path string) bool {
		for _, c := range b.Components {
			if c.Role == role && sameComponentPath(c.Path, path) {
				return true
			}
		}
		return false
	}
	check := func(role, path string) error {
		if declared(role, path) {
			return nil
		}
		if files != nil {
			if err := files.capture(role, path); err != nil {
				return err
			}
		}
		if err := inspectImportComponent(role, path, b.Profile); err != nil {
			return fmt.Errorf("%s: %w", role, err)
		}
		return nil
	}
	p := b.Profile
	if p.Tokenizer != "" || p.ModelID == MOSSRecipeID {
		if err := check("tokenizer", p.Tokenizer); err != nil {
			return err
		}
	}
	if p.VisionEncoder != "" && !sameComponentPath(p.VisionEncoder, p.TextEncoder) {
		if err := check("vision_encoder", p.VisionEncoder); err != nil {
			return err
		}
	}
	if files == nil && b.RecipeID != "" {
		// Packaged adapters are checked with the recipe's other components.
		// Imported profiles can point to mutable files outside our library.
		p.LoRAs = nil
		for _, lora := range b.Profile.LoRAs {
			if lora.Scale != 0 && !declared("lora", lora.Path) {
				p.LoRAs = append(p.LoRAs, lora)
			}
		}
		if p.MOSSEditLoRA != nil && declared("lora", p.MOSSEditLoRA.Path) {
			p.MOSSEditLoRA = nil
		}
	}
	return p.validateLoRAs(true, files)
}

// ImportLocal validates an explicit bundle manifest and registers immutable
// component references. Existing large weights are not copied or moved.
func ImportLocal(ctx context.Context, modelsDir, bundlePath string) (Bundle, error) {
	if err := validateWritePath(modelsDir); err != nil {
		return Bundle{}, err
	}
	if info, err := os.Stat(bundlePath); err == nil && info.IsDir() {
		bundlePath = filepath.Join(bundlePath, ManifestName)
	}
	abs, err := filepath.Abs(bundlePath)
	if err != nil {
		return Bundle{}, err
	}
	b, err := readBundle(abs)
	if err != nil {
		return b, err
	}
	checked := make([]videoFileSnapshot, len(b.Components))
	for i := range b.Components {
		c := &b.Components[i]
		if err := ctx.Err(); err != nil {
			return b, err
		}
		snap, err := snapshotModelComponent(c.Path)
		if err != nil {
			if c.Required {
				return b, fmt.Errorf("%s: %w", c.Role, err)
			}
			continue
		}
		if c.Size < 0 || c.Size > 0 && c.Size != snap.info.Size() {
			return b, fmt.Errorf("%s: component size mismatch", c.Role)
		}
		c.Size = snap.info.Size()
		// Magic bytes alone cannot distinguish a LoRA from a base model
		// or a GGUF shard from a complete model. Inspect before hashing.
		if err := inspectImportComponent(c.Role, c.Path, b.Profile); err != nil {
			return b, fmt.Errorf("%s: %w", c.Role, err)
		}
		checked[i] = snap
	}
	// A local profile can also reference files outside the component list.
	sidecars := make(importSidecars)
	if err := b.checkProfileFiles(sidecars); err != nil {
		return b, err
	}
	// Only stream multi-GB files once all headers and active adapters pass.
	// Embedded vision often lists the same file twice. Reuse a digest within
	// this import only for a stable identity with the same declared hash.
	verified := make(map[string]videoFileSnapshot)
	for i, c := range b.Components {
		snap := checked[i]
		if c.SHA256 == "" || snap.info == nil {
			continue
		}
		key := strings.ToLower(c.SHA256)
		if prev, ok := verified[key]; ok && prev.stamp != "" && prev.same(snap) && conditioningStampCanReuse(snap.stamp) {
			continue
		}
		if err := VerifyComponentFile(ctx, c.Path, c.Size, c.SHA256, nil); err != nil {
			return b, fmt.Errorf("%s: %w", c.Role, err)
		}
		verified[key] = snap
	}
	directory := filepath.Join(modelsDir, b.ID)
	if err := validateWritePath(directory); err != nil {
		return b, err
	}
	release, err := reserveBundle(directory)
	if err != nil {
		return b, err
	}
	defer release()
	if err := ctx.Err(); err != nil {
		return b, err
	}
	if existing, err := readBundle(filepath.Join(directory, ManifestName)); err == nil {
		same := len(existing.Components) == len(b.Components)
		for i := range existing.Components {
			if i >= len(b.Components) || existing.Components[i].Component != b.Components[i].Component || !sameComponentPath(existing.Components[i].Path, b.Components[i].Path) {
				same = false
				break
			}
		}
		if !same {
			return b, errors.New("an image model with this id already references different components")
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return b, fmt.Errorf("cannot replace existing image manifest: %w", err)
	}
	if err := os.MkdirAll(directory, 0700); err != nil {
		return b, err
	}
	b.Directory = directory
	// Imported components are verified above and need no sidecars.
	refreshBundleState(&b, false)
	for i, c := range b.Components {
		if checked[i].info == nil && !c.Ready {
			continue // Unavailable optional projector.
		}
		current, err := snapshotModelComponent(c.Path)
		if !c.Ready || err != nil || !checked[i].same(current) {
			return b, fmt.Errorf("%s: component changed during import", c.Role)
		}
	}
	if err := ctx.Err(); err != nil {
		return b, err
	}
	if err := sidecars.check(); err != nil {
		return b, err
	}
	if err := writeBundle(filepath.Join(directory, ManifestName), b); err != nil {
		return b, err
	}
	return b, nil
}

var errComponentChecksum = errors.New("component SHA256 mismatch")

// VerifyComponentFile checks the digest and ensures the same file remained
// at path throughout verification, including the final progress callback.
func VerifyComponentFile(ctx context.Context, path string, size int64, digest string, progress func(int64)) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	expected, err := hex.DecodeString(digest)
	if err != nil || len(expected) != sha256.Size {
		return errors.New("invalid SHA256 in component manifest")
	}
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()
	before, err := snapshotOpenVideo(f)
	if err != nil {
		return err
	}
	info := before.info
	if size > 0 && info.Size() != size {
		return errors.New("component size mismatch")
	}
	if !info.Mode().IsRegular() {
		return errors.New("component must be a regular file")
	}
	// Check before the read. A long pass may outlast the NTFS guard.
	reusable := before.stamp != "" && conditioningStampCanReuse(before.stamp) && !strings.HasSuffix(path, ".part")
	hash := sha256.New()
	buffer := make([]byte, max(1, min(info.Size(), 4<<20)))
	var total int64
	last := time.Now()
	for {
		if err := ctx.Err(); err != nil {
			return err
		}
		n, readErr := f.Read(buffer)
		if n > 0 {
			hash.Write(buffer[:n])
			total += int64(n)
			if progress != nil && time.Since(last) >= 250*time.Millisecond {
				progress(total)
				last = time.Now()
			}
		}
		if readErr == io.EOF {
			break
		}
		if readErr != nil {
			return readErr
		}
	}
	if progress != nil {
		progress(total)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	// The file can be rewritten in place or its directory entry replaced
	// while reading multi-GB components, including from progress callbacks.
	current, err := os.Stat(path)
	if err != nil {
		return err
	}
	after, err := snapshotOpenVideo(f)
	if err != nil {
		return err
	}
	if !before.same(after) || total != info.Size() || !filesnapshot.Same(info, current) {
		return errors.New("component changed during verification")
	}
	computed := hex.EncodeToString(hash.Sum(nil))
	if !strings.EqualFold(computed, digest) {
		return errComponentChecksum
	}
	// A local import or shared video encoder may have no download receipt.
	// Keep the actual verified digest for the first conditioning request.
	// Never use this cache to bypass explicit component verification.
	if reusable {
		rememberDigestEntry(path, conditioningDigestEntry{stamp: before.stamp, hash: computed, pendingIndex: true})
	}
	return nil
}
