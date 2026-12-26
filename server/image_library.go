package server

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net/url"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"sort"
	"strings"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
)

// Library identities are server-generated path hashes. Destructive requests never
// accept a client-supplied path, and never recursively remove a model directory.
type imageLibraryComponent struct {
	ID           string   `json:"id"`
	Name         string   `json:"name"`
	Path         string   `json:"path"`
	Roles        []string `json:"roles"`
	Size         int64    `json:"size"`
	Ready        bool     `json:"ready"`
	Managed      bool     `json:"managed"`
	SourceURL    string   `json:"source_url,omitempty"`
	ProfileIDs   []string `json:"profile_ids"`
	ProfileNames []string `json:"profile_names"`
	PipelineIDs  []string `json:"pipeline_ids"`
	CanDelete    bool     `json:"can_delete"`
	DeleteReason string   `json:"delete_reason,omitempty"`

	// Display metadata only. The path and ID remain the sole file identity.
	OriginalName   string   `json:"original_name,omitempty"`
	VideoPackage   string   `json:"video_package,omitempty"`
	VideoProfiles  []string `json:"video_profiles,omitempty"`
	videoReference bool
	loraReceipt    string // Managed manifest verified to name this particular adapter.
}

type imageLibraryPipeline struct {
	ID           string   `json:"id"`
	Name         string   `json:"name"`
	ProfileIDs   []string `json:"profile_ids"`
	ProfileNames []string `json:"profile_names"`
	ComponentIDs []string `json:"component_ids"`
	CanRemove    bool     `json:"can_remove"`
	RemoveReason string   `json:"remove_reason,omitempty"`
	directory    string
}

type imageLibrary struct {
	ModelsDir  string                   `json:"models_dir"`
	Revision   uint64                   `json:"revision"`
	Components []*imageLibraryComponent `json:"components"`
	Pipelines  []*imageLibraryPipeline  `json:"pipelines"`
	Truncated  bool                     `json:"truncated"`
}

func imageLibraryPathKey(path string) string {
	path = filepath.Clean(path)
	if runtime.GOOS == "windows" {
		path = strings.ToLower(path)
	}
	return path
}

func imageLibraryID(path string) string {
	return imageLibraryKeyID(imageLibraryReferenceKey(path))
}

func imageLibraryKeyID(key string) string {
	hash := sha256.Sum256([]byte(key))
	return hex.EncodeToString(hash[:])
}

func imageLibraryReferenceKey(path string) string {
	if resolved, err := imagegen.ResolveMediaPath(path); err == nil {
		return imageLibraryPathKey(resolved)
	}
	return imageLibraryPathKey(path)
}

func appendImageUnique(values []string, value string) []string {
	if value == "" {
		return values
	}
	for _, existing := range values {
		if value == existing {
			return values
		}
	}
	return append(values, value)
}

func imageProfileComponents(profile imagegen.Profile, visit func(string, string)) {
	visit(profile.DiffusionModel, "diffusion_model")
	visit(profile.TextEncoder, "text_encoder")
	visit(profile.VAE, "vae")
	visit(profile.AudioVAE, "audio_vae")
	visit(profile.VisionEncoder, "vision_encoder")
	visit(profile.Tokenizer, "tokenizer")
	for _, lora := range profile.LoRAs {
		visit(lora.Path, "lora")
	}
	if profile.MOSSEditLoRA != nil {
		visit(profile.MOSSEditLoRA.Path, "lora")
	}
}

// Require every ancestor and the final entry to be a plain path. OpenRoot below
// also confines the actual rename/unlink if another process races this check.
func imageLibrarySafePath(root, path string) error {
	root, path = filepath.Clean(root), filepath.Clean(path)
	if !filepath.IsAbs(root) || root == filepath.Dir(root) || !filepath.IsAbs(path) {
		return errors.New("invalid managed image library root")
	}
	relative, err := filepath.Rel(root, path)
	if err != nil || relative == "." || !filepath.IsLocal(relative) {
		return errors.New("external files are preserved")
	}
	if err := imageWriteAllowed(path); err != nil {
		return err
	}
	for ancestor := path; ; ancestor = filepath.Dir(ancestor) {
		info, err := os.Lstat(ancestor)
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
		if err == nil && info.Mode()&(os.ModeSymlink|os.ModeIrregular) != 0 {
			return errors.New("linked or reparse paths cannot be deleted")
		}
		if filepath.Dir(ancestor) == ancestor {
			break
		}
	}
	return nil
}

func imageLibrarySource(component imagegen.Component) string {
	if validateImageLoRASource(component.Repo, component.Revision, "", false) != nil || component.Revision == "" || validateCreateFilePath(component.Filename) != nil || strings.Contains(component.Filename, "\\") {
		return ""
	}
	parts := strings.Split(component.Filename, "/")
	for i := range parts {
		parts[i] = url.PathEscape(parts[i])
	}
	return "https://huggingface.co/" + component.Repo + "/blob/" + component.Revision + "/" + strings.Join(parts, "/")
}

// Caller holds mu and videoProfileMu, stabilizing configuration and job admission during the
// metadata-only scan. No model hashes, tensor payloads, network or GPU are read.
func (v *imageService) imageLibraryLocked() (imageLibrary, error) {
	config := v.config
	result := imageLibrary{ModelsDir: config.ModelsDir, Revision: config.Revision,
		Components: []*imageLibraryComponent{}, Pipelines: []*imageLibraryPipeline{}}
	if v.configLoadFailed {
		result.Truncated = true
	} else if err := v.recoverImageLibraryDeletionLocked(); err != nil {
		return result, err
	}
	busy := v.closed || v.configLoadFailed
	for _, job := range v.jobs {
		busy = busy || job.executing || !imageTerminal(job.Status)
	}
	components := map[string]*imageLibraryComponent{}
	// Keep the identity stable across manifests, profiles and gallery entries
	// in a single scan. Never cache across deletions or profile changes.
	keys := map[string]string{}
	keyFor := func(path string) string {
		if key, ok := keys[path]; ok {
			return key
		}
		key := imageLibraryReferenceKey(path)
		keys[path] = key
		return key
	}
	add := func(path, role string) *imageLibraryComponent {
		if path == "" || !filepath.IsAbs(path) {
			return nil
		}
		key := keyFor(path)
		component := components[key]
		if component == nil {
			component = &imageLibraryComponent{ID: imageLibraryKeyID(key), Name: filepath.Base(path), Path: filepath.Clean(path),
				Roles: []string{}, ProfileIDs: []string{}, ProfileNames: []string{}, PipelineIDs: []string{}}
			component.Managed = imageLibrarySafePath(config.ModelsDir, path) == nil
			if info, err := os.Lstat(path); err == nil && info.Mode().IsRegular() {
				component.Size, component.Ready = info.Size(), info.Size() > 0
			}
			components[key] = component
			result.Components = append(result.Components, component)
		}
		component.Roles = appendImageUnique(component.Roles, role)
		return component
	}
	models, _, err := imagegen.Catalog(config.ModelsDir)
	if err != nil {
		return result, err
	}
	if len(models) >= 512 {
		result.Truncated = true
	}
	pipelineCounts := map[string]int{}
	for _, model := range models {
		pipelineCounts[model.ID]++
	}
	for _, model := range models {
		if len(model.Components) == 0 {
			// An unreadable manifest may still reference another pipeline's files.
			// Fail closed for physical deletion rather than guessing ownership.
			result.Truncated = true
		}
		pipeline := &imageLibraryPipeline{ID: model.ID, Name: model.Name, ProfileIDs: []string{}, ProfileNames: []string{}, ComponentIDs: []string{}, directory: model.Directory}
		if pipeline.Name == "" {
			pipeline.Name = model.ID
		}
		pipeline.CanRemove = !busy && imageLibrarySafePath(config.ModelsDir, filepath.Join(model.Directory, imagegen.ManifestName)) == nil
		if pipelineCounts[model.ID] > 1 || filepath.Base(model.Directory) != model.ID {
			pipeline.CanRemove = false
			result.Truncated = true
		}
		if !pipeline.CanRemove {
			pipeline.RemoveReason = "Finish or cancel image jobs before removing a managed pipeline."
		}
		for _, component := range model.Components {
			entry := add(component.Path, component.Role)
			if entry == nil {
				continue
			}
			entry.SourceURL = imageLibrarySource(component.Component)
			entry.Ready = entry.Ready && component.Ready
			entry.PipelineIDs = appendImageUnique(entry.PipelineIDs, model.ID)
			pipeline.ComponentIDs = appendImageUnique(pipeline.ComponentIDs, entry.ID)
		}
		imageProfileComponents(model.Profile, func(path, role string) {
			if entry := add(path, role); entry != nil {
				entry.PipelineIDs = appendImageUnique(entry.PipelineIDs, model.ID)
				pipeline.ComponentIDs = appendImageUnique(pipeline.ComponentIDs, entry.ID)
			}
		})
		for _, profile := range config.Profiles {
			if profile.ModelID == model.ID {
				pipeline.ProfileIDs = append(pipeline.ProfileIDs, profile.ID)
				pipeline.ProfileNames = append(pipeline.ProfileNames, profile.Name)
			}
		}
		result.Pipelines = append(result.Pipelines, pipeline)
	}
	for _, profile := range config.Profiles {
		imageProfileComponents(profile.Profile, func(path, role string) {
			if entry := add(path, role); entry != nil {
				entry.ProfileIDs = appendImageUnique(entry.ProfileIDs, profile.ID)
				entry.ProfileNames = appendImageUnique(entry.ProfileNames, profile.Name)
			}
		})
	}
	// Include unused components as well as registered pipelines. Bounded traversal
	// skips incoming downloads, links, and opaque directories; it never recurses
	// outside the configured model root.
	videoFiles := map[string]imagegen.InstalledComponent{}
	for _, part := range imagegen.VideoPackageFiles(config.ModelsDir) {
		videoFiles[imageLibraryPathKey(part.Path)] = part
	}
	visited := 0
	err = filepath.WalkDir(config.ModelsDir, func(path string, entry fs.DirEntry, walkErr error) error {
		if walkErr != nil {
			if errors.Is(walkErr, os.ErrNotExist) && path == config.ModelsDir {
				return nil
			}
			return walkErr
		}
		visited++
		if visited > 16384 {
			result.Truncated = true
			return fs.SkipAll
		}
		if entry.Type()&(os.ModeSymlink|os.ModeIrregular) != 0 {
			if entry.IsDir() {
				return fs.SkipDir
			}
			return nil
		}
		if entry.IsDir() {
			if path != config.ModelsDir && strings.HasPrefix(entry.Name(), ".") {
				return fs.SkipDir
			}
			// Guard the root and junction ancestors before WalkDir opens them.
			if path == config.ModelsDir {
				if imageLibrarySafePath(config.ModelsDir, filepath.Join(path, "library-probe")) != nil {
					return fs.SkipDir
				}
			} else if imageLibrarySafePath(config.ModelsDir, path) != nil {
				return fs.SkipDir
			}
			return nil
		}
		if part, ok := videoFiles[imageLibraryPathKey(path)]; ok {
			role := part.Role
			switch role {
			case "diffusion":
				role = "diffusion_model"
			case "wan_vocabulary":
				role = "tokenizer"
			}
			if component := add(path, role); component != nil {
				component.VideoPackage = filepath.Base(filepath.Dir(part.Path))
				if part.RecordedDownload() {
					component.SourceURL = imageLibrarySource(part.Component)
				}
			}
			return nil
		}
		extension := strings.ToLower(filepath.Ext(path))
		if entry.Name() == "wildimage-lora.json" {
			file, err := os.Open(path)
			if err != nil {
				return err
			}
			var asset imagegen.LoRAAsset
			err = readImageLibraryRecord(file, 65536, &asset)
			file.Close()
			if err == nil && filepath.Clean(asset.Path) == filepath.Join(filepath.Dir(path), "adapter"+strings.ToLower(filepath.Ext(asset.Filename))) {
				if component := add(asset.Path, "lora"); component != nil {
					component.SourceURL = imageLibrarySource(imagegen.Component{Repo: asset.Repo, Revision: asset.Revision, Filename: asset.Filename})
					if asset.ID == filepath.Base(filepath.Dir(path)) {
						component.OriginalName = filepath.Base(asset.Filename)
						if digest, err := hex.DecodeString(asset.ID); err == nil && len(digest) == sha256.Size &&
							filepath.Dir(path) == filepath.Join(config.ModelsDir, "loras", asset.ID) {
							component.loraReceipt = path
						}
					}
				}
			}
		}
		if extension == ".gguf" || extension == ".safetensors" {
			role := localImageRole(path)
			if role == "" {
				if existing := components[keyFor(path)]; existing != nil && len(existing.Roles) > 0 {
					return nil
				}
				role = "unknown"
			}
			add(path, role)
		}
		return nil
	})
	if err != nil {
		return result, err
	}
	// Video packages live inside the same model tree. Their independently
	// saved profiles can also reuse an image pipeline's encoder. Keep those
	// references separate from the image profiles removed with a pipeline.
	protectVideo := func(profile imagegen.Profile, label string) {
		imageProfileComponents(profile, func(path, role string) {
			// Include custom paths, missing files and JSON vocabularies too.
			// Video dependencies never become removable image profile IDs.
			if component := add(path, role); component != nil {
				component.videoReference = true
				component.VideoProfiles = appendImageUnique(component.VideoProfiles, label)
			}
		})
	}
	// Each MiniMax package shares its profile across both modes.
	for _, selection := range []struct{ mode, recipe string }{
		{"i2v", ""}, {"t2v", ""}, {"i2v", imagegen.MiniMaxVideoPackageID},
		{"i2v", imagegen.MiniMaxTinyPackageID},
	} {
		p, err := v.loadVideoRecipe(selection.mode, selection.recipe)
		if err != nil || p.Recipe != selection.recipe {
			result.Truncated = true
			continue
		}
		runtimeProfile := p.runtimeProfile(selection.mode)
		label := runtimeProfile.Name
		if selection.recipe == "" {
			label += " · " + strings.ToUpper(selection.mode)
		}
		protectVideo(runtimeProfile.Profile, label)
	}
	// Resumption uses the job's original profile even after configuration edits.
	if v.jobHistoryError != nil {
		result.Truncated = true
	}
	for _, job := range v.jobs {
		if job.Generation != nil && (job.canResumeVideo() || job.recoveryReadError != nil) {
			protectVideo(job.Generation.Profile.Profile, "Retomada de vídeo")
		}
	}
	for _, component := range result.Components {
		if len(component.Roles) > 1 {
			filtered := component.Roles[:0]
			for _, role := range component.Roles {
				if role != "unknown" && !(role == "vae" && slices.Contains(component.Roles, "audio_vae")) {
					filtered = append(filtered, role)
				}
			}
			component.Roles = filtered
		}
		sort.Strings(component.Roles)
		switch {
		case !component.Managed:
			component.DeleteReason = "External files and linked paths are preserved."
		case busy:
			component.DeleteReason = "Finish or cancel image jobs before deleting components."
		case component.videoReference:
			component.DeleteReason = "Referenced by a video profile or a resumable video job."
		case len(component.ProfileIDs) > 0 || len(component.PipelineIDs) > 0:
			component.DeleteReason = "Referenced by a pipeline or profile; remove its references first."
		case result.Truncated:
			component.DeleteReason = "The library scan was incomplete; deletion is disabled."
		default:
			component.CanDelete = true
		}
	}
	sort.Slice(result.Components, func(i, j int) bool { return result.Components[i].Path < result.Components[j].Path })
	return result, nil
}

func (s *Server) imageLibraryHandler(c *gin.Context) {
	v := s.imageService()
	v.libraryMu.Lock()
	v.mu.Lock()
	v.videoProfileMu.Lock()
	library, err := v.imageLibraryLocked()
	v.videoProfileMu.Unlock()
	v.mu.Unlock()
	v.libraryMu.Unlock()
	if err != nil {
		c.JSON(500, gin.H{"error": err.Error()})
		return
	}
	c.JSON(200, library)
}

type imageLibraryDeleteRequest struct {
	Kind            string `json:"kind"`
	ID              string `json:"id"`
	DeleteFiles     bool   `json:"delete_files"`
	Revision        uint64 `json:"revision"`
	ConfirmProfiles bool   `json:"confirm_profiles"`
}

func (s *Server) imageLibraryDeleteHandler(c *gin.Context) {
	var request imageLibraryDeleteRequest
	if !imageBind(c, &request) {
		return
	}
	if request.Kind != "component" && request.Kind != "pipeline" || request.ID == "" {
		c.JSON(400, gin.H{"error": "select an image library component or pipeline"})
		return
	}
	status, response := s.imageService().deleteImageLibraryEntry(request)
	c.JSON(status, response)
}

func (v *imageService) deleteImageLibraryEntry(request imageLibraryDeleteRequest) (int, gin.H) {
	v.libraryMu.Lock()
	defer v.libraryMu.Unlock()
	v.mu.Lock()
	defer v.mu.Unlock()
	// Keep video edits serialized with the last reference check and file removal.
	v.videoProfileMu.Lock()
	defer v.videoProfileMu.Unlock()
	if v.configLoadFailed {
		return 409, gin.H{"error": v.configError}
	}
	if request.Revision != v.config.Revision {
		return 409, gin.H{"error": "image configuration changed; refresh before deleting"}
	}
	library, err := v.imageLibraryLocked()
	if err != nil {
		return 500, gin.H{"error": err.Error()}
	}
	next := cloneImageConfig(v.config)
	paths := []string{}
	deletedFiles, retainedFiles := 0, 0
	removeComponent := func(component *imageLibraryComponent) {
		paths = append(paths, component.Path)
		if component.loraReceipt != "" {
			paths = append(paths, component.loraReceipt)
		}
		deletedFiles++
	}
	if request.Kind == "component" {
		var selected *imageLibraryComponent
		for _, component := range library.Components {
			if component.ID == request.ID {
				selected = component
			}
		}
		if selected == nil {
			return 404, gin.H{"error": "image component no longer exists"}
		}
		if !request.DeleteFiles || !selected.CanDelete {
			return 409, gin.H{"error": "only unreferenced managed component files can be deleted", "reason": selected.DeleteReason}
		}
		removeComponent(selected)
	} else {
		var selected *imageLibraryPipeline
		for _, pipeline := range library.Pipelines {
			if pipeline.ID == request.ID {
				selected = pipeline
			}
		}
		if selected == nil {
			return 404, gin.H{"error": "image pipeline no longer exists"}
		}
		if !selected.CanRemove || library.Truncated && request.DeleteFiles {
			return 409, gin.H{"error": "finish image jobs and refresh the complete library before removing a pipeline"}
		}
		if len(selected.ProfileIDs) > 0 && !request.ConfirmProfiles {
			return 409, gin.H{"error": "confirm removal of this pipeline's image profiles", "profile_ids": selected.ProfileIDs}
		}
		keptProfiles := make([]imageProfile, 0, len(next.Profiles))
		removedProfiles := map[string]bool{}
		for _, profile := range next.Profiles {
			if profile.ModelID == selected.ID {
				removedProfiles[profile.ID] = true
			} else {
				keptProfiles = append(keptProfiles, profile)
			}
		}
		next.Profiles = keptProfiles
		if removedProfiles[next.DefaultProfileID] {
			next.DefaultProfileID = ""
			if len(keptProfiles) > 0 {
				next.DefaultProfileID = keptProfiles[0].ID
			}
		}
		paths = append(paths, filepath.Join(selected.directory, imagegen.ManifestName))
		if request.DeleteFiles {
			paths = append(paths, filepath.Join(selected.directory, "local-copy-verification.json"))
		}
		for _, component := range library.Components {
			belongs, shared := false, component.videoReference
			for _, pipeline := range component.PipelineIDs {
				belongs = belongs || pipeline == selected.ID
				shared = shared || pipeline != selected.ID
			}
			if !belongs {
				continue
			}
			for _, profile := range component.ProfileIDs {
				shared = shared || !removedProfiles[profile]
			}
			if request.DeleteFiles && component.Managed && !shared {
				removeComponent(component)
			} else {
				retainedFiles++
			}
		}
	}
	next.Revision++
	if err := validateImageConfig(next); err != nil {
		return 400, gin.H{"error": err.Error()}
	}
	if err := v.removeImageLibraryPathsLocked(paths, next); err != nil {
		return 500, gin.H{"error": err.Error()}
	}
	updated, err := v.imageLibraryLocked()
	if err != nil {
		return 200, gin.H{"removed": true, "deleted_files": deletedFiles, "retained_files": retainedFiles, "config": next, "refresh_error": err.Error()}
	}
	return 200, gin.H{"removed": true, "deleted_files": deletedFiles, "retained_files": retainedFiles, "config": next, "library": updated}
}

type imageLibraryMovedFile struct {
	Original  string `json:"original"`
	Temporary string `json:"temporary"`
}

type imageLibraryDeletion struct {
	ModelsDir string                  `json:"models_dir"`
	Revision  uint64                  `json:"revision"`
	Moved     []imageLibraryMovedFile `json:"moved"`
}

const (
	maxLibraryReceiptBytes = 4 << 20
	maxLibraryMoves        = 16384
)

// A valid prefix is insufficient to authorize any destructive action.
func readImageLibraryRecord(file io.Reader, limit int64, dst any) error {
	data, err := io.ReadAll(io.LimitReader(file, limit+1))
	if err != nil {
		return err
	}
	if int64(len(data)) > limit {
		return errors.New("image library record too large")
	}
	return json.Unmarshal(data, dst)
}

// A small durable receipt makes a crash between rename, config publication and
// unlink recoverable: restore before publication, finish deletion afterwards.
func (v *imageService) recoverImageLibraryDeletionLocked() (recoveryErr error) {
	defer func() { v.libraryError = recoveryErr }()
	receiptPath := filepath.Join(v.root, "library-delete.json")
	file, err := os.Open(receiptPath)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	var receipt imageLibraryDeletion
	err = readImageLibraryRecord(file, maxLibraryReceiptBytes, &receipt)
	file.Close()
	if err != nil || receipt.ModelsDir != v.config.ModelsDir || len(receipt.Moved) > maxLibraryMoves || receipt.Revision == 0 {
		return errors.New("invalid pending image library cleanup receipt")
	}
	for _, moved := range receipt.Moved {
		if !filepath.IsLocal(moved.Original) || !filepath.IsLocal(moved.Temporary) || filepath.Dir(moved.Original) != filepath.Dir(moved.Temporary) || !strings.HasPrefix(filepath.Base(moved.Temporary), ".delete-") {
			return errors.New("invalid pending library cleanup identity")
		}
		for _, path := range []string{moved.Original, moved.Temporary} {
			if err := imageLibrarySafePath(receipt.ModelsDir, filepath.Join(receipt.ModelsDir, path)); err != nil {
				return err
			}
		}
	}
	root, err := os.OpenRoot(receipt.ModelsDir)
	if err != nil {
		return err
	}
	defer root.Close()
	for _, moved := range receipt.Moved {
		info, err := root.Lstat(moved.Temporary)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil || !info.Mode().IsRegular() {
			return errors.New("pending library cleanup entry changed")
		}
		if v.config.Revision >= receipt.Revision {
			err = root.Remove(moved.Temporary)
		} else {
			if _, err := root.Lstat(moved.Original); !errors.Is(err, os.ErrNotExist) {
				return errors.New("library cleanup cannot restore an occupied path")
			}
			err = root.Rename(moved.Temporary, moved.Original)
		}
		if err != nil {
			return err
		}
	}
	return os.Remove(receiptPath)
}

func (v *imageService) removeImageLibraryPathsLocked(paths []string, next imageConfig) error {
	rootPath := v.config.ModelsDir
	for _, path := range paths {
		if err := imageLibrarySafePath(rootPath, path); err != nil {
			return err
		}
	}
	root, err := os.OpenRoot(rootPath)
	if err != nil {
		return err
	}
	defer root.Close()
	receipt := imageLibraryDeletion{ModelsDir: rootPath, Revision: next.Revision, Moved: []imageLibraryMovedFile{}}
	for _, path := range paths {
		relative, _ := filepath.Rel(rootPath, path)
		info, err := root.Lstat(relative)
		if errors.Is(err, os.ErrNotExist) {
			continue
		}
		if err != nil || !info.Mode().IsRegular() {
			return fmt.Errorf("library entry changed before deletion: %s", relative)
		}
		temporary := filepath.Join(filepath.Dir(relative), ".delete-"+newImageID())
		receipt.Moved = append(receipt.Moved, imageLibraryMovedFile{relative, temporary})
	}
	receiptPath := filepath.Join(v.root, "library-delete.json")
	// Refuse an operation we wouldn't be able to recover after a restart.
	if len(receipt.Moved) > maxLibraryMoves || receipt.Revision == 0 {
		return errors.New("invalid image library deletion bounds")
	}
	if err := writeImageJSONBounded(receiptPath, receipt, maxLibraryReceiptBytes); err != nil {
		return err
	}
	rollback := func() {
		_ = v.recoverImageLibraryDeletionLocked()
	}
	for _, moved := range receipt.Moved {
		if err := root.Rename(moved.Original, moved.Temporary); err != nil {
			rollback()
			return err
		}
	}
	if err := writeImageJSON(filepath.Join(v.root, "config.json"), next); err != nil {
		rollback()
		return err
	}
	v.config = next
	if err := v.recoverImageLibraryDeletionLocked(); err != nil {
		return err
	}
	for _, file := range receipt.Moved {
		// Only empty directories are removed. No original, unrecognized file or
		// shared component can disappear as a side effect of pipeline cleanup.
		if directory := filepath.Dir(file.Original); directory != "." {
			_ = root.Remove(directory)
		}
	}
	return nil
}
