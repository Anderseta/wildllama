package server

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"math"
	"os"
	"path"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

type huggingFaceFile struct {
	Filename string `json:"rfilename"`
	Size     int64  `json:"size"`
	LFS      struct {
		SHA256 string `json:"sha256"`
		Size   int64  `json:"size"`
	} `json:"lfs"`
}

func normalizeHuggingFaceFile(file huggingFaceFile) huggingFaceFile {
	if file.Size == 0 && file.LFS.Size > 0 {
		file.Size = file.LFS.Size
	}
	return file
}

func validateHuggingFaceFile(file huggingFaceFile) error {
	// Invalid numeric suffixes must not turn an incomplete shard into a
	// seemingly valid standalone GGUF.
	_, index, count, split := splitGGUFName(file.Filename)
	if (split && index >= count) || (!split && splitGGUFNameRe.MatchString(path.Base(file.Filename))) {
		return fmt.Errorf("%w: invalid shard index or count in %q", errInvalidSplitGGUF, file.Filename)
	}
	if file.Size <= 0 || file.Size != file.LFS.Size || manifest.ValidateDigest("sha256:"+file.LFS.SHA256) != nil {
		return fmt.Errorf("missing or inconsistent SHA-256/size for %q", file.Filename)
	}
	return nil
}

func huggingFaceDownloadSize(files []huggingFaceFile) (int64, error) {
	var total int64
	for _, file := range files {
		if file.Size <= 0 || file.Size > math.MaxInt64-total {
			return 0, errors.New("Hugging Face model size exceeds supported range")
		}
		total += file.Size
	}
	return total, nil
}

func huggingFaceFileGroup(filename string) string {
	if prefix, _, _, split := splitGGUFName(filename); split {
		return path.Join(path.Dir(filename), prefix)
	}
	return filename
}

var huggingFaceProjectorMarker = regexp.MustCompile(`(?i)(?:^|[-_. ])mmproj(?:[-_. ]|$)`)

func isHuggingFaceProjector(filename string) bool {
	name := path.Base(filename)
	// Retain existing prefix names and recognize a separated marker after the
	// model name. Inspect only the basename, never a parent directory.
	return strings.HasPrefix(strings.ToLower(name), "mmproj") || huggingFaceProjectorMarker.MatchString(name)
}

// Reserve only a standalone directory or filename prefix for draft heads.
// Main models with embedded MTP also use MTP in the middle of their name.
var huggingFaceDraftMarker = regexp.MustCompile(`(?i)(?:^|/)(?:mtp|dflash(?:[-_. ]?2)?|dspark|eagle[-_. ]?3)(?:/|[-_. ][^/]*$|$)`)

func isHuggingFaceDraftHead(filename string) bool {
	return huggingFaceDraftMarker.MatchString(filename)
}

var huggingFaceLoRAMarker = regexp.MustCompile(`(?i)(?:^|[-_. ])(?:(?:(with|merged)[-_. ])?lora|adapter_model)(?:[-_. ](?:` + huggingFaceQuantPattern + `))?$`)

func isHuggingFaceLoRA(filename string) bool {
	base := path.Base(filename)
	if prefix, _, _, split := splitGGUFName(base); split {
		base = prefix
	} else {
		base = strings.TrimSuffix(base, path.Ext(base))
	}
	// A standalone adapter marker can be followed by a quantization.
	// Retain full models explicitly named "with LoRA" or "merged LoRA".
	match := huggingFaceLoRAMarker.FindStringSubmatch(base)
	return match != nil && match[1] == ""
}

var museAssistantMarker = regexp.MustCompile(`(?i)^dflash(?:[-_. ]?2)?[-_. ]muse[-_ ]?glimmer[-_. ]`)

func isMuseAssistantFile(filename string) bool {
	if !museAssistantMarker.MatchString(path.Base(filename)) || !strings.EqualFold(path.Ext(filename), ".gguf") || isHuggingFaceLoRA(filename) {
		return false
	}
	_, _, _, split := splitGGUFName(filename)
	return !split
}

func validateHuggingFaceProjector(files []huggingFaceFile) error {
	for _, file := range files {
		if err := validateHuggingFaceFile(file); err != nil {
			return err
		}
		if _, _, count, split := splitGGUFName(file.Filename); split && count > 1 {
			return errors.New("split vision projectors are not supported; choose a single-file mmproj GGUF")
		}
	}
	if len(files) > 1 {
		return errors.New("duplicate Hugging Face vision projector")
	}
	return nil
}

func selectHuggingFaceGGUF(files []huggingFaceFile, tag string, choices ...huggingFaceSelection) ([]huggingFaceFile, error) {
	var choice huggingFaceSelection
	if len(choices) > 0 {
		choice = choices[0]
	}
	if err := choice.validate(); err != nil {
		return nil, err
	}
	groups := make(map[string][]huggingFaceFile)
	projectorGroups := map[string][]huggingFaceFile{}
	var draft *huggingFaceFile
	for _, file := range files {
		file = normalizeHuggingFaceFile(file)
		if !strings.HasSuffix(strings.ToLower(file.Filename), ".gguf") {
			continue
		}
		if !validHuggingFaceGGUFPath(file.Filename) {
			// The catalog ignores unsupported siblings. Never download one or
			// let it prevent selection of a different, valid file.
			continue
		}
		if isHuggingFaceProjector(file.Filename) {
			key := huggingFaceFileGroup(file.Filename)
			projectorGroups[key] = append(projectorGroups[key], file)
			continue
		}
		if isMuseAssistantFile(file.Filename) {
			if choice.Draft == file.Filename {
				if draft != nil {
					return nil, errors.New("duplicate Hugging Face DFlash-2 assistant")
				}
				draft = &file
			}
			continue
		}
		if isHuggingFaceLoRA(file.Filename) {
			continue
		}
		// Keep explicit file imports available for pairing an external draft.
		key := huggingFaceFileGroup(file.Filename)
		if isHuggingFaceDraftHead(file.Filename) && (choice.File == "" || huggingFaceFileGroup(choice.File) != key) {
			continue
		}
		groups[key] = append(groups[key], file)
	}
	var selected []huggingFaceFile
	var quant *regexp.Regexp
	latest := strings.EqualFold(tag, "latest")
	filenameTag := strings.EqualFold(path.Ext(tag), ".gguf")
	// Use the catalog's filename-first label, even for a short tag like
	// Q4. A Q8_0 weight in a Q4_K_M folder must never count as Q4.
	label := huggingFaceQuantLabel(tag)
	byQuant := label != "" && strings.EqualFold(label, tag)
	shortQuant := len(label) == 2 && label[0] == 'Q'
	if choice.File == "" && !latest && !byQuant && !filenameTag {
		quant = regexp.MustCompile(`(?i)(?:^|[-_.])` + regexp.QuoteMeta(tag) + `(?:[-_.]|$)`)
	}
	for key, group := range groups {
		var match bool
		switch {
		case choice.File != "":
			match = slices.ContainsFunc(group, func(file huggingFaceFile) bool { return file.Filename == choice.File })
		case filenameTag:
			// A filename can also be the suffix of another variant's name.
			// Match the actual file, including a shard's index and count.
			match = slices.ContainsFunc(group, func(file huggingFaceFile) bool { return strings.EqualFold(file.Filename, tag) })
		case latest:
			match = len(groups) == 1 || huggingFaceQuantLabel(key) == "Q4_K_M"
		case byQuant:
			actual := huggingFaceQuantLabel(key)
			match = actual == label || (shortQuant && strings.HasPrefix(actual, label+"_"))
		default:
			match = quant.MatchString(key)
		}
		if !match {
			continue
		}
		if selected != nil {
			return nil, errors.New("multiple GGUF variants match this tag; specify the GGUF filename")
		}
		selected = group
	}
	if len(selected) == 0 {
		return nil, fmt.Errorf("no Hugging Face GGUF files match %q", tag)
	}
	slices.SortFunc(selected, func(a, b huggingFaceFile) int { return strings.Compare(a.Filename, b.Filename) })
	for position, file := range selected {
		if _, index, count, split := splitGGUFName(file.Filename); split {
			if int(count) != len(selected) || int(index) != position {
				return nil, fmt.Errorf("%w: missing or duplicate Hugging Face shard", errInvalidSplitGGUF)
			}
		} else if len(selected) > 1 {
			return nil, fmt.Errorf("%w: duplicate Hugging Face filename %q", errInvalidSplitGGUF, file.Filename)
		}
	}
	var projectors []huggingFaceFile
	if choice.Projector != nil {
		projector := *choice.Projector
		if projector == "none" || projector == "" {
			projectors = nil
		} else {
			for _, group := range projectorGroups {
				if slices.ContainsFunc(group, func(file huggingFaceFile) bool { return file.Filename == projector }) {
					projectors = group
					break
				}
			}
			if len(projectors) == 0 {
				return nil, fmt.Errorf("Hugging Face vision projector not found: %q", projector)
			}
		}
	} else if len(projectorGroups) > 1 {
		return nil, errors.New("multiple Hugging Face vision projectors; import the selected files explicitly")
	} else {
		for _, group := range projectorGroups {
			projectors = group
		}
	}
	if err := validateHuggingFaceProjector(projectors); err != nil {
		return nil, err
	}
	selected = append(selected, projectors...)
	if choice.Draft != "" {
		if draft == nil {
			return nil, fmt.Errorf("Hugging Face Muse Glimmer DFlash-2 assistant not found: %q", choice.Draft)
		}
		selected = append(selected, *draft)
	}
	if len(selected) > maxCreateFiles {
		return nil, errors.New("too many Hugging Face GGUF files")
	}
	for _, file := range selected {
		if err := validateHuggingFaceFile(file); err != nil {
			return nil, err
		}
	}
	if _, err := huggingFaceDownloadSize(selected); err != nil {
		return nil, err
	}
	return selected, nil
}

func pullHuggingFaceGGUF(ctx context.Context, name model.Name, runner string, options *registryOptions, fn func(api.ProgressResponse)) error {
	if name.ProtocolScheme == "http" && !options.Insecure {
		return errInsecureProtocol
	}
	if runner != "" && runner != "llamacpp" {
		return fmt.Errorf("Hugging Face GGUF requires the llamacpp runner, not %q", runner)
	}
	fn(api.ProgressResponse{Status: "resolving Hugging Face GGUF shards"})
	repository, err := readHuggingFaceRepository(ctx, name, options)
	if err != nil {
		return err
	}
	files, err := selectHuggingFaceGGUF(repository.Files, name.Tag, options.HuggingFace)
	if err != nil {
		hasSafetensors := slices.ContainsFunc(repository.Files, func(file huggingFaceFile) bool {
			return isHuggingFaceSafetensors(normalizeHuggingFaceFile(file).Filename)
		})
		if hasSafetensors && !slices.ContainsFunc(repository.Files, func(file huggingFaceFile) bool {
			return strings.HasSuffix(strings.ToLower(normalizeHuggingFaceFile(file).Filename), ".gguf")
		}) {
			return errors.New("this Hugging Face repository publishes Safetensors weights; choose a GGUF release for the llama.cpp runner")
		}
		return err
	}
	if repository.SHA == "" {
		return errors.New("missing Hugging Face repository revision; refresh available files")
	}
	// Record concrete choices, including an implicitly selected projector
	// or its absence. A resumed transfer must not follow a changed branch.
	resolved := options.HuggingFace
	if resolved.File == "" {
		resolved.File = files[0].Filename
	}
	projector := "none"
	for _, file := range files {
		if isHuggingFaceProjector(file.Filename) {
			projector = file.Filename
			break
		}
	}
	resolved.Projector = &projector
	resolved.Revision = repository.SHA
	if err := resolved.validate(); err != nil {
		return err
	}
	selection := model.HuggingFaceSelection(resolved)
	fn(api.ProgressResponse{Status: "resolved Hugging Face GGUF files", DownloadSelection: &selection})
	if err := ctx.Err(); err != nil {
		return err
	}
	opts := *options
	opts.HuggingFace = resolved
	return importHuggingFaceFiles(ctx, name, files, nil, &opts, fn)
}

func importHuggingFaceFiles(ctx context.Context, name model.Name, files []huggingFaceFile, tokenizer []byte, options *registryOptions, fn func(api.ProgressResponse)) error {
	target := name.LocalName()
	oldDigests, _ := manifest.ReferencedBlobDigestsForName(target)
	local := make(map[string]string, len(files))
	var completed int64
	total, err := huggingFaceDownloadSize(files)
	if err != nil {
		return err
	}
	digests := make([]string, 0, len(files))
	for _, file := range files {
		digests = append(digests, "sha256:"+file.LFS.SHA256)
	}
	if err := manifest.PinDownload(name, digests); err != nil {
		return err
	}
	var temporaryInputs []string
	for index, file := range files {
		report := func(progress api.ProgressResponse) {
			progress.OverallTotal = total
			progress.OverallCompleted = completed + max(0, min(progress.Completed, file.Size))
			progress.File, progress.FileIndex, progress.FileCount = file.Filename, index+1, len(files)
			fn(progress)
		}
		report(api.ProgressResponse{Status: fmt.Sprintf("downloading Hugging Face file %d/%d: %s", index+1, len(files), file.Filename)})
		digest := "sha256:" + file.LFS.SHA256
		opts := downloadOpts{n: name, digest: digest, size: file.Size, regOpts: options, fn: report}
		if tokenizer != nil {
			opts.pinnedSource = bitcosURL(file.Filename)
		}
		cached, err := downloadBlob(ctx, opts)
		if err != nil {
			return err
		}
		blob, err := manifest.BlobsPath(digest)
		if err != nil {
			return err
		}
		info, err := os.Stat(blob)
		if err != nil {
			return err
		}
		if info.Size() != file.Size {
			return fmt.Errorf("unexpected size for Hugging Face GGUF %q", file.Filename)
		}
		if !cached || tokenizer != nil {
			report(api.ProgressResponse{Status: "verifying sha256 digest", Digest: digest, Total: file.Size, Completed: file.Size})
			var verifyErr error
			if cached {
				verifyErr = verifyBlobContext(ctx, digest)
			} else {
				verifyErr = verifyDownloadedBlob(ctx, digest)
			}
			if verifyErr != nil {
				return verifyErr
			}
		}
		if tokenizer != nil && !cached {
			temporaryInputs = append(temporaryInputs, digest)
		}
		local[file.Filename] = digest
		completed += file.Size
	}
	finishedDownload := func(progress api.ProgressResponse) {
		progress.OverallTotal, progress.OverallCompleted = total, completed
		fn(progress)
	}
	config := new(model.ConfigV2)
	if tokenizer != nil {
		digest, err := convertBitcos(ctx, local, tokenizer, fn)
		if err != nil {
			return err
		}
		if err := manifest.PinDownload(name, append(digests, digest)); err != nil {
			return err
		}
		local = map[string]string{"bitcos-v1.gguf": digest}
		config.FileType = "BITCOS-V1"
		config.ModelType = "35B-A3B"
	}
	finishedDownload(api.ProgressResponse{Status: "importing downloaded Hugging Face model"})
	var draftFiles map[string]string
	if options != nil && options.HuggingFace.Draft != "" {
		filename := options.HuggingFace.Draft
		digest := local[filename]
		if tokenizer != nil || digest == "" || !isMuseAssistantFile(filename) {
			return errors.New("invalid DFlash-2 assistant selection")
		}
		draftFiles = map[string]string{filename: digest}
		delete(local, filename)
	}
	layers, err := convertModelFromFiles(ctx, local, finishedDownload)
	if err != nil {
		return err
	}
	if len(draftFiles) > 0 {
		// Verify the pair before replacing an existing manifest. A similarly
		// named GGUF must not silently become another target model layer.
		blob, err := manifest.BlobsPath(draftFiles[options.HuggingFace.Draft])
		if err != nil {
			return err
		}
		assistant, err := llm.LoadModel(blob, 1024)
		if err != nil {
			return err
		}
		i := slices.IndexFunc(layers, func(l *modelLayer) bool { return l.MediaType == manifest.MediaTypeImageModel })
		if i < 0 {
			return errors.New("missing Muse Glimmer target")
		}
		if err := llm.ValidateMuseAssistant(layers[i].GGUF, assistant, 0); err != nil {
			return err
		}
		draft, err := convertDraftModelFromFiles(ctx, draftFiles, finishedDownload)
		if err != nil {
			return err
		}
		layers = append(layers, draft...)
	}
	if err := createModel(ctx, api.CreateRequest{Model: target.DisplayShortest(), Files: local, DraftFiles: draftFiles}, target, layers, config, finishedDownload); err != nil {
		return err
	}
	origin := manifest.ModelOriginRecord{Source: name.DisplayShortest(), DownloadedAt: time.Now().UTC()}
	if tokenizer == nil {
		selection := model.HuggingFaceSelection(options.HuggingFace)
		origin.HuggingFace = &selection
	}
	if err := manifest.SetModelOrigin(target, origin); err != nil {
		return err
	}
	if err := manifest.ReleaseDownloadPin(name); err != nil {
		slog.Warn("could not release completed Hugging Face download", "model", name.String(), "error", err)
	}
	// With NOPRUNE only clean up newly downloaded, transient conversion
	// inputs. Preserve pre-existing cached blobs and prior model layers.
	candidates := oldDigests
	if envconfig.NoPrune() {
		candidates = temporaryInputs
	} else if tokenizer != nil {
		candidates = append(candidates, digests...)
	}
	if len(candidates) > 0 {
		removed, err := manifest.RemoveUnreferencedBlobs(candidates...)
		removeGGUFMetadata(removed...)
		if err != nil {
			return err
		}
	}
	finishedDownload(api.ProgressResponse{Status: "success"})
	return nil
}
