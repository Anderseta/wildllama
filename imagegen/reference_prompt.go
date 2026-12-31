package imagegen

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"

	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/fs/safetensors"
)

var imageReferenceTag = regexp.MustCompile(`<image([1-9][0-9]*)>`)

// Reference syntax adapters. Add one entry for each architecture that needs
// a spelling other than <imageN>. Match by tensor names, which also works for
// imported and renamed models. Qwen Image 2.1 and unknown models pass through.
type imageReferenceAdapter struct {
	family   string
	format   string
	required []string
	excluded []string
}

var imageReferenceAdapters = []imageReferenceAdapter{
	{ // MiniMax H3 Image; the video model has an additional audio projection.
		family:   "minimax-h3-image",
		format:   "<Picture %d>",
		required: []string{"video_patch_proj.weight", "condition_proj.weight"},
		excluded: []string{"audio_patch_proj.weight"},
	},
}

// Keep the canonical form in the request and history. Only adapt the text
// passed to a known model that needs a different spelling.
func (p Profile) runnerReferencePrompts(count int, positive, negative string) (string, string) {
	if count == 0 || (!imageReferenceTag.MatchString(positive) && !imageReferenceTag.MatchString(negative)) {
		return positive, negative
	}
	return formatReferencePrompts(p.imageReferenceFormat(), count, positive, negative)
}

func formatReferencePrompts(format string, count int, positive, negative string) (string, string) {
	if format == "" {
		return positive, negative
	}
	replace := func(tag string) string {
		number, err := strconv.Atoi(tag[len("<image") : len(tag)-1])
		if err != nil || number > count {
			return tag
		}
		return fmt.Sprintf(format, number)
	}
	return imageReferenceTag.ReplaceAllStringFunc(positive, replace),
		imageReferenceTag.ReplaceAllStringFunc(negative, replace)
}

// An edit can need the same model header for its prompt, series and allocator.
// Drop the lookup at the end of the run so model replacements take effect.
func (p Profile) withReferenceProbe() Profile {
	path := p.DiffusionModel
	p.lookupReferenceAdapter = sync.OnceValue(func() *imageReferenceAdapter {
		return detectImageReferenceAdapter(path)
	})
	return p
}

func (p Profile) referenceAdapter() *imageReferenceAdapter {
	if p.lookupReferenceAdapter != nil {
		return p.lookupReferenceAdapter()
	}
	return detectImageReferenceAdapter(p.DiffusionModel)
}

func (p Profile) imageReferenceFormat() string {
	if adapter := p.referenceAdapter(); adapter != nil {
		return adapter.format
	}
	return ""
}

// Read model headers only, never weight payloads.
func detectImageReferenceAdapter(path string) *imageReferenceAdapter {
	names := make(map[string]bool)
	for _, adapter := range imageReferenceAdapters {
		for _, name := range adapter.required {
			names[name] = false
		}
		for _, name := range adapter.excluded {
			names[name] = false
		}
	}
	switch strings.ToLower(filepath.Ext(path)) {
	case ".gguf":
		file, err := os.Open(path)
		if err != nil {
			return nil
		}
		defer file.Close()
		metadata, err := gguf.ReadDiffusionMetadata(file, 32)
		if err != nil {
			return nil
		}
		for name := range metadata.TensorTypes() {
			name = strings.TrimPrefix(strings.TrimPrefix(name, "model."), "diffusion_model.")
			if _, relevant := names[name]; relevant {
				names[name] = true
			}
		}
	case ".safetensors":
		tensors, err := safetensors.OpenForExtraction(path)
		if err != nil {
			return nil
		}
		defer tensors.Close()
		// The extractor already indexed the names. Probe just the recognized
		// spellings instead of sorting and copying the full tensor list.
		for name := range names {
			for _, prefix := range [...]string{"", "model.", "diffusion_model.", "model.diffusion_model."} {
				if tensors.HasTensor(prefix + name) {
					names[name] = true
					break
				}
			}
		}
	}
adapters:
	for i := range imageReferenceAdapters {
		adapter := &imageReferenceAdapters[i]
		for _, name := range adapter.required {
			if !names[name] {
				continue adapters
			}
		}
		for _, name := range adapter.excluded {
			if names[name] {
				continue adapters
			}
		}
		return adapter
	}
	return nil
}
