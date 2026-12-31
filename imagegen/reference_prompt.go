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
// Recheck file identity on the next run so model replacements take effect.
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

// Keep only the syntax decision, including a successful no-match for Qwen.
// A new run must open the path again, even when its mtime hasn't changed.
type referenceProbeResult struct {
	path, stamp string
	adapter     *imageReferenceAdapter
}

var referenceProbes struct {
	sync.Mutex
	recent [8]referenceProbeResult
	next   int
}

func detectImageReferenceAdapter(path string) *imageReferenceAdapter {
	ext := strings.ToLower(filepath.Ext(path))
	if ext != ".gguf" && ext != ".safetensors" {
		return nil
	}
	file, err := os.Open(path)
	if err != nil {
		return nil
	}
	defer file.Close()
	before, err := snapshotOpenVideo(file)
	reusable := err == nil && before.info.Mode().IsRegular() && before.stamp != "" && conditioningStampCanReuse(before.stamp)
	if reusable {
		// Import and catalog checks use the same header readers. Reuse their
		// decision only after opening and identifying the current file.
		if report, ok := inspections.lookup(inspectionKey{path, "diffusion_model", before.stamp}); ok {
			return report.adapter
		}
		referenceProbes.Lock()
		for _, probe := range referenceProbes.recent {
			if probe.path == path && probe.stamp == before.stamp {
				referenceProbes.Unlock()
				return probe.adapter
			}
		}
		referenceProbes.Unlock()
	}
	adapter, err := readImageReferenceAdapter(file, ext)
	if err != nil {
		return nil
	}
	if reusable {
		if after, err := snapshotOpenVideo(file); err == nil && before.same(after) {
			referenceProbes.Lock()
			referenceProbes.recent[referenceProbes.next] = referenceProbeResult{path, before.stamp, adapter}
			referenceProbes.next = (referenceProbes.next + 1) % len(referenceProbes.recent)
			referenceProbes.Unlock()
		}
	}
	return adapter
}

// Read model headers only, never weight payloads.
func readImageReferenceAdapter(file *os.File, ext string) (*imageReferenceAdapter, error) {
	switch ext {
	case ".gguf":
		metadata, err := gguf.ReadDiffusionMetadata(file, 32)
		if err != nil {
			return nil, err
		}
		names := newReferenceTensorNames()
		for name := range metadata.TensorTypes() {
			names.observe(name)
		}
		return names.adapter(), nil
	case ".safetensors":
		tensors, _, _, err := safetensors.ReadHeaderFromFile(file)
		if err != nil {
			return nil, err
		}
		return safetensorsReferenceAdapter(tensors), nil
	}
	return nil, nil
}

type referenceTensorNames map[string]bool

func newReferenceTensorNames() referenceTensorNames {
	names := make(referenceTensorNames)
	for _, adapter := range imageReferenceAdapters {
		for _, name := range adapter.required {
			names[name] = false
		}
		for _, name := range adapter.excluded {
			names[name] = false
		}
	}
	return names
}

func (names referenceTensorNames) observe(name string) {
	name = strings.TrimPrefix(strings.TrimPrefix(name, "model."), "diffusion_model.")
	if _, relevant := names[name]; relevant {
		names[name] = true
	}
}

func safetensorsReferenceAdapter(tensors map[string]safetensors.TensorInfo) *imageReferenceAdapter {
	// The header already indexes names. Probe just the recognized
	// spellings instead of sorting and copying the full tensor list.
	names := newReferenceTensorNames()
	for name := range names {
		for _, prefix := range [...]string{"", "model.", "diffusion_model.", "model.diffusion_model."} {
			if _, found := tensors[prefix+name]; found {
				names[name] = true
				break
			}
		}
	}
	return names.adapter()
}

func (names referenceTensorNames) adapter() *imageReferenceAdapter {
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
