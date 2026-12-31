package server

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/internal/filesnapshot"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
)

// A resident model holds the effective sidecar. Resolve later requests from
// the immutable manifest, including its original draft and any shards.
type profileDraftBinding struct {
	base *Model
	file os.FileInfo
}

func (m *Model) manifestModel() *Model {
	if m != nil && m.profileDraft != nil {
		return m.profileDraft.base
	}
	return m
}

func sameProfileDraft(a, b *profileDraftBinding) bool {
	if a == nil || b == nil {
		return a == b
	}
	return filesnapshot.Same(a.file, b.file)
}

func sameLoopAdapter(a, b os.FileInfo) bool {
	return a == nil && b == nil || filesnapshot.Same(a, b)
}

// Managed sidecars can be replaced without changing the manifest or any
// option. Check them again after native startup, outside the scheduler lock.
func (req *LlmRequest) checkStartupSidecars() error {
	if req.loopAdapter != nil {
		current, err := llm.Qwen4LoopFile()
		if err != nil {
			return fmt.Errorf("Looped T3 adapter: %w", err)
		}
		if !sameLoopAdapter(req.loopAdapter, current) {
			return errors.New("Looped T3 adapter changed while loading the model, retry the request")
		}
	}
	if bound := req.model.profileDraft; bound != nil {
		current, err := filesnapshot.Stat(req.model.DraftPath)
		if err != nil {
			return fmt.Errorf("profile draft: %w", err)
		}
		if !filesnapshot.Same(bound.file, current) {
			return errors.New("profile draft changed while loading the model, retry the request")
		}
	}
	return nil
}

// resolveProfileDrafter selects an independently installed local sidecar without
// changing the shared manifest or accepting a path from the inference request.
func resolveProfileDrafter(m *Model, opts api.Options) (*Model, error) {
	m = m.manifestModel()
	mode := opts.SpeculativeType
	if (mode != "draft-mtp" && mode != "draft-dflash" && mode != "draft-dflash2") || opts.DraftNumPredict <= 0 || len(m.ModelShardPaths) != 0 {
		return m, nil
	}
	root := envconfig.Models()
	blob := filepath.Base(m.ModelPath)
	digest := strings.TrimPrefix(blob, "sha256-")
	if blob == digest || manifest.ValidateDigest("sha256:"+digest) != nil || filepath.Join(root, "blobs", blob) != m.ModelPath {
		return m, nil
	}
	binding := filepath.Join(root, "drafts", "bindings", digest, mode+".gguf")
	info, err := os.Lstat(binding)
	if errors.Is(err, os.ErrNotExist) {
		return m, nil
	}
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("invalid local %s binding for target %s", mode, blob)
	}
	// Windows may lazily resolve a path-based FileInfo's file ID. Capture it
	// from a handle now so a later replacement at the same path is detectable.
	info, err = filesnapshot.Capture(binding, info)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("invalid local %s binding for target %s", mode, blob)
	}
	selected := *m
	selected.profileDraft = &profileDraftBinding{base: m, file: info}
	selected.DraftPath = binding
	selected.DraftShardPaths = nil
	return &selected, nil
}
