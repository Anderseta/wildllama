package server

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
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
	return a.file.Size() == b.file.Size() && a.file.ModTime().Equal(b.file.ModTime()) && os.SameFile(a.file, b.file)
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
	f, err := os.Open(binding)
	if err != nil {
		return nil, err
	}
	info, err = f.Stat()
	f.Close()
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
