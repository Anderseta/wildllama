package server

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/google/uuid"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/internal/filesnapshot"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
)

// A resident model holds the effective sidecar. Resolve later requests from
// the immutable manifest, including its original draft and any shards.
type profileDraftBinding struct {
	base     *Model
	file     os.FileInfo
	revision string
	volatile bool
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
	return (a.revision == b.revision || a.volatile && b.volatile) && filesnapshot.Same(a.file, b.file)
}

// Capture the change stamp and file ID on one handle. Size and mtime alone
// can survive replacing a sidecar, including restoring an older backup.
func snapshotProfileDraft(path string) (*profileDraftBinding, error) {
	before, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !before.Mode().IsRegular() {
		return nil, errors.New("invalid local draft binding, expected a regular file")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !filesnapshot.Same(before, info) {
		return nil, errors.New("profile draft changed during inspection")
	}
	revision, ok := filesnapshot.Stamp(f, info)
	if !ok {
		// Without a reliable change stamp, limit reuse to the resident
		// file ID. Never restore a persisted checkpoint from size/mtime.
		revision = uuid.NewString()
	}
	return &profileDraftBinding{file: info, revision: revision, volatile: !ok}, nil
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
		current, err := snapshotProfileDraft(req.model.DraftPath)
		if err != nil {
			return fmt.Errorf("profile draft: %w", err)
		}
		if !sameProfileDraft(bound, current) {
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
	snapshot, err := snapshotProfileDraft(binding)
	if errors.Is(err, os.ErrNotExist) {
		return m, nil
	}
	if err != nil {
		return nil, fmt.Errorf("invalid local %s binding for target %s: %w", mode, blob, err)
	}
	selected := *m
	snapshot.base = m
	selected.profileDraft = snapshot
	selected.DraftPath = binding
	selected.DraftShardPaths = nil
	return &selected, nil
}
