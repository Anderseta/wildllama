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

// resolveProfileDrafter selects an independently installed local sidecar without
// changing the shared manifest or accepting a path from the inference request.
func resolveProfileDrafter(m *Model, opts api.Options) (*Model, error) {
	mode := opts.SpeculativeType
	if (mode != "draft-mtp" && mode != "draft-dflash") || opts.DraftNumPredict <= 0 || len(m.ModelShardPaths) != 0 {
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
	selected := *m
	selected.DraftPath = binding
	selected.DraftShardPaths = nil
	return &selected, nil
}
