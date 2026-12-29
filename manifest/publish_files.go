package manifest

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// checkInstalledLocked runs under manifestStoreMu just before switching a
// tag. Conversion, transfers and hashing run outside the lock. A prune or
// deletion can retire a layer in between even if the source tag is unchanged.
// Only inspect metadata here, and stat each distinct file at most once.
func checkInstalledLocked(ctx context.Context, m *Manifest, selected string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := m.ValidatePullMetadata(); err != nil {
		return err
	}
	root, err := BlobsPath("")
	if err != nil {
		return err
	}
	seen := make(map[string]int64)
	check := func(layer Layer) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		// All descriptors have passed ValidatePullMetadata. Reuse the
		// directory instead of ensuring its existence once per tensor.
		file := strings.Replace(layer.Digest, ":", "-", 1)
		size, ok := seen[file]
		if !ok {
			info, err := os.Stat(filepath.Join(root, file))
			if err != nil {
				return fmt.Errorf("verify local layer %s: %w", layer.Digest, err)
			}
			if !info.Mode().IsRegular() {
				return fmt.Errorf("local layer %s is not a regular file", layer.Digest)
			}
			size = info.Size()
			seen[file] = size
		}
		// A zero size also means unknown for older registries.
		if layer.Size > 0 && size != layer.Size {
			return fmt.Errorf("local layer %s has %d bytes, expected %d", layer.Digest, size, layer.Size)
		}
		return nil
	}
	checkModel := func(local *Manifest) error {
		if local.Config.Digest != "" {
			if err := check(local.Config); err != nil {
				return err
			}
		}
		for _, layer := range local.Layers {
			if err := check(layer); err != nil {
				return err
			}
		}
		return nil
	}
	if m.MediaType != MediaTypeManifestList {
		if selected != "" {
			return fmt.Errorf("unexpected selected child for a single manifest")
		}
		return checkModel(m)
	}
	// A pull materializes just its chosen variant. Local list creation
	// and copies already narrowed to installed variants require them all.
	for _, entry := range m.Manifests {
		if selected != "" && !SameDigest(entry.BlobDigest(), selected) {
			continue
		}
		if err := ctx.Err(); err != nil {
			return err
		}
		child := &entry
		if entry.isReference() || selected != "" {
			data, err := readManifestBlob(entry.BlobDigest())
			if err != nil {
				return fmt.Errorf("verify local manifest %s: %w", entry.BlobDigest(), err)
			}
			child, err = ParseRegistryManifest(data)
			if err != nil {
				return err
			}
			if child.MediaType == MediaTypeManifestList {
				return fmt.Errorf("nested manifest lists are not supported")
			}
		}
		if err := checkModel(child); err != nil {
			return err
		}
		if selected != "" {
			return nil
		}
	}
	if selected != "" {
		return fmt.Errorf("selected child %s is not part of the manifest list", selected)
	}
	return nil
}
