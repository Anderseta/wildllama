package manifest

import (
	"context"
	"encoding/json"
	"os"
	"slices"

	"github.com/ollama/ollama/types/model"
)

// An in-place profile edit changes only the chosen runner. Publishing the
// child as the new tag would make the other variants eligible for pruning.
// The caller holds manifestStoreMu and has checked the replacement layers.
func editInstalledVariantLocked(ctx context.Context, name model.Name, source SourceRevision, child Manifest) error {
	data, current, err := readManifestSourceLocked(name)
	if err != nil {
		return err
	}
	if current.digest != source.digest {
		return ErrCreateSourceChanged
	}
	parent, err := parseManifest(data)
	if err != nil {
		return err
	}
	index := slices.IndexFunc(parent.Manifests, func(entry Manifest) bool {
		return entry.digest == source.selectedDigest && canonicalRunner(entry.Runner) == source.selectedRunner
	})
	if index < 0 {
		return ErrCreateSourceChanged
	}
	entry := &parent.Manifests[index]
	if entry.isReference() {
		// Retain the runner advertised by this reference, which may be
		// different from the runner in the underlying shared blob.
		payload, err := json.Marshal(child)
		if err != nil {
			return err
		}
		digest, err := writeManifestBlob(payload)
		if err != nil {
			return err
		}
		*entry, err = NewManifestReference(digest, entry.Runner, child.Format)
		if err != nil {
			return err
		}
	} else {
		child.Runner = entry.Runner
		*entry = child
	}
	data, err = json.Marshal(parent)
	if err != nil {
		return err
	}
	digest, err := writeManifestBlob(data)
	if err != nil {
		return err
	}

	// Rebuild only downgrade anchors belonging to this list. An unrelated
	// shadowed legacy model and remote-only siblings must remain untouched.
	var anchors []string
	for _, alias := range legacyNameCandidates(name) {
		if !legacyManifestPathSupported(alias) {
			continue
		}
		path, err := LegacyPathForName(alias)
		if err != nil {
			return err
		}
		old, err := ReadMetadataFile(path)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return err
		}
		if legacyAnchorForDigest(old, source.digest) {
			anchors = append(anchors, path)
		}
	}
	var anchor []byte
	if len(anchors) > 0 {
		anchor, err = listAnchorData(digest)
		if err != nil {
			return err
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := linkManifest(name, digest); err != nil {
		return err
	}
	for _, path := range anchors {
		if err := writeLegacyManifestPath(path, anchor); err != nil {
			return err
		}
	}
	return nil
}
