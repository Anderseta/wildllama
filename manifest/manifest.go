package manifest

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"sync"

	"github.com/ollama/ollama/types/model"
)

var (
	blobFilenamePattern = regexp.MustCompile(`^sha256-[0-9a-fA-F]{64}$`)
	manifestTempPattern = regexp.MustCompile(`^\.manifest-[0-9]+$`)
	manifestStoreMu     sync.Mutex

	// ErrNoCompatibleManifest is returned when a manifest list does not contain
	// a child manifest for the requested runner.
	ErrNoCompatibleManifest = errors.New("no compatible manifest found")
)

const (
	MediaTypeManifest     = "application/vnd.docker.distribution.manifest.v2+json"
	MediaTypeManifestList = "application/vnd.ollama.manifest.list.v2+json"

	RunnerMLX      = "mlx"
	RunnerGGML     = "ggml"
	RunnerLlamaCPP = "llamacpp"

	FormatSafetensors = "safetensors"
	FormatGGUF        = "gguf"
)

type Manifest struct {
	SchemaVersion int        `json:"schemaVersion"`
	MediaType     string     `json:"mediaType"`
	Config        Layer      `json:"config"`
	Layers        []Layer    `json:"layers"`
	Runner        string     `json:"runner,omitempty"`
	Format        string     `json:"format,omitempty"`
	Manifests     []Manifest `json:"manifests,omitempty"`

	filepath       string
	fi             os.FileInfo
	digest         string
	selectedDigest string
	selectedRunner string
	listEntries    []Manifest
	name           model.Name
	parsedConfig   *model.ConfigV2
}

func (m Manifest) isReference() bool {
	return m.MediaType != MediaTypeManifestList && m.digest != "" && m.Config.Digest == "" && len(m.Layers) == 0
}

func (m Manifest) MarshalJSON() ([]byte, error) {
	if m.MediaType == MediaTypeManifestList {
		return json.Marshal(struct {
			SchemaVersion int        `json:"schemaVersion"`
			MediaType     string     `json:"mediaType"`
			Manifests     []Manifest `json:"manifests"`
		}{
			SchemaVersion: m.SchemaVersion,
			MediaType:     m.MediaType,
			Manifests:     m.Manifests,
		})
	}

	if m.isReference() {
		return json.Marshal(struct {
			MediaType string `json:"mediaType"`
			Digest    string `json:"digest"`
			Runner    string `json:"runner,omitempty"`
			Format    string `json:"format,omitempty"`
		}{
			MediaType: m.MediaType,
			Digest:    m.BlobDigest(),
			Runner:    m.Runner,
			Format:    m.Format,
		})
	}

	return json.Marshal(struct {
		SchemaVersion int     `json:"schemaVersion"`
		MediaType     string  `json:"mediaType"`
		Config        Layer   `json:"config"`
		Layers        []Layer `json:"layers"`
		Runner        string  `json:"runner,omitempty"`
		Format        string  `json:"format,omitempty"`
	}{
		SchemaVersion: m.SchemaVersion,
		MediaType:     m.MediaType,
		Config:        m.Config,
		Layers:        m.Layers,
		Runner:        m.Runner,
		Format:        m.Format,
	})
}

func (m *Manifest) UnmarshalJSON(data []byte) error {
	var raw struct {
		SchemaVersion int        `json:"schemaVersion"`
		MediaType     string     `json:"mediaType"`
		Config        Layer      `json:"config"`
		Layers        []Layer    `json:"layers"`
		Runner        string     `json:"runner,omitempty"`
		Format        string     `json:"format,omitempty"`
		Manifests     []Manifest `json:"manifests,omitempty"`
		Digest        string     `json:"digest,omitempty"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}

	*m = Manifest{
		SchemaVersion: raw.SchemaVersion,
		MediaType:     raw.MediaType,
		Config:        raw.Config,
		Layers:        raw.Layers,
		Runner:        raw.Runner,
		Format:        raw.Format,
		Manifests:     raw.Manifests,
	}
	if raw.Digest != "" {
		digest, err := canonicalBlobDigest(raw.Digest)
		if err != nil {
			return err
		}
		m.digest = strings.TrimPrefix(digest, "sha256:")
	}

	return nil
}

// Size reports the selected variant's declared size. A damaged local
// descriptor has unknown size but must remain visible for repair.
func (m *Manifest) Size() (size int64) {
	size = m.Config.Size
	if size < 0 {
		return 0
	}
	for _, layer := range m.Layers {
		if layer.Size < 0 || layer.Size > math.MaxInt64-size {
			return 0
		}
		size += layer.Size
	}

	return
}

// TotalSizeForName returns the combined size of unique config and layer blobs
// reachable from the named manifest object. Manifest blobs themselves are not
// included in the total.
func TotalSizeForName(n model.Name) (int64, error) {
	if !n.IsFullyQualified() {
		return 0, model.Unqualified(n)
	}

	p, root, err := resolveManifestPath(n)
	if err != nil {
		return 0, err
	}

	data, _, _, err := readVerifiedManifest(p, root)
	if err != nil {
		return 0, err
	}

	return totalSizeForManifestData(data)
}

func (m *Manifest) Digest() string {
	return m.digest
}

// Name returns the model name associated with a parsed named manifest.
func (m *Manifest) Name() model.Name {
	return m.name
}

// ParsedConfig returns config data already read while checking a legacy
// manifest's explicit runner selection, when that check was needed.
func (m *Manifest) ParsedConfig() (model.ConfigV2, bool) {
	if m.parsedConfig == nil {
		return model.ConfigV2{}, false
	}
	return *m.parsedConfig, true
}

// SelectedDigest returns the digest of the runnable manifest selected from a
// manifest list. For non-list manifests, it is the same as Digest.
func (m *Manifest) SelectedDigest() string {
	if m.selectedDigest != "" {
		return m.selectedDigest
	}

	return m.digest
}

// SelectedRunner reports the runner advertised by the selected list entry.
// Several entries can use the same child blob with different runners.
func (m *Manifest) SelectedRunner() string {
	if m.selectedRunner != "" {
		return m.selectedRunner
	}
	return m.Runner
}

// LocalVariants resolves the installed entries of a named list in their
// original order. Each variant retains the parent's revision and file info.
// A standalone model has no list entries.
func (m *Manifest) LocalVariants() ([]Manifest, error) {
	var variants []Manifest
	for _, entry := range m.listEntries {
		child, ok, err := ResolveManifestReference(entry)
		if err != nil {
			return nil, err
		}
		if !ok {
			continue
		}
		child.selectedDigest = child.digest
		child.selectedRunner = canonicalRunner(entry.Runner)
		child.digest, child.fi, child.filepath, child.name = m.digest, m.fi, m.filepath, m.name
		variants = append(variants, *child)
	}
	return variants, nil
}

// LocalRevision includes the availability of referenced variants. Pulling a
// second runner can change both the default choice and the runner summaries
// without replacing the named list. Inline children are always available.
func (m *Manifest) LocalRevision() (string, error) {
	var missing strings.Builder
	for i, entry := range m.listEntries {
		if !entry.isReference() || entry.digest == m.SelectedDigest() {
			continue
		}
		path, err := BlobsPath(entry.BlobDigest())
		if err != nil {
			return "", err
		}
		if _, err := os.Stat(path); os.IsNotExist(err) {
			fmt.Fprintf(&missing, "/%d", i)
		} else if err != nil {
			return "", err
		}
	}
	return m.digest + missing.String(), nil
}

func (m *Manifest) BlobDigest() string {
	if m.digest == "" {
		return ""
	}

	return "sha256:" + m.digest
}

func (m *Manifest) FileInfo() os.FileInfo {
	return m.fi
}

// ConfigLayer returns the JSON layer stored under configPath.
func (m *Manifest) ConfigLayer(configPath string) (Layer, bool) {
	for _, layer := range m.Layers {
		if layer.MediaType == "application/vnd.ollama.image.json" && layer.Name == configPath {
			return layer, true
		}
	}
	return Layer{}, false
}

// ReadConfig returns the contents of the JSON layer stored under configPath.
func (m *Manifest) ReadConfig(configPath string) ([]byte, error) {
	layer, ok := m.ConfigLayer(configPath)
	if !ok {
		return nil, fmt.Errorf("config %q not found in manifest", configPath)
	}
	blobPath, err := BlobsPath(layer.Digest)
	if err != nil {
		return nil, err
	}
	return os.ReadFile(blobPath)
}

// ReadConfigJSON reads and unmarshals a config layer as JSON.
func (m *Manifest) ReadConfigJSON(configPath string, v any) error {
	data, err := m.ReadConfig(configPath)
	if err != nil {
		return err
	}
	return json.Unmarshal(data, v)
}

// TensorLayers returns the layers holding tensor data.
func (m *Manifest) TensorLayers() []Layer {
	var layers []Layer
	for _, layer := range m.Layers {
		if layer.MediaType == MediaTypeImageTensor {
			layers = append(layers, layer)
		}
	}
	return layers
}

// RemoveNamed removes a named manifest object and then removes any blobs that
// were reachable only from that object. The removed blob digests are returned
// even alongside an error, so callers can clean up anything derived from
// them.
func RemoveNamed(n model.Name) ([]string, error) {
	// Keep the snapshot, unlink and pin release together. A concurrent
	// publisher must not lose a replacement tag or its new download pin.
	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()

	if digest, ok, err := ResolveDigestReferenceName(n); err != nil {
		return nil, err
	} else if ok {
		return removeDigestReference(digest)
	}

	candidates, err := referencedBlobDigestsForNameLocked(n, true)
	if err != nil {
		return nil, err
	}

	if err := removeNamedManifestPaths(n); err != nil {
		return nil, err
	}
	if err := releaseDownloadPinLocked(n); err != nil {
		return nil, err
	}

	return removeUnreferencedBlobs(candidates...)
}

func removeDigestReference(digest string) ([]string, error) {
	data, err := readManifestBlob(digest)
	if err != nil {
		return nil, err
	}

	digest, err = canonicalBlobDigest(digest)
	if err != nil {
		return nil, err
	}

	candidates, err := referencedBlobDigestsForData(digest, data)
	if err != nil {
		return nil, err
	}

	extraCandidates, err := removeDigestReferencesLocked(digest)
	if err != nil {
		return nil, err
	}

	candidates = append(candidates, extraCandidates...)
	return removeUnreferencedBlobs(candidates...)
}

// ChildManifestDigest returns the digest identifying a manifest-list child:
// its blob digest when it is a reference, otherwise the digest of its
// canonical JSON encoding.
func ChildManifestDigest(child Manifest) (string, error) {
	if digest := child.BlobDigest(); digest != "" {
		return digest, nil
	}

	data, err := json.Marshal(child)
	if err != nil {
		return "", err
	}
	sum := sha256.Sum256(data)
	return fmt.Sprintf("sha256:%x", sum), nil
}

// A digest deletion targets physical manifests, not the whole logical tag.
// A list and a shadowed version of the same name can have independent data.
func removeDigestReferencesLocked(digest string) ([]string, error) {
	var candidates []string
	type revision struct{ old, next string }
	displaced := make(map[model.Name]revision)
	removed := make(map[model.Name]struct{})
	err := visitManifestRefs(true, nil, func(n model.Name, ref namedManifestRef) error {
		data, _, refDigest, err := readVerifiedManifestLocked(ref.path, ref.root)
		if err != nil {
			slog.Warn("bad manifest", "name", n, "error", err)
			return nil
		}

		// visitManifestRefs walks v2 first. Only discard compatibility
		// copies tied to the exact v2 document we unlinked or replaced.
		legacy := filepath.Base(ref.root) == legacyDirName
		change := displaced[n]
		anchor := legacy && change.old != "" && legacyAnchorForDigest(data, change.old)
		var updated []byte
		if anchor && change.next != "" {
			// A downgrade must still find the surviving local variant.
			updated, err = listAnchorData(change.next)
			if err != nil {
				return err
			}
		} else if !SameDigest(refDigest, digest) && !anchor {
			parent, err := parseManifest(data)
			if err != nil {
				slog.Warn("bad manifest", "name", n, "error", err)
				return nil
			}
			if parent.MediaType != MediaTypeManifestList {
				return nil
			}
			// parseManifest sets the canonical digest for inline children too.
			kept := slices.DeleteFunc(parent.Manifests, func(child Manifest) bool {
				return SameDigest(child.BlobDigest(), digest)
			})
			if len(kept) == len(parent.Manifests) {
				return nil
			}
			candidates = append(candidates, blobDigest(refDigest))
			if len(kept) > 0 {
				parent.Manifests = kept
				updated, err = json.Marshal(parent)
				if err != nil {
					return err
				}
			}
		}
		if updated != nil {
			if legacy {
				return writeLegacyManifestPath(ref.path, updated)
			}
			next, err := writeManifestBlob(updated)
			if err != nil {
				return err
			}
			displaced[n] = revision{old: refDigest, next: next}
			return linkManifestPath(ref.path, next)
		}
		if !legacy {
			displaced[n] = revision{old: refDigest}
		}
		if err := os.Remove(ref.path); err != nil && !os.IsNotExist(err) {
			return err
		}
		removed[n] = struct{}{}
		return nil
	})
	if err != nil {
		return nil, err
	}
	for n := range removed {
		if _, _, err := resolveManifestPath(n); os.IsNotExist(err) {
			if err := releaseDownloadPinLocked(n); err != nil {
				return nil, err
			}
		} else if err != nil {
			return nil, err
		}
	}

	return candidates, pruneManifestRoots()
}

// Mirror list creation: prefer a local GGML variant, otherwise the first
// installed child. A partial list can have no local children left, in which
// case the previous anchor must be retired without creating a replacement.
func listAnchorData(parentDigest string) ([]byte, error) {
	data, err := readManifestBlob(parentDigest)
	if err != nil {
		return nil, err
	}
	parent, err := parseManifest(data)
	if err != nil {
		return nil, err
	}
	digests := []string{parentDigest}
	var anchor *Manifest
	for _, ref := range parent.Manifests {
		child, ok, err := ResolveManifestReference(ref)
		if err != nil {
			return nil, err
		}
		if !ok {
			continue
		}
		if ref.isReference() {
			digests = append(digests, ref.BlobDigest())
		}
		if anchor == nil || (anchor.Runner != RunnerGGML && child.Runner == RunnerGGML) {
			anchor = child
		}
	}
	if anchor == nil {
		return nil, nil
	}
	return legacyAnchorData(anchor, digests...)
}

// WriteLegacyAnchor adds a manifest layer to the compatibility copy, so
// the copy's own digest differs. Preserve unrelated legacy versions.
func legacyAnchorForDigest(data []byte, digest string) bool {
	var anchor Manifest
	if json.Unmarshal(data, &anchor) != nil {
		return false
	}
	for _, l := range anchor.Layers {
		if (l.MediaType == MediaTypeManifest || l.MediaType == MediaTypeManifestList) && SameDigest(l.Digest, digest) {
			return true
		}
	}
	return false
}

// ReferencedBlobDigestsForName returns the blob digests reachable from the
// named manifest object as stored on disk. Manifest lists include the parent
// list blob, every child manifest blob, and each child's config and layer blobs.
func ReferencedBlobDigestsForName(n model.Name) ([]string, error) {
	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()
	return referencedBlobDigestsForNameLocked(n, false)
}

func referencedBlobDigestsForNameLocked(n model.Name, includeLegacy bool) ([]string, error) {
	if !n.IsFullyQualified() {
		return nil, model.Unqualified(n)
	}

	p, root, err := resolveManifestPath(n)
	if err != nil {
		return nil, err
	}

	data, _, digest, err := readVerifiedManifestLocked(p, root)
	if err != nil {
		return nil, err
	}

	digests, err := referencedBlobDigestsForData(digest, data)
	if err != nil || !includeLegacy {
		return digests, err
	}

	// Removing a name also unlinks both legacy host spellings. Collect
	// their candidates before any unlink, even if v2 currently hides them.
	legacyRoot, err := Path()
	if err != nil {
		return nil, err
	}
	for _, alias := range legacyNameCandidates(n) {
		if !legacyManifestPathSupported(alias) {
			continue
		}
		path := filepath.Join(legacyRoot, alias.Filepath())
		if path == p {
			continue
		}
		data, _, digest, err := readVerifiedManifestLocked(path, legacyRoot)
		if os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return nil, err
		}
		extra, err := referencedBlobDigestsForData(digest, data)
		if err != nil {
			return nil, err
		}
		digests = append(digests, extra...)
	}
	return digests, nil
}

// retainManifestBlobsLocked adds all blobs reachable from named manifests
// to the set of files protected by pending downloads.
func retainManifestBlobsLocked(retained map[string]struct{}) error {
	// Listing returns one winner per logical tag. Cleanup must also keep
	// shards needed by a shadowed legacy version or public-host alias.
	return visitManifestRefs(false, nil, func(n model.Name, ref namedManifestRef) error {
		data, _, digest, err := readVerifiedManifestLocked(ref.path, ref.root)
		if err != nil {
			return fmt.Errorf("cannot verify references for %s: %w", n, err)
		}

		digests, err := referencedBlobDigestsForData(digest, data)
		if err != nil {
			return fmt.Errorf("cannot verify references for %s: %w", n, err)
		}

		for _, digest := range digests {
			retained[digest] = struct{}{}
		}
		return nil
	})
}

func referencedBlobDigestsForData(manifestDigest string, data []byte) ([]string, error) {
	var digests []string
	seen := make(map[string]struct{})

	add := func(digest string) error {
		if digest == "" {
			return nil
		}

		digest, err := canonicalBlobDigest(digest)
		if err != nil {
			return err
		}
		if _, ok := seen[digest]; ok {
			return nil
		}
		seen[digest] = struct{}{}
		digests = append(digests, digest)

		return nil
	}
	addManifest := func(m *Manifest) error {
		for _, layer := range append(m.Layers, m.Config) {
			if err := add(layer.Digest); err != nil {
				return err
			}
		}

		return nil
	}

	if err := add(blobDigest(manifestDigest)); err != nil {
		return nil, err
	}

	m, err := parseManifest(data)
	if err != nil {
		return nil, err
	}
	if m.MediaType == MediaTypeManifestList {
		for i := range m.Manifests {
			child := &m.Manifests[i]
			if err := add(child.BlobDigest()); err != nil {
				return nil, err
			}
			if child.isReference() {
				resolved, ok, err := parseManifestBlobIfExists(child.BlobDigest())
				if err != nil {
					return nil, err
				}
				if !ok {
					continue
				}
				child = resolved
			}
			if err := addManifest(child); err != nil {
				return nil, err
			}
		}

		return digests, nil
	}

	if err := addManifest(m); err != nil {
		return nil, err
	}

	return digests, nil
}

func totalSizeForManifestData(data []byte) (int64, error) {
	seen := make(map[string]struct{})
	var size int64

	addLayer := func(layer Layer) error {
		if layer.Size < 0 {
			return fmt.Errorf("negative size for blob %q", layer.Digest)
		}
		if layer.Digest == "" {
			return nil
		}

		digest, err := canonicalBlobDigest(layer.Digest)
		if err != nil {
			return err
		}
		if _, ok := seen[digest]; ok {
			return nil
		}
		if layer.Size > math.MaxInt64-size {
			return fmt.Errorf("total model size overflows at blob %q", digest)
		}
		seen[digest] = struct{}{}
		size += layer.Size
		return nil
	}

	addManifest := func(m *Manifest) error {
		for _, layer := range m.Layers {
			if err := addLayer(layer); err != nil {
				return err
			}
		}
		return addLayer(m.Config)
	}

	m, err := parseManifest(data)
	if err != nil {
		return 0, err
	}
	if m.MediaType == MediaTypeManifestList {
		for i := range m.Manifests {
			child := &m.Manifests[i]
			if child.isReference() {
				resolved, ok, err := parseManifestBlobIfExists(child.BlobDigest())
				if err != nil {
					return 0, err
				}
				if !ok {
					continue
				}
				child = resolved
			}

			if err := addManifest(child); err != nil {
				return 0, err
			}
		}
	} else if err := addManifest(m); err != nil {
		return 0, err
	}
	return size, nil
}

// RemoveUnreferencedBlobs removes the candidate blobs that no other manifest
// references. The digests it removed are returned even alongside an error, so
// callers can clean up anything derived from them.
func RemoveUnreferencedBlobs(candidates ...string) ([]string, error) {
	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()

	return removeUnreferencedBlobs(candidates...)
}

func removeUnreferencedBlobs(candidates ...string) ([]string, error) {
	if len(candidates) == 0 {
		return nil, nil
	}
	inUse, err := downloadPinnedBlobsLocked()
	if err != nil {
		return nil, err
	}
	if err := retainManifestBlobsLocked(inUse); err != nil {
		return nil, err
	}

	var removed []string
	for _, digest := range candidates {
		if digest == "" {
			continue
		}
		digest, err = canonicalBlobDigest(digest)
		if err != nil {
			return removed, err
		}
		if _, used := inUse[digest]; used {
			continue
		}

		blob, err := BlobsPath(digest)
		if err != nil {
			return removed, err
		}
		if err := os.Remove(blob); os.IsNotExist(err) {
			slog.Debug("blob does not exist", "digest", digest)
		} else if err != nil {
			return removed, err
		} else {
			removed = append(removed, digest)
		}
	}

	return removed, nil
}

func ParseNamedManifest(n model.Name) (*Manifest, error) {
	return parseNamedManifest(n, runnerPreferences())
}

// ParseNamedManifestForRunner returns the named manifest selected for runner.
// If the named object is a manifest list, runner must match one child entry.
func ParseNamedManifestForRunner(n model.Name, runner string) (*Manifest, error) {
	return parseNamedManifest(n, runnerPreferencesFor(runner))
}

func parseNamedManifest(n model.Name, preferences []string) (*Manifest, error) {
	if !n.IsFullyQualified() {
		return nil, model.Unqualified(n)
	}

	p, root, err := resolveManifestPath(n)
	if err != nil {
		return nil, err
	}

	return parseManifestFile(normalizeLogicalName(n), p, root, preferences)
}

func ReadManifestData(n model.Name) ([]byte, error) {
	data, _, err := ReadManifestSource(n)
	return data, err
}

// SourceRevision identifies the named snapshot used to prepare an import.
// For manifest lists the digest covers the parent, not just the selected child.
type SourceRevision struct {
	name   model.Name
	digest string
	// The same child can be advertised under multiple runners. Both
	// fields identify the entry being edited within an unchanged list.
	selectedDigest string
	selectedRunner string
}

func (m *Manifest) SourceRevision() SourceRevision {
	return SourceRevision{name: m.name, digest: m.digest, selectedDigest: m.selectedDigest, selectedRunner: m.selectedRunner}
}

func ReadManifestSource(n model.Name) ([]byte, SourceRevision, error) {
	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()
	return readManifestSourceLocked(n)
}

func readManifestSourceLocked(n model.Name) ([]byte, SourceRevision, error) {
	if !n.IsFullyQualified() {
		return nil, SourceRevision{}, model.Unqualified(n)
	}

	p, root, err := resolveManifestPath(n)
	if err != nil {
		return nil, SourceRevision{}, err
	}

	data, _, digest, err := readVerifiedManifestLocked(p, root)
	return data, SourceRevision{name: n, digest: digest}, err
}

// ReadManifestSnapshot returns a verified manifest and its original bytes from
// one read. A concurrent tag update cannot change the layers under a push.
// For a list this returns the parent, without selecting a local runner.
func ReadManifestSnapshot(n model.Name) (*Manifest, []byte, error) {
	data, err := ReadManifestData(n)
	if err != nil {
		return nil, nil, err
	}
	m, err := parseManifest(data)
	if err != nil {
		return nil, nil, err
	}
	m.Runner = canonicalRunner(m.Runner)
	return m, data, nil
}

// ReadSelectedManifestData returns the runnable manifest bytes for a named
// model. If the named object is a manifest list, it returns the selected child
// manifest according to local runner preferences.
func ReadSelectedManifestData(n model.Name) ([]byte, error) {
	if !n.IsFullyQualified() {
		return nil, model.Unqualified(n)
	}

	p, root, err := resolveManifestPath(n)
	if err != nil {
		return nil, err
	}

	data, _, _, err := readVerifiedManifest(p, root)
	if err != nil {
		return nil, err
	}

	m, err := parseManifest(data)
	if err != nil {
		return nil, err
	}
	if m.MediaType == MediaTypeManifestList {
		child, err := selectManifest(m.Manifests)
		if err != nil {
			return nil, err
		}
		return json.Marshal(child)
	}

	return data, nil
}

func parseManifestFile(name model.Name, path, root string, preferences []string) (*Manifest, error) {
	data, fi, digest, err := readVerifiedManifest(path, root)
	if err != nil {
		return nil, err
	}

	return parseManifestData(name, path, fi, digest, data, preferences)
}

func parseManifestData(name model.Name, path string, fi os.FileInfo, digest string, data []byte, preferences []string) (*Manifest, error) {
	m, err := parseManifest(data)
	if err != nil {
		return nil, err
	}
	if m.MediaType == MediaTypeManifestList {
		child, err := selectManifestWithPreferences(m.Manifests, preferences)
		if err != nil {
			return nil, err
		}
		selectedDigest := child.digest
		child.filepath = path
		child.fi = fi
		child.digest = digest
		child.selectedDigest = selectedDigest
		child.listEntries = m.Manifests
		child.name = name
		return child, nil
	}

	// A single-entry preference list means the caller asked for a specific
	// runner. Legacy manifests predate runner metadata, so derive the
	// effective runner from the config rather than silently serving whatever
	// is stored when the request cannot be honored.
	if len(preferences) == 1 {
		runner := canonicalRunner(m.Runner)
		if runner == "" {
			if config, err := readConfigV2(m.Config.Digest); err == nil {
				m.parsedConfig = &config
				runner, _ = MetadataForConfig(config)
			}
		}
		if runner != "" && runner != canonicalRunner(preferences[0]) {
			return nil, fmt.Errorf("%w for runners: %s", ErrNoCompatibleManifest, preferences[0])
		}
	}

	m.Runner = canonicalRunner(m.Runner)
	m.filepath = path
	m.fi = fi
	m.digest = digest
	m.name = name

	return m, nil
}

func selectManifest(manifests []Manifest) (*Manifest, error) {
	return selectManifestWithPreferences(manifests, runnerPreferences())
}

// SelectManifestReferenceForRunner returns the manifest-list child selected for runner
// without resolving it from the local blob store.
func SelectManifestReferenceForRunner(manifests []Manifest, runner string) (*Manifest, error) {
	return selectManifestReferenceWithPreferences(manifests, runnerPreferencesFor(runner))
}

func selectManifestWithPreferences(manifests []Manifest, preferences []string) (*Manifest, error) {
	return selectManifestCandidate(manifests, preferences, true)
}

// ResolveManifestReference resolves a manifest-list child to its full local
// manifest, reading and digest-verifying the referenced blob when the child is
// a bare reference. ok is false when the referenced blob is not local.
func ResolveManifestReference(child Manifest) (*Manifest, bool, error) {
	return resolveLocalManifestReference(&child)
}

func resolveLocalManifestReference(child *Manifest) (*Manifest, bool, error) {
	if child.isReference() {
		childDigest := child.digest
		resolved, ok, err := parseManifestBlobIfExists(child.BlobDigest())
		if err != nil || !ok {
			return nil, ok, err
		}
		if resolved.Runner == "" {
			resolved.Runner = child.Runner
		}
		if resolved.Format == "" {
			resolved.Format = child.Format
		}
		// Only the reference digest was verified against the blob bytes.
		// A digest field inside the document cannot identify those bytes.
		resolved.digest = childDigest
		child = resolved
	}
	child.Runner = canonicalRunner(child.Runner)
	return child, true, nil
}

func selectManifestReferenceWithPreferences(manifests []Manifest, preferences []string) (*Manifest, error) {
	return selectManifestCandidate(manifests, preferences, false)
}

func selectManifestCandidate(manifests []Manifest, preferences []string, local bool) (*Manifest, error) {
	for _, runner := range preferences {
		for i := range manifests {
			if manifests[i].MediaType != "" && manifests[i].MediaType != MediaTypeManifest {
				continue
			}
			if canonicalRunner(manifests[i].Runner) != "" && canonicalRunner(manifests[i].Runner) == canonicalRunner(runner) {
				child := manifests[i]
				if !child.isReference() && child.digest == "" {
					canonical, err := json.Marshal(child)
					if err != nil {
						return nil, err
					}
					sum := sha256.Sum256(canonical)
					child.digest = fmt.Sprintf("%x", sum)
				}
				child.Runner = canonicalRunner(child.Runner)
				if !local {
					return &child, nil
				}
				// A partial list may have another installed variant for this
				// runner. Only absent blobs can be skipped, never corrupt ones.
				resolved, ok, err := resolveLocalManifestReference(&child)
				if err != nil {
					return nil, err
				}
				if ok {
					resolved.selectedRunner = child.Runner
					return resolved, nil
				}
			}
		}
	}

	return nil, fmt.Errorf("%w for runners: %s", ErrNoCompatibleManifest, strings.Join(preferences, ", "))
}

func runnerPreferences() []string {
	if runtime.GOOS == "darwin" && runtime.GOARCH == "arm64" {
		return []string{RunnerMLX, RunnerLlamaCPP, RunnerGGML}
	}

	return []string{RunnerLlamaCPP, RunnerGGML, RunnerMLX}
}

// IsTopRunnerPreference reports whether runner is the first runner the
// platform would select from a manifest list when no runner is requested.
func IsTopRunnerPreference(runner string) bool {
	return canonicalRunner(runner) == runnerPreferences()[0]
}

func runnerPreferencesFor(runner string) []string {
	runner = canonicalRunner(runner)
	if runner == "" {
		return runnerPreferences()
	}

	return []string{runner}
}

func canonicalRunner(runner string) string {
	return strings.ToLower(strings.TrimSpace(runner))
}

// MetadataForConfig returns the default manifest-list runner and weight format
// for a model config. It is intentionally conservative: GGUF models created by
// the legacy path are tagged ggml, while converted GGUF manifests can override
// the runner to llamacpp when they are written.
func MetadataForConfig(config model.ConfigV2) (runner, format string) {
	switch strings.ToLower(config.ModelFormat) {
	case FormatSafetensors:
		return RunnerMLX, FormatSafetensors
	case FormatGGUF, "ggml":
		return RunnerGGML, FormatGGUF
	default:
		return "", strings.ToLower(config.ModelFormat)
	}
}

// FillMetadataForConfig populates missing runner/format metadata using the
// model config without overwriting explicit manifest-list child metadata.
func FillMetadataForConfig(m *Manifest, config model.ConfigV2) {
	runner, format := MetadataForConfig(config)
	if m.Runner == "" {
		m.Runner = runner
	} else {
		m.Runner = canonicalRunner(m.Runner)
	}
	if m.Format == "" {
		m.Format = format
	} else {
		m.Format = strings.ToLower(strings.TrimSpace(m.Format))
	}
}

// FillMetadata populates missing runner/format metadata by reading the
// manifest's config blob, and canonicalizes what is already present. It
// returns an error when the metadata cannot be determined.
func FillMetadata(m *Manifest) error {
	if m.Runner != "" && m.Format != "" {
		m.Runner = canonicalRunner(m.Runner)
		m.Format = strings.ToLower(strings.TrimSpace(m.Format))
		return nil
	}

	config, err := readConfigV2(m.Config.Digest)
	if err != nil {
		return err
	}
	FillMetadataForConfig(m, config)
	if m.Runner == "" || m.Format == "" {
		return errors.New("manifest is missing runner or format metadata")
	}
	return nil
}

// ModelConfig reads the same complete configuration for loading, deriving
// and comparing variants. Reuse the runner selection's parsed configuration.
func (m *Manifest) ModelConfig() (model.ConfigV2, error) {
	if cfg, ok := m.ParsedConfig(); ok {
		return cfg, nil
	}
	return readConfigV2(m.Config.Digest)
}

func readConfigV2(digest string) (model.ConfigV2, error) {
	if digest == "" {
		return model.ConfigV2{}, errors.New("manifest is missing config digest")
	}

	layer := Layer{Digest: digest}
	var config *model.ConfigV2
	if err := layer.DecodeJSON(&config); err != nil {
		return model.ConfigV2{}, err
	}
	if config == nil {
		return model.ConfigV2{}, errors.New("model configuration must be a JSON object")
	}
	return *config, nil
}

func parseManifest(data []byte) (*Manifest, error) {
	var m Manifest
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, err
	}
	if m.isReference() {
		return nil, errors.New("a bare manifest reference is only valid in a manifest list")
	}
	if m.MediaType != MediaTypeManifestList && len(m.Manifests) > 0 {
		return nil, errors.New("manifest children require a manifest list")
	}
	if m.MediaType == MediaTypeManifestList {
		if m.Config.Digest != "" || len(m.Layers) != 0 {
			return nil, errors.New("manifest lists cannot declare their own layers")
		}
		for i := range m.Manifests {
			if m.Manifests[i].MediaType == MediaTypeManifestList || len(m.Manifests[i].Manifests) > 0 {
				return nil, errors.New("nested manifest lists are not supported")
			}
			if m.Manifests[i].isReference() {
				continue
			}
			// Assigning a synthetic digest to an empty entry would turn it
			// into a reference to a blob the registry never advertised.
			if m.Manifests[i].Config.Digest == "" && len(m.Manifests[i].Layers) == 0 {
				return nil, fmt.Errorf("empty manifest list entry %d", i)
			}

			canonical, err := json.Marshal(m.Manifests[i])
			if err != nil {
				return nil, err
			}
			sum := sha256.Sum256(canonical)
			m.Manifests[i].digest = fmt.Sprintf("%x", sum)
		}
	}

	return &m, nil
}

// ParseRegistryManifest applies the same structural checks as the local
// reader before a pull can replace a working tag. Legacy registries may
// omit the schema version, but a JSON error envelope is never a model.
func ParseRegistryManifest(data []byte) (*Manifest, error) {
	if len(data) > MaxMetadataBytes {
		return nil, ErrMetadataTooLarge
	}
	m, err := parseManifest(data)
	if err != nil {
		return nil, err
	}
	if err := m.ValidatePullMetadata(); err != nil {
		return nil, err
	}
	return m, nil
}

// ValidatePullMetadata checks the selected model, including variants
// embedded directly in a list, before any model layers are fetched.
func (m *Manifest) ValidatePullMetadata() error {
	if m.SchemaVersion != 0 && m.SchemaVersion != 2 {
		return fmt.Errorf("unsupported model manifest schema version %d", m.SchemaVersion)
	}
	if m.Config.Digest == "" && len(m.Layers) == 0 && len(m.Manifests) == 0 {
		return errors.New("empty model manifest")
	}
	// All inline entries become local at publication, even if a different
	// runner was selected. Bare references can remain remote.
	for i := range m.Manifests {
		if child := &m.Manifests[i]; !child.isReference() {
			if err := child.ValidatePullMetadata(); err != nil {
				return fmt.Errorf("invalid manifest list entry %d: %w", i, err)
			}
		}
	}
	total := m.Config.Size
	if total < 0 || (total > 0 && m.Config.Digest == "") {
		return errors.New("invalid model configuration descriptor")
	}
	if m.Config.Digest != "" {
		if err := ValidateDigest(m.Config.Digest); err != nil {
			return fmt.Errorf("invalid model configuration: %w", err)
		}
	}
	for i := range m.Layers {
		layer := &m.Layers[i]
		if layer.Size < 0 || layer.Size > math.MaxInt64-total {
			return fmt.Errorf("invalid model size at layer %d", i)
		}
		if err := ValidateDigest(layer.Digest); err != nil {
			return fmt.Errorf("invalid layer %d: %w", i, err)
		}
		total += layer.Size
	}
	return nil
}

func readManifestBlob(digest string) ([]byte, error) {
	digest, err := canonicalBlobDigest(digest)
	if err != nil {
		return nil, err
	}

	blobPath, err := BlobsPath(digest)
	if err != nil {
		return nil, err
	}

	data, err := ReadMetadataFile(blobPath)
	if err != nil {
		return nil, err
	}
	if err := checkBlobDigestReader(bytes.NewReader(data), digest); err != nil {
		return nil, err
	}

	return data, nil
}

func parseManifestBlobIfExists(digest string) (*Manifest, bool, error) {
	data, err := readManifestBlob(digest)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, false, nil
		}
		return nil, false, err
	}

	m, err := parseManifest(data)
	if err != nil {
		return nil, false, err
	}
	// References must resolve to a leaf just like inline entries. Otherwise
	// pruning would miss the grandchildren's config and layer digests.
	if m.MediaType == MediaTypeManifestList {
		return nil, false, errors.New("nested manifest lists are not supported")
	}

	return m, true, nil
}

func canonicalBlobDigest(digest string) (string, error) {
	if err := ValidateDigest(digest); err != nil {
		return "", err
	}

	return NormalizeDigest(digest), nil
}

// NormalizeDigest canonicalizes a blob digest for comparison: lowercase, with
// the filesystem's "sha256-" separator spelling folded to "sha256:". It does
// not validate the digest.
func NormalizeDigest(digest string) string {
	return strings.ToLower(strings.Replace(strings.TrimSpace(digest), "-", ":", 1))
}

// SameDigest reports whether two blob digests refer to the same content,
// tolerating case, separator, and bare-hex spelling differences.
func SameDigest(a, b string) bool {
	return a != "" && blobDigest(NormalizeDigest(a)) == blobDigest(NormalizeDigest(b))
}

func blobDigest(digest string) string {
	if digest == "" {
		return ""
	}

	digest = strings.ToLower(digest)
	if strings.HasPrefix(digest, "sha256:") || strings.HasPrefix(digest, "sha256-") {
		return digest
	}

	return "sha256:" + digest
}

func WriteManifest(name model.Name, config Layer, layers []Layer) error {
	return WriteManifestWithMetadata(name, config, layers, "", "")
}

// WriteManifestWithMetadata stores a single runnable manifest with optional
// runner and weight format metadata.
func WriteManifestWithMetadata(name model.Name, config Layer, layers []Layer, runner, format string, sources ...SourceRevision) error {
	return writeSingleManifest(context.Background(), name, config, layers, runner, format, false, sources...)
}

// WriteInstalledManifest publishes a finished import, unlike low-level
// metadata writes which may intentionally describe a partial local store.
func WriteInstalledManifest(ctx context.Context, name model.Name, config Layer, layers []Layer, runner, format string, sources ...SourceRevision) error {
	return writeSingleManifest(ctx, name, config, layers, runner, format, true, sources...)
}

func writeSingleManifest(ctx context.Context, name model.Name, config Layer, layers []Layer, runner, format string, installed bool, sources ...SourceRevision) error {
	m := Manifest{
		SchemaVersion: 2,
		MediaType:     MediaTypeManifest,
		Config:        config,
		Layers:        layers,
		Runner:        canonicalRunner(runner),
		Format:        format,
	}

	var b bytes.Buffer
	if err := json.NewEncoder(&b).Encode(m); err != nil {
		return err
	}

	if !installed {
		return writeManifestData(name, b.Bytes(), true, sources...)
	}
	return publishInstalled(ctx, name, &m, b.Bytes(), "", sources)
}

// NewManifestReference returns a manifest-list entry that points at an existing
// child manifest blob.
func NewManifestReference(digest, runner, format string) (Manifest, error) {
	digest, err := canonicalBlobDigest(digest)
	if err != nil {
		return Manifest{}, err
	}

	return Manifest{
		MediaType: MediaTypeManifest,
		Runner:    canonicalRunner(runner),
		Format:    format,
		digest:    strings.TrimPrefix(digest, "sha256:"),
	}, nil
}

// WriteManifestBlob stores raw manifest bytes as a content-addressed blob.
func WriteManifestBlob(data []byte) (string, error) {
	return writeManifestBlob(data)
}

// WriteManifestData stores raw manifest bytes as a content-addressed blob and
// updates the v2 named manifest path to reference that blob. Any legacy named
// manifest for the same model is removed after the v2 write succeeds.
func WriteManifestData(name model.Name, data []byte) error {
	return writeManifestData(name, data, true)
}

// WritePulledManifest rechecks the selected child under the pruning lock.
// A download pin may have been unavailable for a very large tensor set.
// Other variants are intentionally allowed to remain remote.
func WritePulledManifest(name model.Name, data []byte, selectedChild string) error {
	return WritePulledManifestContext(context.Background(), name, data, selectedChild)
}

// WritePulledManifestContext allows cancellation while checking local layers.
func WritePulledManifestContext(ctx context.Context, name model.Name, data []byte, selectedChild string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if len(data) > MaxMetadataBytes {
		return ErrMetadataTooLarge
	}
	m, err := parseManifest(data)
	if err != nil {
		return err
	}
	return publishInstalled(ctx, name, m, data, selectedChild, nil)
}

func publishInstalled(ctx context.Context, name model.Name, m *Manifest, data []byte, selectedChild string, sources []SourceRevision) error {
	if !name.IsFullyQualified() {
		return model.Unqualified(name)
	}
	if len(data) > MaxMetadataBytes {
		return ErrMetadataTooLarge
	}
	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := verifySourcesLocked(sources); err != nil {
		return err
	}
	if err := checkInstalledLocked(ctx, m, selectedChild); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if m.MediaType == MediaTypeManifest && len(sources) == 1 && sources[0].selectedDigest != "" && SameLogicalName(name, sources[0].name) {
		return editInstalledVariantLocked(ctx, name, sources[0], *m)
	}
	return writeManifestDataLocked(name, data, true)
}

// WriteManifestDataPreserveLegacy updates the v2 named manifest path without
// removing legacy manifest entries for the same model.
func WriteManifestDataPreserveLegacy(name model.Name, data []byte) error {
	return writeManifestData(name, data, false)
}

// WriteManifestList stores a manifest list referencing refs under name. It
// returns the digest of the stored manifest-list document blob.
func WriteManifestList(name model.Name, refs []Manifest, sources ...SourceRevision) (string, error) {
	return WriteManifestListContext(context.Background(), name, refs, sources...)
}

// WriteManifestListContext publishes a local list after checking each source
// revision and its files. Lists with no named sources may contain remote refs.
func WriteManifestListContext(ctx context.Context, name model.Name, refs []Manifest, sources ...SourceRevision) (string, error) {
	return writeManifestList(ctx, name, refs, false, sources...)
}

// WriteManifestListPreserveLegacy stores a manifest list while keeping any
// legacy named manifest for the same model in place as a downgrade anchor. It
// returns the digest of the stored manifest-list document blob.
func WriteManifestListPreserveLegacy(name model.Name, refs []Manifest) (string, error) {
	return writeManifestList(context.Background(), name, refs, true)
}

func writeManifestList(ctx context.Context, name model.Name, refs []Manifest, preserveLegacy bool, sources ...SourceRevision) (string, error) {
	parent := Manifest{
		SchemaVersion: 2,
		MediaType:     MediaTypeManifestList,
		Manifests:     refs,
	}
	data, err := json.Marshal(parent)
	if err != nil {
		return "", err
	}
	if !name.IsFullyQualified() {
		return "", model.Unqualified(name)
	}
	if len(data) > MaxMetadataBytes {
		return "", ErrMetadataTooLarge
	}
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256(data))
	if len(sources) > 0 {
		parsed, err := parseManifest(data)
		if err != nil {
			return "", err
		}
		if err := publishInstalled(ctx, name, parsed, data, "", sources); err != nil {
			return "", err
		}
		return digest, nil
	}
	// Resolve locally available children before switching the name, under
	// the pruning lock. A partial list may still refer to absent variants.
	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if _, err := referencedBlobDigestsForData(digest, data); err != nil {
		return "", err
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}
	return digest, writeManifestDataLocked(name, data, !preserveLegacy)
}

var ErrCopySourceChanged = errors.New("source model changed during copy")

// WriteManifestCopy rechecks the source under the same lock that serializes
// publication and pruning. Preparing a local subset of a list may take time,
// during which its old layers could have lost their last reference.
func WriteManifestCopy(src, dst model.Name, snapshot, prepared []byte) error {
	if !src.IsFullyQualified() {
		return model.Unqualified(src)
	}
	if !dst.IsFullyQualified() {
		return model.Unqualified(dst)
	}
	if len(prepared) > MaxMetadataBytes {
		return ErrMetadataTooLarge
	}
	m, err := parseManifest(prepared)
	if err != nil {
		return err
	}
	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()
	path, root, err := resolveManifestPath(src)
	if err != nil {
		return err
	}
	current, _, _, err := readVerifiedManifestLocked(path, root)
	if err != nil {
		return err
	}
	if !bytes.Equal(current, snapshot) {
		return ErrCopySourceChanged
	}
	if err := checkInstalledLocked(context.Background(), m, ""); err != nil {
		return err
	}
	return writeManifestDataLocked(dst, prepared, true)
}

var ErrCreateSourceChanged = errors.New("source model changed during creation")

// Validate small named manifests under the same lock as publication and
// pruning. Expensive conversion and GGUF reads stay outside the lock.
func verifySourcesLocked(sources []SourceRevision) error {
	for _, source := range sources {
		if !source.name.IsFullyQualified() || source.digest == "" {
			return ErrCreateSourceChanged
		}
		path, root, err := resolveManifestPath(source.name)
		var current string
		if err == nil {
			_, _, current, err = readVerifiedManifestLocked(path, root)
		}
		if err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
		if err != nil || current != source.digest {
			return fmt.Errorf("%w: %s", ErrCreateSourceChanged, source.name.DisplayShortest())
		}
	}
	return nil
}

func writeManifestData(name model.Name, data []byte, removeLegacy bool, sources ...SourceRevision) error {
	if !name.IsFullyQualified() {
		return model.Unqualified(name)
	}

	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()
	if err := verifySourcesLocked(sources); err != nil {
		return err
	}
	return writeManifestDataLocked(name, data, removeLegacy)
}

func writeManifestDataLocked(name model.Name, data []byte, removeLegacy bool) error {
	digest, err := writeManifestBlob(data)
	if err != nil {
		return err
	}

	if err := linkManifest(name, digest); err != nil {
		return err
	}

	if !removeLegacy {
		return nil
	}

	return removeLegacyManifestPaths(name)
}

// WriteLegacyAnchor writes mf as a legacy manifest at name with the v2
// manifest blobs named by manifestDigests appended as layers. The extra layers
// exist only so a pre-manifest-list daemon's garbage collector, which retains
// just the digests listed by legacy manifests, cannot delete the manifest
// blobs during a downgrade. The first digest identifies the published parent.
func WriteLegacyAnchor(name model.Name, mf *Manifest, manifestDigests ...string) error {
	if !name.IsFullyQualified() {
		return model.Unqualified(name)
	}
	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()
	// Creating the anchor is a separate step after publication. Never
	// recreate a deleted tag or shadow a replacement from a later writer.
	if len(manifestDigests) > 0 {
		path, err := V2PathForName(name)
		if err != nil {
			return err
		}
		root, err := V2Path()
		if err != nil {
			return err
		}
		_, _, current, err := readVerifiedManifestLocked(path, root)
		if err != nil {
			return err
		}
		if !SameDigest(current, manifestDigests[0]) {
			return fmt.Errorf("model changed before downgrade anchor publication: %s", name.DisplayShortest())
		}
	}
	data, err := legacyAnchorData(mf, manifestDigests...)
	if err != nil {
		return err
	}
	return writeLegacyManifestDataLocked(name, data)
}

func legacyAnchorData(mf *Manifest, manifestDigests ...string) ([]byte, error) {
	if mf == nil {
		return nil, errors.New("downgrade anchor requires a manifest")
	}

	anchor := *mf
	anchor.Layers = slices.Clone(mf.Layers)
	for _, manifestDigest := range manifestDigests {
		digest, err := canonicalBlobDigest(manifestDigest)
		if err != nil {
			return nil, err
		}
		data, err := readManifestBlob(digest)
		if err != nil {
			return nil, err
		}
		mediaType := MediaTypeManifest
		var m Manifest
		if err := json.Unmarshal(data, &m); err == nil && m.MediaType == MediaTypeManifestList {
			mediaType = MediaTypeManifestList
		}
		anchor.Layers = append(anchor.Layers, Layer{
			MediaType: mediaType,
			Digest:    digest,
			Size:      int64(len(data)),
		})
	}

	return json.Marshal(anchor)
}

// WriteLegacyManifestData stores raw manifest bytes in the legacy named
// manifest tree for compatibility with older Ollama releases.
func WriteLegacyManifestData(name model.Name, data []byte) error {
	if !name.IsFullyQualified() {
		return model.Unqualified(name)
	}

	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()
	return writeLegacyManifestDataLocked(name, data)
}

func writeLegacyManifestDataLocked(name model.Name, data []byte) error {
	name = normalizeLogicalName(name)
	if !legacyManifestPathSupported(name) {
		return nil
	}

	manifestPath, err := LegacyPathForName(name)
	if err != nil {
		return err
	}
	return writeLegacyManifestPath(manifestPath, data)
}

func writeLegacyManifestPath(manifestPath string, data []byte) error {
	if err := os.MkdirAll(filepath.Dir(manifestPath), 0o755); err != nil {
		return err
	}

	temp, err := os.CreateTemp(filepath.Dir(manifestPath), ".manifest-*")
	if err != nil {
		return err
	}
	tempName := temp.Name()
	defer os.Remove(tempName)

	if _, err := temp.Write(data); err != nil {
		temp.Close()
		return err
	}
	if err := temp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tempName, 0o644); err != nil {
		return err
	}

	return replaceManifestPath(tempName, manifestPath)
}

func linkManifest(name model.Name, digest string) error {
	manifestPath, err := V2PathForName(name)
	if err != nil {
		return err
	}
	return linkManifestPath(manifestPath, digest)
}

func linkManifestPath(manifestPath, digest string) error {
	blobPath, err := BlobsPath(digest)
	if err != nil {
		return err
	}
	if _, err := os.Stat(blobPath); err != nil {
		return err
	}
	if err := checkBlobDigest(blobPath, digest); err != nil {
		return err
	}

	if err := os.MkdirAll(filepath.Dir(manifestPath), 0o755); err != nil {
		return err
	}

	// Avoid symlinks on windows
	if runtime.GOOS == "windows" {
		return copyManifestFile(blobPath, manifestPath)
	}

	if rel, err := filepath.Rel(filepath.Dir(manifestPath), blobPath); err == nil {
		tempName, err := tempManifestPath(filepath.Dir(manifestPath))
		if err != nil {
			return err
		}
		defer os.Remove(tempName)
		if err := os.Symlink(rel, tempName); err == nil {
			return replaceManifestPath(tempName, manifestPath)
		}
	}

	return copyManifestFile(blobPath, manifestPath)
}

func writeManifestBlob(data []byte) (string, error) {
	if len(data) > MaxMetadataBytes {
		return "", ErrMetadataTooLarge
	}
	sum := sha256.Sum256(data)
	digest := fmt.Sprintf("sha256:%x", sum)

	blobPath, err := BlobsPath(digest)
	if err != nil {
		return "", err
	}
	if existing, err := ReadMetadataFile(blobPath); err == nil && bytes.Equal(existing, data) {
		return digest, nil
	}

	blobs, err := BlobsPath("")
	if err != nil {
		return "", err
	}
	temp, err := os.CreateTemp(blobs, "sha256-")
	if err != nil {
		return "", err
	}
	tempName := temp.Name()
	defer os.Remove(tempName)

	if _, err := temp.Write(data); err != nil {
		temp.Close()
		return "", err
	}
	if err := temp.Close(); err != nil {
		return "", err
	}
	if err := os.Chmod(tempName, 0o644); err != nil {
		return "", err
	}
	if err := os.Rename(tempName, blobPath); err != nil {
		// Accept a racing identical blob; otherwise leave it untouched.
		if existing, readErr := ReadMetadataFile(blobPath); readErr == nil && bytes.Equal(existing, data) {
			return digest, nil
		}
		return "", err
	}

	return digest, nil
}

func copyManifestFile(src, dst string) error {
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()

	temp, err := os.CreateTemp(filepath.Dir(dst), ".manifest-*")
	if err != nil {
		return err
	}
	tempName := temp.Name()
	defer os.Remove(tempName)

	if _, err := io.Copy(temp, in); err != nil {
		temp.Close()
		return err
	}
	if err := temp.Close(); err != nil {
		return err
	}
	if err := os.Chmod(tempName, 0o644); err != nil {
		return err
	}

	return replaceManifestPath(tempName, dst)
}

func tempManifestPath(dir string) (string, error) {
	temp, err := os.CreateTemp(dir, ".manifest-*")
	if err != nil {
		return "", err
	}
	tempName := temp.Name()
	if err := temp.Close(); err != nil {
		os.Remove(tempName)
		return "", err
	}
	if err := os.Remove(tempName); err != nil {
		return "", err
	}

	return tempName, nil
}

func replaceManifestPath(tempName, dst string) error {
	// Go requests replacement on Windows too. Unlinking dst after a failed
	// rename can lose the last usable manifest if the staged file is unavailable.
	return os.Rename(tempName, dst)
}

// OpenVerifiedManifest opens a named manifest path rooted under root. Symlinks must resolve to a
// blob whose basename is sha256-<hex> and whose bytes hash to that digest.
// Regular-file manifests are treated as legacy/copy fallback manifests and are
// opened without mutating the local store. Their returned digest identifies the
// bytes read; regular files have no expected digest to compare against.
func OpenVerifiedManifest(path, root string) (*os.File, string, error) {
	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()
	return openVerifiedManifestLocked(path, root)
}

// NamedManifestPointsToDigest reports whether the v2 name is a symlink to the
// given content-addressed manifest blob. It checks the link and target without
// reading or hashing the blob. Legacy and copied manifests return false so
// callers can use full validation instead.
func NamedManifestPointsToDigest(n model.Name, digest string) bool {
	return matchNamedTag(n, digest, LinkedTag) == LinkedTag
}

// VerifiedNamedCopy checks the bytes of a regular v2 tag against a loaded
// manifest. Windows normally stores a copy, whose name, size and timestamps
// alone cannot prove its identity. This only identifies the parent of a list.
func VerifiedNamedCopy(n model.Name, digest string) bool {
	return matchNamedTag(n, digest, VerifiedCopy) == VerifiedCopy
}

// TagMatch distinguishes immutable blob links from regular tags whose
// contents must be verified again on each request.
type TagMatch uint8

const (
	NoTagMatch   TagMatch = 0
	LinkedTag    TagMatch = 1
	VerifiedCopy TagMatch = 2
)

// MatchLoadedTag resolves a warm model's tag once, regardless of how the
// filesystem stores it. A match on a list does not identify its child.
func MatchLoadedTag(n model.Name, digest string) TagMatch {
	return matchNamedTag(n, digest, LinkedTag|VerifiedCopy)
}

func matchNamedTag(n model.Name, digest string, allow TagMatch) TagMatch {
	if !n.IsFullyQualified() || ValidateDigest("sha256:"+digest) != nil {
		return NoTagMatch
	}
	if IsDigestReferenceName(n) {
		allow &^= VerifiedCopy
		if allow == 0 {
			return NoTagMatch
		}
	}
	root, err := V2Path()
	if err != nil {
		return NoTagMatch
	}
	rel := v2NameFilepath(canonicalV2Name(n))
	path := filepath.Join(root, rel)
	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()
	fi, err := os.Lstat(path)
	if err != nil {
		return NoTagMatch
	}
	if allow&LinkedTag != 0 && fi.Mode()&os.ModeSymlink != 0 {
		target, err := evalAbs(path)
		if err == nil && strings.EqualFold(filepath.Base(target), "sha256-"+digest) {
			if blob, err := BlobsPath("sha256:" + digest); err == nil && sameFile(target, blob) {
				return LinkedTag
			}
		}
		return NoTagMatch
	}
	// Keep resolution beneath the model store without repeatedly resolving
	// both full paths. Content-addressed links still use the blob path checks.
	if allow&VerifiedCopy == 0 || !fi.Mode().IsRegular() || fi.Size() > MaxMetadataBytes {
		return NoTagMatch
	}
	f, err := os.OpenInRoot(root, rel)
	if err != nil {
		return NoTagMatch
	}
	defer f.Close()
	if checkRegularManifest(f, fi) != nil {
		return NoTagMatch
	}
	hash, err := (&unverifiedManifestFile{file: f}).verifiedDigest()
	if err != nil || hash != digest {
		return NoTagMatch
	}
	return VerifiedCopy
}

// Check the opened file, including the size after a concurrent write.
func checkRegularManifest(f *os.File, fi os.FileInfo) error {
	opened, err := f.Stat()
	if err != nil {
		return err
	}
	if !opened.Mode().IsRegular() || !os.SameFile(fi, opened) {
		return errors.New("manifest changed while opening")
	}
	if opened.Size() > MaxMetadataBytes {
		return ErrMetadataTooLarge
	}
	return nil
}

func openVerifiedManifestLocked(path, root string) (*os.File, string, error) {
	opened, err := openManifestFileLocked(path, root)
	if err != nil {
		return nil, "", err
	}
	return opened.verifiedFile()
}

// unverifiedManifestFile keeps the opened bytes with the digest required for
// a content-addressed symlink. Regular files have no expected digest; their
// contents are hashed to establish their identity when read.
type unverifiedManifestFile struct {
	file           *os.File
	expectedDigest string
}

func (m *unverifiedManifestFile) checkDigest(digest string) error {
	if m.expectedDigest != "" && digest != m.expectedDigest {
		return errors.New("digest mismatch")
	}
	return nil
}

// Do not materialize large tensor manifests just to compare their identities.
var manifestHashBuffers = sync.Pool{New: func() any { return new([32 << 10]byte) }}

func (m *unverifiedManifestFile) verifiedDigest() (string, error) {
	h := sha256.New()
	buf := manifestHashBuffers.Get().(*[32 << 10]byte)
	n, err := io.CopyBuffer(h, io.LimitReader(m.file, MaxMetadataBytes+1), buf[:])
	manifestHashBuffers.Put(buf)
	if err != nil {
		return "", err
	}
	if n > MaxMetadataBytes {
		return "", ErrMetadataTooLarge
	}
	digest := fmt.Sprintf("%x", h.Sum(nil))
	return digest, m.checkDigest(digest)
}

// verifiedFile returns a rewound file after checking all its bytes. The caller
// owns the returned file.
func (m *unverifiedManifestFile) verifiedFile() (*os.File, string, error) {
	digest, err := m.verifiedDigest()
	if err != nil {
		m.file.Close()
		return nil, "", err
	}
	if _, err := m.file.Seek(0, io.SeekStart); err != nil {
		m.file.Close()
		return nil, "", err
	}
	return m.file, digest, nil
}

// verifiedData reads and checks the file in one pass, then closes it.
func (m *unverifiedManifestFile) verifiedData() ([]byte, string, error) {
	defer m.file.Close()
	data, err := ReadMetadata(m.file, -1)
	if err != nil {
		return nil, "", err
	}
	sum := sha256.Sum256(data)
	digest := fmt.Sprintf("%x", sum)
	if err := m.checkDigest(digest); err != nil {
		return nil, "", err
	}
	return data, digest, nil
}

// openManifestFileLocked checks the named path before opening its contents.
// Only the verification methods expose the contents to callers.
func openManifestFileLocked(path, root string) (*unverifiedManifestFile, error) {
	info, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}

	// A direct digest lookup must still verify the requested blob name.
	var expected string
	if filepath.Dir(path) == root && blobFilenamePattern.MatchString(filepath.Base(path)) {
		expected = strings.ToLower(strings.TrimPrefix(filepath.Base(path), "sha256-"))
	}
	if info.Mode().IsRegular() {
		if rel, err := filepath.Rel(root, path); err == nil && filepath.IsLocal(rel) {
			// Avoid walking both absolute paths for every regular tag.
			if f, err := os.OpenInRoot(root, rel); err == nil {
				if err := checkRegularManifest(f, info); err != nil {
					f.Close()
					return nil, err
				}
				return &unverifiedManifestFile{file: f, expectedDigest: expected}, nil
			}
		}
	}
	// Absolute directory links inside a store can require explicit
	// resolution. A symlink tag must always point at a verified blob.
	resolvedRoot, err := filepath.EvalSymlinks(root)
	if err != nil {
		return nil, err
	}
	target, err := evalAbs(path)
	if err != nil {
		return nil, err
	}

	if info.Mode()&os.ModeSymlink != 0 {
		base := filepath.Base(target)
		if !blobFilenamePattern.MatchString(base) {
			return nil, fmt.Errorf("manifest symlink target %q is not a sha256 blob", target)
		}

		digest := strings.ToLower(strings.TrimPrefix(base, "sha256-"))
		blobPath, err := BlobsPath("sha256:" + digest)
		if err != nil {
			return nil, err
		}
		if !sameFile(target, blobPath) {
			return nil, fmt.Errorf("manifest symlink target %q does not match blob %q", target, blobPath)
		}

		readPath := path
		if runtime.GOOS == "windows" {
			readPath = blobPath
		}
		f, err := openMetadataFile(readPath)
		if err != nil {
			return nil, err
		}
		if runtime.GOOS == "windows" {
			if err := checkBlobDigestReader(f, "sha256:"+digest); err != nil {
				f.Close()
				return nil, err
			}
			if _, err := f.Seek(0, io.SeekStart); err != nil {
				f.Close()
				return nil, err
			}
			if err := copyManifestFile(blobPath, path); err != nil {
				slog.Warn("could not replace manifest symlink", "path", path, "error", err)
			}
		}

		return &unverifiedManifestFile{file: f, expectedDigest: digest}, nil
	}

	if !pathWithin(target, resolvedRoot) {
		return nil, fmt.Errorf("manifest path %q resolves outside manifest directory", path)
	}

	f, err := openMetadataFile(path)
	if err != nil {
		return nil, err
	}

	return &unverifiedManifestFile{file: f, expectedDigest: expected}, nil
}

// MigrateManifestLinks moves legacy named manifests into manifests-v2. This is currently unwired but
// will be added in the future.
func MigrateManifestLinks() (int, error) {
	manifests, err := Path()
	if err != nil {
		return 0, err
	}

	matches, err := manifestPaths(manifests, nil, false)
	if err != nil {
		return 0, err
	}

	var migrated int
	for _, match := range matches {
		fi, err := os.Stat(match)
		if err != nil {
			return migrated, err
		}
		if fi.IsDir() {
			continue
		}

		rel, err := filepath.Rel(manifests, match)
		if err != nil {
			return migrated, fmt.Errorf("%s %w", match, err)
		}

		n := model.ParseNameFromFilepath(rel)
		if !n.IsFullyQualified() {
			slog.Warn("bad manifest name", "path", rel)
			continue
		}

		data, err := readManifestPath(match, manifests)
		if err != nil {
			return migrated, err
		}
		if err := WriteManifestData(normalizeLogicalName(n), data); err != nil {
			return migrated, err
		}
		migrated++
	}

	return migrated, nil
}

func readManifestPath(path, root string) ([]byte, error) {
	data, _, _, err := readVerifiedManifest(path, root)
	return data, err
}

func readVerifiedManifest(path, root string) ([]byte, os.FileInfo, string, error) {
	manifestStoreMu.Lock()
	defer manifestStoreMu.Unlock()
	return readVerifiedManifestLocked(path, root)
}

func readVerifiedManifestLocked(path, root string) ([]byte, os.FileInfo, string, error) {
	opened, err := openManifestFileLocked(path, root)
	if err != nil {
		return nil, nil, "", err
	}

	data, digest, err := opened.verifiedData()
	if err != nil {
		return nil, nil, "", err
	}
	fi, err := os.Lstat(path)
	if err != nil {
		return nil, nil, "", err
	}

	return data, fi, digest, nil
}

func pathWithin(path, root string) bool {
	rel, err := filepath.Rel(root, path)
	return err == nil && rel != "." && !strings.HasPrefix(rel, ".."+string(filepath.Separator)) && rel != ".."
}

func evalAbs(path string) (string, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	return filepath.EvalSymlinks(abs)
}

func sameFile(a, b string) bool {
	ai, err := os.Stat(a)
	if err != nil {
		return false
	}
	bi, err := os.Stat(b)
	if err != nil {
		return false
	}
	return os.SameFile(ai, bi)
}

func checkBlobDigest(path, digest string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer f.Close()

	return checkBlobDigestReader(f, digest)
}

func checkBlobDigestReader(r io.Reader, digest string) error {
	h := sha256.New()
	if _, err := io.Copy(h, r); err != nil {
		return err
	}

	got := fmt.Sprintf("sha256:%x", h.Sum(nil))
	if got != strings.ToLower(strings.Replace(digest, "-", ":", 1)) {
		return ErrLayerDigestMismatch
	}

	return nil
}

// FindName returns the stored spelling of a case-insensitive name match, or
// os.ErrNotExist. Like Manifests, it ignores invalid manifests and prefers v2
// entries, but only reads manifest contents for matching names.
func FindName(n model.Name) (model.Name, error) {
	refs, err := namedManifestRefs(true, &n)
	if err != nil {
		return model.Name{}, err
	}

	for name, ref := range refs {
		if _, err := parseManifestFile(name, ref.path, ref.root, runnerPreferences()); err == nil {
			return name, nil
		}
	}
	return model.Name{}, os.ErrNotExist
}

// FindNamedManifestForRunner finds a named model case-insensitively and returns
// its verified, runner-selected manifest. It reports an invalid matching
// manifest when no valid selection exists.
func FindNamedManifestForRunner(n model.Name, runner string) (*Manifest, error) {
	refs, err := namedManifestRefs(true, &n)
	if err != nil {
		return nil, err
	}

	var invalid, noCompatible error
	for name, ref := range refs {
		selected, err := parseManifestFile(name, ref.path, ref.root, runnerPreferencesFor(runner))
		if err == nil {
			return selected, nil
		} else if errors.Is(err, ErrNoCompatibleManifest) {
			noCompatible = err
		} else if invalid == nil {
			invalid = err
		}
	}
	if invalid != nil {
		return nil, invalid
	}
	if noCompatible != nil {
		return nil, noCompatible
	}
	return nil, os.ErrNotExist
}

func Manifests(continueOnError bool) (map[model.Name]*Manifest, error) {
	return ManifestsContext(context.Background(), continueOnError)
}

// ManifestsContext lets a disconnected reader abandon a scan before opening
// the next manifest. Never return a partial set as a successful listing.
func ManifestsContext(ctx context.Context, continueOnError bool) (map[model.Name]*Manifest, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	refs, err := namedManifestRefs(continueOnError, nil)
	if err != nil {
		return nil, err
	}

	ms := make(map[model.Name]*Manifest, len(refs))
	for n, ref := range refs {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		m, err := parseManifestFile(n, ref.path, ref.root, runnerPreferences())
		if err != nil {
			if !continueOnError {
				return nil, fmt.Errorf("%s %w", n, err)
			}
			slog.Warn("bad manifest", "name", n, "error", err)
			continue
		}

		ms[n] = m
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return ms, nil
}

type namedManifestRef struct {
	path string
	root string
}

func namedManifestRefs(continueOnError bool, target *model.Name) (map[model.Name]namedManifestRef, error) {
	refs := make(map[model.Name]namedManifestRef)
	err := visitManifestRefs(continueOnError, target, func(n model.Name, ref namedManifestRef) error {
		if _, ok := refs[n]; !ok {
			refs[n] = ref
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return refs, nil
}

func visitManifestRefs(continueOnError bool, target *model.Name, visit func(model.Name, namedManifestRef) error) error {
	for _, getRoot := range []func() (string, error){V2Path, Path} {
		root, err := getRoot()
		if err != nil {
			return err
		}
		matches, err := manifestPaths(root, target, continueOnError)
		if err != nil {
			return err
		}
		if err := visitManifestMatches(root, matches, continueOnError, visit); err != nil {
			return err
		}
	}
	return nil
}

// Enumerate literal paths: the store directory itself may contain brackets.
// Single-name lookups keep the stored spelling, including public host aliases.
func manifestPaths(root string, target *model.Name, continueOnError bool) ([]string, error) {
	var parts [4]string
	if target != nil {
		if !target.IsValid() {
			return nil, nil
		}
		parts = [4]string{target.Host, target.Namespace, target.Model, target.Tag}
	}
	paths := []string{root}
	for depth, want := range parts {
		var next []string
		for _, path := range paths {
			entries, err := os.ReadDir(path)
			if err != nil && !continueOnError {
				return nil, err
			}
			for _, e := range entries {
				if target != nil {
					part := e.Name()
					if depth == 0 {
						part = decodeV2ManifestHost(part)
						if isDefaultPublicHost(part) && isDefaultPublicHost(want) {
							part = want
						}
					}
					if !strings.EqualFold(part, want) {
						continue
					}
				}
				child := filepath.Join(path, e.Name())
				if depth < len(parts)-1 && !e.IsDir() {
					if e.Type()&os.ModeSymlink == 0 {
						continue
					}
					info, err := os.Stat(child)
					if err != nil && !continueOnError && !os.IsNotExist(err) {
						return nil, err
					}
					if err != nil || !info.IsDir() {
						continue
					}
				}
				next = append(next, child)
			}
		}
		paths = next
	}
	return paths, nil
}

func visitManifestMatches(root string, matches []string, continueOnError bool, visit func(model.Name, namedManifestRef) error) error {
	for _, match := range matches {
		// An interrupted atomic replacement can leave a staging file here.
		// It is never a valid tag, and may still belong to an active writer.
		if manifestTempPattern.MatchString(filepath.Base(match)) {
			continue
		}
		fi, err := os.Lstat(match)
		// A rename or deletion between ReadDir and Lstat should not break
		// /api/tags. Strict callers such as pruning still need a full snapshot.
		if continueOnError && os.IsNotExist(err) {
			continue
		}
		if err != nil {
			return err
		}

		if !fi.IsDir() {
			rel, err := filepath.Rel(root, match)
			if err != nil {
				if !continueOnError {
					return fmt.Errorf("%s %w", match, err)
				}
				slog.Warn("bad filepath", "path", match, "error", err)
				continue
			}

			n := parseStoredManifestFilepath(rel)
			if !n.IsValid() {
				if !continueOnError {
					return fmt.Errorf("invalid manifest name: %s", rel)
				}
				slog.Warn("bad manifest name", "path", rel)
				continue
			}

			if err := visit(normalizeLogicalName(n), namedManifestRef{path: match, root: root}); err != nil {
				return err
			}
		}
	}

	return nil
}
