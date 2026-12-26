package manifest

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/types/model"
)

func TestCleanupRetainsShadowedLegacyShards(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("shared")
	pending := model.ParseName("pending")
	first := writeManifestBlobForTest(t, []byte("shard one"))
	second := writeManifestBlobForTest(t, []byte("shard two"))
	legacy := Manifest{SchemaVersion: 2, Layers: []Layer{{Digest: first}, {Digest: second}}}
	if err := WriteLegacyManifestData(name, mustMarshal(t, legacy)); err != nil {
		t.Fatal(err)
	}
	if err := WriteManifestDataPreserveLegacy(name, []byte(`{"schemaVersion":2,"runner":"ggml"}`)); err != nil {
		t.Fatal(err)
	}
	ms, err := Manifests(false)
	if err != nil || len(ms) != 1 {
		t.Fatalf("logical listing: %v %v", ms, err)
	}
	for got, m := range ms {
		if !got.EqualFold(name) || m.Runner != RunnerGGML {
			t.Fatalf("logical listing lost v2 precedence: %v %v", got, m)
		}
	}
	if removed, err := RemoveUnreferencedBlobs(first); err != nil || len(removed) != 0 {
		t.Errorf("pruned fallback shard: %v %v", removed, err)
	}
	if err := PinDownload(pending, []string{second}); err != nil {
		t.Fatal(err)
	}
	if got, err := DiscardDownload(pending); err != nil || got.RetainedBlobs != 1 || got.RemovedFiles != 0 {
		t.Errorf("discarded fallback shard: %+v %v", got, err)
	}
	if removed, err := RemoveNamed(name); err != nil || !slices.Contains(removed, first) || !slices.Contains(removed, second) {
		t.Errorf("removing both versions left fallback shards: %v %v", removed, err)
	}
}

func TestDigestRemovalClearsAnchorAndAliasPins(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	weight := writeManifestBlobForTest(t, []byte("model bytes"))
	m := Manifest{SchemaVersion: 2, Layers: []Layer{{Digest: weight}}}
	data := mustMarshal(t, m)
	digest := "sha256:" + digestOf(data)
	names := []model.Name{model.ParseName("example"), model.ParseName("alias")}
	for _, name := range names {
		if err := WriteManifestData(name, data); err != nil {
			t.Fatal(err)
		}
		if err := WriteLegacyAnchor(name, &m, digest); err != nil {
			t.Fatal(err)
		}
		if err := PinDownload(canonicalV2Name(name), []string{weight}); err != nil {
			t.Fatal(err)
		}
	}
	removed, err := RemoveNamed(model.ParseName(strings.Replace(digest, ":", "-", 1)))
	if err != nil || !slices.Contains(removed, digest) || !slices.Contains(removed, weight) {
		t.Errorf("digest cleanup: %v %v", removed, err)
	}
	for _, name := range names {
		if _, err := ResolvePathForName(name); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("deleted tag %s came back: %v", name, err)
		}
	}
	if pins, err := DownloadPinnedBlobs(); err != nil || len(pins) != 0 {
		t.Errorf("pins for deleted aliases: %v %v", pins, err)
	}
}

func TestDigestRemovalPreservesIndependentFallback(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("independent")
	data := []byte(`{"schemaVersion":2}`)
	digest := "sha256:" + digestOf(data)
	fallback := Manifest{SchemaVersion: 2, Layers: []Layer{{MediaType: MediaTypeImageJSON, Digest: digest}}}
	if err := WriteLegacyManifestData(name, mustMarshal(t, fallback)); err != nil {
		t.Fatal(err)
	}
	if err := WriteManifestDataPreserveLegacy(name, data); err != nil {
		t.Fatal(err)
	}
	if err := PinDownload(name, []string{digest}); err != nil {
		t.Fatal(err)
	}
	if removed, err := RemoveNamed(model.ParseName(strings.Replace(digest, ":", "-", 1))); err != nil || len(removed) != 0 {
		t.Fatalf("deleted shared data: %v %v", removed, err)
	}
	if m, err := ParseNamedManifest(name); err != nil || !slices.Equal(m.Layers, fallback.Layers) {
		t.Fatalf("lost independent legacy tag: %v %v", m, err)
	}
	if pins, err := DownloadPinnedBlobs(); err != nil || len(pins) != 1 {
		t.Fatalf("surviving tag lost its pin: %v %v", pins, err)
	}
}

func TestDigestRemovalReleasesLastChildPin(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("last-child")
	shard := writeManifestBlobForTest(t, []byte("shard"))
	child := createManifestForTest("", shard, RunnerGGML)
	digest := writeManifestBlobForTest(t, mustMarshal(t, child))
	ref, err := NewManifestReference(digest, RunnerGGML, FormatGGUF)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := WriteManifestList(name, []Manifest{ref}); err != nil {
		t.Fatal(err)
	}
	if err := PinDownload(name, []string{shard}); err != nil {
		t.Fatal(err)
	}
	if removed, err := RemoveNamed(model.ParseName(strings.Replace(digest, ":", "-", 1))); err != nil || !slices.Contains(removed, shard) {
		t.Fatalf("last list child left pinned shards: %v %v", removed, err)
	}
}

func TestCleanupStopsOnDamagedFallback(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("damaged-fallback")
	if err := WriteLegacyManifestData(name, []byte("{")); err != nil {
		t.Fatal(err)
	}
	if err := WriteManifestDataPreserveLegacy(name, []byte("{}")); err != nil {
		t.Fatal(err)
	}
	shard := writeManifestBlobForTest(t, []byte("keep until repaired"))
	if removed, err := RemoveUnreferencedBlobs(shard); err == nil || len(removed) != 0 {
		t.Fatalf("pruned with incomplete fallback references: %v %v", removed, err)
	}
	if _, err := readManifestBlob(shard); err != nil {
		t.Fatalf("lost potential fallback shard: %v", err)
	}
}

func TestDiscardDownloadRecognizesPublicHostAlias(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("interrupted")
	previous := writeManifestBlobForTest(t, []byte("old choice"))
	shard := writeManifestBlobForTest(t, []byte("shard"))
	if err := PinDownload(canonicalV2Name(name), []string{previous}); err != nil {
		t.Fatal(err)
	}
	if err := PinDownload(name, []string{shard}); err != nil {
		t.Fatal(err)
	}
	if pins, err := DownloadPinnedBlobs(); err != nil || len(pins) != 1 {
		t.Fatalf("resuming via alias created two pins: %v %v", pins, err)
	}
	if got, err := DiscardDownload(name); err != nil || got.RemovedFiles != 1 {
		t.Fatalf("discard by alias: %+v %v", got, err)
	}
	if _, err := readManifestBlob(previous); err != nil {
		t.Fatalf("discard deleted an unrelated earlier selection: %v", err)
	}
}

func TestCleanupIgnoresInterruptedManifestStaging(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("working")
	if err := WriteManifestData(name, []byte(`{}`)); err != nil {
		t.Fatal(err)
	}
	path, err := V2PathForName(name)
	if err != nil {
		t.Fatal(err)
	}
	temp := filepath.Join(filepath.Dir(path), ".manifest-123456")
	if err := os.WriteFile(temp, []byte("{"), 0600); err != nil {
		t.Fatal(err)
	}
	garbage := writeManifestBlobForTest(t, []byte("unused"))
	if removed, err := RemoveUnreferencedBlobs(garbage); err != nil || !slices.Contains(removed, garbage) {
		t.Fatalf("abandoned staging file blocked cleanup: %v %v", removed, err)
	}
	if _, err := os.Stat(temp); err != nil {
		t.Fatalf("cleanup touched a possibly active writer: %v", err)
	}
}

func TestPartialManifestListTriesNextMatchingRunner(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	missing, err := NewManifestReference("sha256:"+strings.Repeat("a", 64), RunnerGGML, FormatGGUF)
	if err != nil {
		t.Fatal(err)
	}
	local := createManifestForTest("", writeManifestBlobForTest(t, []byte("local")), RunnerGGML)
	refs := []Manifest{missing, local}
	if remote, err := SelectManifestReferenceForRunner(refs, RunnerGGML); err != nil || remote.Digest() != missing.Digest() {
		t.Fatalf("remote selection changed: %v %v", remote, err)
	}
	name := model.ParseName("partial")
	if _, err := WriteManifestList(name, refs); err != nil {
		t.Fatal(err)
	}
	got, err := ParseNamedManifestForRunner(name, RunnerGGML)
	if err != nil || !slices.Equal(got.Layers, local.Layers) {
		t.Fatalf("missing variant hid a local manifest: %v %v", got, err)
	}
	path, err := BlobsPath(missing.BlobDigest())
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("mismatched blob"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := ParseNamedManifestForRunner(name, RunnerGGML); !errors.Is(err, ErrLayerDigestMismatch) {
		t.Fatalf("corrupt first variant silently ignored: %v", err)
	}
}
