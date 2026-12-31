package manifest

import (
	"errors"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/types/model"
)

func TestEditInstalledVariantPreservesList(t *testing.T) {
	for _, inline := range []bool{false, true} {
		t.Run(map[bool]string{false: "reference", true: "inline"}[inline], func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			name := model.ParseName("multiple")
			layer := func(s string) Layer {
				return Layer{Digest: writeManifestBlobForTest(t, []byte(s)), Size: int64(len(s)), MediaType: MediaTypeImageModel}
			}
			ref := func(digest, runner string) Manifest {
				r, err := NewManifestReference(digest, runner, FormatGGUF)
				if err != nil {
					t.Fatal(err)
				}
				return r
			}
			old, newLayer := layer("old"), layer("new")
			base := Manifest{SchemaVersion: 2, MediaType: MediaTypeManifest, Layers: []Layer{old}, Format: FormatGGUF}
			shared := writeManifestBlobForTest(t, mustMarshal(t, base))
			remote := ref("sha256:"+strings.Repeat("c", 64), RunnerMLX)
			other := ref(shared, RunnerGGML)
			selected := ref(shared, RunnerLlamaCPP)
			if inline {
				selected = base
				selected.Runner = RunnerLlamaCPP
			}
			parent, err := WriteManifestList(name, []Manifest{remote, other, selected})
			if err != nil {
				t.Fatal(err)
			}
			if err := WriteLegacyAnchor(name, &base, parent, shared); err != nil {
				t.Fatal(err)
			}
			before, err := ParseNamedManifestForRunner(name, RunnerLlamaCPP)
			if err != nil {
				t.Fatal(err)
			}
			candidates, err := ReferencedBlobDigestsForName(name)
			if err != nil {
				t.Fatal(err)
			}
			edit := func(dst model.Name) error {
				return WriteInstalledManifest(t.Context(), dst, Layer{}, []Layer{newLayer}, RunnerLlamaCPP, FormatGGUF, before.SourceRevision())
			}
			derived := model.ParseName("detached")
			if err := edit(derived); err != nil {
				t.Fatal(err)
			}
			if m, _, err := ReadManifestSnapshot(derived); err != nil || m.MediaType != MediaTypeManifest {
				t.Fatalf("a new name must still derive a single variant: %v %v", m, err)
			}
			if err := edit(name); err != nil {
				t.Fatal(err)
			}
			if err := edit(name); !errors.Is(err, ErrCreateSourceChanged) {
				t.Fatalf("stale edit returned %v", err)
			}
			if _, err := RemoveUnreferencedBlobs(candidates...); err != nil {
				t.Fatal(err)
			}
			got, data, err := ReadManifestSnapshot(name)
			if err != nil || len(got.Manifests) != 3 || got.Manifests[0].BlobDigest() != remote.BlobDigest() ||
				got.Manifests[1].BlobDigest() != shared || got.Manifests[2].isReference() == inline {
				t.Fatalf("lost or reordered variants: %s %v", data, err)
			}
			for runner, want := range map[string]Layer{RunnerLlamaCPP: newLayer, RunnerGGML: old} {
				m, err := ParseNamedManifestForRunner(name, runner)
				if err != nil || !slices.Equal(m.Layers, []Layer{want}) {
					t.Errorf("wrong variant for %s: %v %v", runner, m, err)
				}
				if _, err := readManifestBlob(want.Digest); err != nil {
					t.Error(err)
				}
			}
			path, err := LegacyPathForName(name)
			if err != nil {
				t.Fatal(err)
			}
			if anchor, err := os.ReadFile(path); err != nil || !legacyAnchorForDigest(anchor, digestOf(data)) || legacyAnchorForDigest(anchor, parent) {
				t.Fatalf("stale downgrade anchor: %s %v", anchor, err)
			}
		})
	}
}
