package manifest

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/ollama/ollama/types/model"
)

func TestPublishingRespectsCanceledPullAndLegacySizes(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("legacy")
	digest := writeManifestBlobForTest(t, []byte("weights"))
	data := mustMarshal(t, Manifest{Layers: []Layer{{Digest: digest}}})
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := WritePulledManifestContext(ctx, name, data, ""); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected cancellation, got %v", err)
	}
	if _, err := ReadManifestData(name); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("published a canceled pull: %v", err)
	}
	if err := WritePulledManifest(name, data, ""); err != nil {
		t.Fatal(err)
	}
}

func TestPublishingLegacyAnchorRequiresCurrentParent(t *testing.T) {
	for _, action := range []string{"deleted", "replaced"} {
		t.Run(action, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			name := model.ParseName("current")
			weights := writeManifestBlobForTest(t, []byte("weights"))
			child := Manifest{SchemaVersion: 2, Layers: []Layer{{Digest: weights}}}
			data := mustMarshal(t, child)
			digest := writeManifestBlobForTest(t, data)
			if err := WriteManifestData(name, data); err != nil {
				t.Fatal(err)
			}
			if action == "deleted" {
				// Another local name keeps the old manifest blob alive.
				if err := WriteManifestData(model.ParseName("other"), data); err != nil {
					t.Fatal(err)
				}
				if _, err := RemoveNamed(name); err != nil {
					t.Fatal(err)
				}
			} else if err := WriteManifestData(name, mustMarshal(t, Manifest{SchemaVersion: 2})); err != nil {
				t.Fatal(err)
			}
			if err := WriteLegacyAnchor(name, &child, digest); err == nil {
				t.Error("published stale downgrade anchor")
			}
			path, err := LegacyPathForName(name)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
				t.Errorf("stale model resurrected: %v", err)
			}
		})
	}
}

func TestPublishingCannotReplaceModelWithIncompleteFiles(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	add := func(data, kind string) Layer {
		t.Helper()
		layer, err := NewLayer(strings.NewReader(data), kind)
		if err != nil {
			t.Fatal(err)
		}
		return layer
	}
	name := model.ParseName("ready")
	cfg := add("{}", MediaTypeImageConfig)
	first := add("old", MediaTypeImageModel)
	if err := WriteManifest(name, cfg, []Layer{first}); err != nil {
		t.Fatal(err)
	}
	old, err := ReadManifestData(name)
	if err != nil {
		t.Fatal(err)
	}
	for _, mode := range []string{"removed", "short", "directory", "config", "child", "mismatched-child", "copy", "copy-list", "empty-copy"} {
		t.Run(mode, func(t *testing.T) {
			layer := add("new-"+mode, MediaTypeImageModel)
			config := add(mode, MediaTypeImageConfig)
			candidate := Manifest{SchemaVersion: 2, MediaType: MediaTypeManifest, Config: config, Layers: []Layer{layer}}
			data, err := json.Marshal(candidate)
			if err != nil {
				t.Fatal(err)
			}
			source := model.ParseName("pending")
			var selected string
			switch mode {
			case "child", "mismatched-child", "copy-list":
				child, err := WriteManifestBlob(data)
				if err != nil {
					t.Fatal(err)
				}
				entry, err := NewManifestReference(child, RunnerLlamaCPP, FormatGGUF)
				if err != nil {
					t.Fatal(err)
				}
				selected = child
				if mode == "mismatched-child" {
					entry.digest = strings.Repeat("b", 64)
				}
				data, err = json.Marshal(Manifest{MediaType: MediaTypeManifestList, Manifests: []Manifest{entry}})
				if err != nil {
					t.Fatal(err)
				}
			case "empty-copy":
				data = []byte("null")
			}
			isCopy := strings.Contains(mode, "copy")
			if isCopy {
				if err := WriteManifestData(source, data); err != nil {
					t.Fatal(err)
				}
			}
			if mode == "config" {
				layer = config
			}
			path, err := BlobsPath(layer.Digest)
			if err != nil {
				t.Fatal(err)
			}
			switch mode {
			case "short":
				err = os.Truncate(path, 2)
			case "mismatched-child", "empty-copy":
			default:
				err = os.Remove(path)
				if err == nil && mode == "directory" {
					err = os.Mkdir(path, 0700)
				}
			}
			if err != nil {
				t.Fatal(err)
			}
			if isCopy {
				err = WriteManifestCopy(source, name, data, data)
			} else {
				err = WritePulledManifest(name, data, selected)
			}
			if err == nil {
				t.Error("published incomplete model")
			}
			current, err := ReadManifestData(name)
			if err != nil || !bytes.Equal(old, current) {
				t.Errorf("working destination lost: %v", err)
			}
		})
	}
}
