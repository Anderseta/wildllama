package manifest

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/types/model"
)

func TestDiscardDownloadKeepsInstalledAndOtherPendingWeights(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", filepath.Join(t.TempDir(), "models [local]"))
	layer := func(value string) Layer {
		t.Helper()
		l, err := NewLayer(strings.NewReader(value), MediaTypeImageModel)
		if err != nil {
			t.Fatal(err)
		}
		return l
	}
	weights, projector, shared, unrelated := layer("weights"), layer("projector"), layer("shared"), layer("unrelated")
	config, err := NewLayer(strings.NewReader(`{}`), MediaTypeImageConfig)
	if err != nil {
		t.Fatal(err)
	}
	if err := WriteManifest(model.ParseName("installed"), config, []Layer{shared}); err != nil {
		t.Fatal(err)
	}
	name := model.ParseName("huggingface.co/owner/model:q4")
	if err := PinDownload(name, []string{weights.Digest, projector.Digest, shared.Digest}); err != nil {
		t.Fatal(err)
	}
	if err := PinDownload(model.ParseName("another-pending"), []string{"sha256:" + strings.ToUpper(projector.Digest[7:])}); err != nil {
		t.Fatal(err)
	}
	weightPath, _ := BlobsPath(weights.Digest)
	var deleted []string
	for _, suffix := range []string{"", "-partial", "-partial-0", "-partial-15", ".tmp"} {
		file := weightPath + suffix
		if err := os.WriteFile(file, []byte("partial"), 0644); err != nil {
			t.Fatal(err)
		}
		deleted = append(deleted, file)
	}
	odd := weightPath + "-partial-not-a-number"
	if err := os.WriteFile(odd, []byte("unrelated"), 0644); err != nil {
		t.Fatal(err)
	}
	result, err := DiscardDownload(name)
	if err != nil || result.RemovedFiles != 5 || result.RetainedBlobs != 2 {
		t.Fatalf("cleanup: %+v, %v", result, err)
	}
	for _, file := range deleted {
		if _, err := os.Stat(file); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("retained canceled artifact %s: %v", file, err)
		}
	}
	for _, digest := range []string{projector.Digest, shared.Digest, unrelated.Digest} {
		path, _ := BlobsPath(digest)
		if _, err := os.Stat(path); err != nil {
			t.Fatalf("lost retained weights: %s: %v", path, err)
		}
	}
	if _, err := os.Stat(odd); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(downloadPinPath(name)); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("pin remains: %v", err)
	}
	if again, err := DiscardDownload(name); err != nil || again.RemovedFiles != 0 {
		t.Fatalf("non-idempotent cleanup: %+v %v", again, err)
	}
}

func TestDiscardDownloadCleansOnlyUnsharedPartialsOfInstalledBlob(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	digest := "sha256:" + strings.Repeat("a", 64)
	path, err := BlobsPath(digest)
	if err != nil {
		t.Fatal(err)
	}
	installed, err := LegacyPathForName(model.ParseName("installed"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(installed), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(installed, []byte(`{"schemaVersion":2,"layers":[{"digest":"`+digest+`"}]}`), 0600); err != nil {
		t.Fatal(err)
	}
	first, last := model.ParseName("one"), model.ParseName("two")
	for _, name := range []model.Name{first, last} {
		if err := PinDownload(name, []string{digest}); err != nil {
			t.Fatal(err)
		}
	}
	partials := []string{"-partial", "-partial-0", "-partial-0.123456789.tmp", ".tmp"}
	keep := []string{"", "-partial-0.custom.tmp"}
	all := append(keep, partials...)
	for _, suffix := range all {
		if err := os.WriteFile(path+suffix, []byte("data"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	if res, err := DiscardDownload(first); err != nil || res.RemovedFiles != 0 || res.RetainedBlobs != 1 {
		t.Fatalf("shared download: %+v, %v", res, err)
	}
	for _, suffix := range all {
		if _, err := os.Stat(path + suffix); err != nil {
			t.Fatalf("lost shared file %q: %v", suffix, err)
		}
	}
	if res, err := DiscardDownload(last); err != nil || res.RemovedFiles != len(partials) || res.RetainedBlobs != 1 || len(res.DiscardedDigests) != 0 {
		t.Fatalf("last download: %+v, %v", res, err)
	}
	for _, suffix := range keep {
		if _, err := os.Stat(path + suffix); err != nil {
			t.Fatalf("lost installed or unrelated file %q: %v", suffix, err)
		}
	}
	for _, suffix := range partials {
		if _, err := os.Stat(path + suffix); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("partial remained %q: %v", suffix, err)
		}
	}
}

func TestDiscardDownloadFailsClosedOnCorruptMetadataAndInstalledManifest(t *testing.T) {
	for _, corrupt := range []string{"pin", "manifest", "directory"} {
		t.Run(corrupt, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			weights, err := NewLayer(strings.NewReader("keep on error"), MediaTypeImageModel)
			if err != nil {
				t.Fatal(err)
			}
			name := model.ParseName("pending")
			if err := PinDownload(name, []string{weights.Digest}); err != nil {
				t.Fatal(err)
			}
			switch corrupt {
			case "pin":
				if err := os.WriteFile(downloadPinPath(name), []byte(`{"model":"pending","digests":["../../outside"]}`), 0644); err != nil {
					t.Fatal(err)
				}
			case "manifest":
				path, _ := V2PathForName(model.ParseName("broken"))
				if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
					t.Fatal(err)
				}
				if err := os.WriteFile(path, []byte("{"), 0644); err != nil {
					t.Fatal(err)
				}
			case "directory":
				path, _ := BlobsPath(weights.Digest)
				if err := os.Mkdir(path+"-partial", 0755); err != nil {
					t.Fatal(err)
				}
			}
			if _, err := DiscardDownload(name); err == nil {
				t.Fatal("unsafe cleanup accepted")
			}
			path, _ := BlobsPath(weights.Digest)
			if _, err := os.Stat(path); err != nil {
				t.Fatal("deleted before validating all references")
			}
			if _, err := os.Stat(downloadPinPath(name)); err != nil {
				t.Fatal("lost retry metadata")
			}
		})
	}
}
