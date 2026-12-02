package manifest

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"testing"
)

func TestFailedManifestReplacementPreservesCurrentVersion(t *testing.T) {
	dir := t.TempDir()
	dest := filepath.Join(dir, "latest")
	if err := os.WriteFile(dest, []byte("previous manifest"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := replaceManifestPath(filepath.Join(dir, "missing-stage"), dest); err == nil {
		t.Fatal("missing replacement succeeded")
	}
	if data, err := os.ReadFile(dest); err != nil || string(data) != "previous manifest" {
		t.Fatalf("previous manifest lost: %q, %v", data, err)
	}
}

func TestVerifiedImportRepairsIncompleteLayer(t *testing.T) {
	payload := []byte("complete model layer")
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256(payload))
	for _, source := range []string{"stream", "file"} {
		t.Run(source, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			dst, err := BlobsPath(digest)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(dst, payload[:3], 0o644); err != nil {
				t.Fatal(err)
			}
			var layer Layer
			if source == "file" {
				stage := filepath.Join(t.TempDir(), "stage")
				if err := os.WriteFile(stage, payload, 0o644); err != nil {
					t.Fatal(err)
				}
				layer, err = NewLayerFromFile(stage, MediaTypeImageModel)
			} else {
				layer, err = NewLayer(bytes.NewReader(payload), MediaTypeImageModel)
			}
			if err != nil || layer.Digest != digest || layer.Size != int64(len(payload)) {
				t.Fatalf("import: %+v, %v", layer, err)
			}
			if got, err := os.ReadFile(dst); err != nil || !bytes.Equal(got, payload) {
				t.Fatalf("stored layer: %q, %v", got, err)
			}
		})
	}
}
