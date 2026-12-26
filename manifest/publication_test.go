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

func TestCannotReuseDirectoryAsModelLayer(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256(nil))
	dir, err := BlobsPath(digest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if _, err := NewLayerFromLayer(digest, MediaTypeImageModel, "test"); err == nil {
		t.Fatal("directory accepted as model layer")
	}
}

func TestVerifiedImportRepairsIncompleteLayer(t *testing.T) {
	payload := []byte("complete model layer")
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256(payload))
	corrupt := bytes.Clone(payload)
	corrupt[0] ^= 1
	for _, source := range []string{"stream", "file"} {
		t.Run(source, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			dst, err := BlobsPath(digest)
			if err != nil {
				t.Fatal(err)
			}
			for _, existing := range [][]byte{payload[:3], corrupt, payload} {
				if err := os.WriteFile(dst, existing, 0o644); err != nil {
					t.Fatal(err)
				}
				before, err := os.Stat(dst)
				if err != nil {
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
				if bytes.Equal(existing, payload) {
					if after, err := os.Stat(dst); err != nil || !os.SameFile(before, after) {
						t.Fatalf("valid existing layer was replaced: %v", err)
					}
				}
			}
		})
	}
}
