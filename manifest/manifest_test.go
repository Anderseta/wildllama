package manifest

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/types/model"
)

func TestGGUFWeightReferenceTouchInterval(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	layer, err := NewLayer(strings.NewReader("fixture"), MediaTypeImageModel)
	if err != nil {
		t.Fatal(err)
	}
	path, err := BlobsPath(layer.Digest)
	if err != nil {
		t.Fatal(err)
	}
	for _, kind := range []string{MediaTypeImageModel, MediaTypeImageDraft, MediaTypeImageProjector, MediaTypeImageTemplate} {
		for _, age := range []time.Duration{LayerTouchInterval / 2, 2 * LayerTouchInterval} {
			when := time.Now().Add(-age)
			if err := os.Chtimes(path, when, when); err != nil {
				t.Fatal(err)
			}
			before, err := os.Stat(path)
			if err != nil {
				t.Fatal(err)
			}
			if _, err := NewLayerFromLayer(layer.Digest, kind, "profile"); err != nil {
				t.Fatal(err)
			}
			after, err := os.Stat(path)
			if err != nil {
				t.Fatal(err)
			}
			wantTouch := age >= LayerTouchInterval || kind == MediaTypeImageTemplate
			if after.ModTime().After(before.ModTime()) != wantTouch {
				t.Fatalf("kind %s age %v: unexpected refresh", kind, age)
			}
		}
	}
}

func createManifestAtRoot(t *testing.T, path, root, name string) {
	t.Helper()

	p := filepath.Join(path, root, name)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		t.Fatal(err)
	}

	f, err := os.Create(p)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()

	if err := json.NewEncoder(f).Encode(Manifest{}); err != nil {
		t.Fatal(err)
	}
}

func createManifest(t *testing.T, path, name string) {
	t.Helper()
	createManifestAtRoot(t, path, "manifests", name)
}

func createManifestForTest(configDigest, layerDigest, runner string) Manifest {
	return Manifest{
		SchemaVersion: 2,
		MediaType:     MediaTypeManifest,
		Runner:        runner,
		Format:        FormatGGUF,
		Config: Layer{
			MediaType: "application/vnd.docker.container.image.v1+json",
			Digest:    configDigest,
			Size:      12,
		},
		Layers: []Layer{
			{
				MediaType: "application/vnd.ollama.image.model",
				Digest:    layerDigest,
				Size:      34,
			},
		},
	}
}

func createManifestListData(t *testing.T, manifests ...Manifest) []byte {
	t.Helper()

	ml := Manifest{
		SchemaVersion: 2,
		MediaType:     MediaTypeManifestList,
		Manifests:     manifests,
	}

	data, err := json.Marshal(ml)
	if err != nil {
		t.Fatal(err)
	}

	return data
}

func writeManifestBlobForTest(t *testing.T, data []byte) string {
	t.Helper()

	digest, err := writeManifestBlob(data)
	if err != nil {
		t.Fatal(err)
	}

	return digest
}

func TestWriteManifestStoresManifestAsBlob(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	name := model.ParseName("example")
	config := Layer{
		MediaType: "application/vnd.docker.container.image.v1+json",
		Digest:    "sha256:" + strings.Repeat("a", 64),
		Size:      12,
	}

	if err := WriteManifest(name, config, nil); err != nil {
		t.Fatal(err)
	}

	manifestPath, err := V2PathForName(name)
	if err != nil {
		t.Fatal(err)
	}
	if runtime.GOOS == "windows" {
		info, err := os.Lstat(manifestPath)
		if err != nil {
			t.Fatal(err)
		}
		if !info.Mode().IsRegular() {
			t.Fatalf("Windows manifest mode = %v, want regular file", info.Mode())
		}
	}
	manifestData, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatal(err)
	}

	sum := sha256.Sum256(manifestData)
	digest := fmt.Sprintf("sha256:%x", sum)
	blobPath, err := BlobsPath(digest)
	if err != nil {
		t.Fatal(err)
	}
	blobData, err := os.ReadFile(blobPath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(blobData, manifestData) {
		t.Fatal("manifest path and blob content differ")
	}

	m, err := ParseNamedManifest(name)
	if err != nil {
		t.Fatal(err)
	}
	if got := m.Digest(); got != fmt.Sprintf("%x", sum) {
		t.Fatalf("digest = %q, want %x", got, sum)
	}
	if got := m.BlobDigest(); got != digest {
		t.Fatalf("blob digest = %q, want %q", got, digest)
	}
}

func TestReadManifestSymlink(t *testing.T) {
	for _, action := range []string{"read", "parse", "prune", "corrupt"} {
		t.Run(action, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			name := model.ParseName("example")
			data := createManifestListData(t,
				createManifestForTest("sha256:"+strings.Repeat("a", 64), "sha256:"+strings.Repeat("b", 64), RunnerGGML),
				createManifestForTest("sha256:"+strings.Repeat("c", 64), "sha256:"+strings.Repeat("d", 64), RunnerLlamaCPP),
			)
			digest := writeManifestBlobForTest(t, data)
			blobPath, err := BlobsPath(digest)
			if err != nil {
				t.Fatal(err)
			}
			path, err := V2PathForName(name)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
				t.Fatal(err)
			}
			target, err := filepath.Rel(filepath.Dir(path), blobPath)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(target, path); err != nil {
				t.Skipf("symlink unavailable: %v", err)
			}

			if action == "corrupt" {
				if err := os.WriteFile(blobPath, []byte("corrupt"), 0o644); err != nil {
					t.Fatal(err)
				}
				if _, err := ReadManifestData(name); err == nil || !strings.Contains(err.Error(), "digest mismatch") {
					t.Fatalf("ReadManifestData error = %v, want digest mismatch", err)
				}
				root, err := V2Path()
				if err != nil {
					t.Fatal(err)
				}
				f, _, err := OpenVerifiedManifest(path, root)
				if err == nil {
					f.Close()
					t.Fatal("OpenVerifiedManifest accepted a corrupt blob")
				}
				if !strings.Contains(err.Error(), "digest mismatch") {
					t.Fatalf("OpenVerifiedManifest error = %v, want digest mismatch", err)
				}
				if got, err := os.Readlink(path); err != nil || got != target {
					t.Fatalf("invalid manifest link changed: target = %q, error = %v", got, err)
				}
				return
			}

			switch action {
			case "parse":
				if _, err := ParseNamedManifest(name); err != nil {
					t.Fatal(err)
				}
			case "prune":
				if removed, err := RemoveUnreferencedBlobs(digest); err != nil || len(removed) != 0 {
					t.Fatalf("pruning linked manifest: removed = %v, error = %v", removed, err)
				}
			default:
				got, err := ReadManifestData(name)
				if err != nil {
					t.Fatal(err)
				}
				if !bytes.Equal(got, data) {
					t.Fatal("repair changed the manifest list")
				}
			}
			info, err := os.Lstat(path)
			if err != nil {
				t.Fatal(err)
			}
			if runtime.GOOS == "windows" {
				if !info.Mode().IsRegular() {
					t.Fatalf("repaired manifest mode = %v, want regular file", info.Mode())
				}
			} else if got, err := os.Readlink(path); err != nil || got != target {
				t.Fatalf("manifest link changed: target = %q, error = %v", got, err)
			}
			got, err := os.ReadFile(path)
			if err != nil || !bytes.Equal(got, data) {
				t.Fatalf("repaired file differs from manifest list: %v", err)
			}
		})
	}
}

func TestV2ManifestPathEscapesHostPort(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	name := model.ParseNameBare("127.0.0.1:12345/library/test:latest")
	data := []byte(`{"schemaVersion":2,"mediaType":"application/vnd.docker.distribution.manifest.v2+json"}`)
	if err := WriteManifestData(name, data); err != nil {
		t.Fatal(err)
	}
	if got, err := FindName(name); err != nil || got.String() != name.String() {
		t.Fatalf("FindName = %v, %v; want %v, nil", got, err, name)
	}

	manifestPath, err := V2PathForName(name)
	if err != nil {
		t.Fatal(err)
	}
	root, err := V2Path()
	if err != nil {
		t.Fatal(err)
	}
	rel, err := filepath.Rel(root, manifestPath)
	if err != nil {
		t.Fatal(err)
	}
	parts := strings.Split(rel, string(filepath.Separator))
	if len(parts) != 4 {
		t.Fatalf("manifest path %q has %d parts, want 4", rel, len(parts))
	}
	if got, want := parts[0], "127.0.0.1%3A12345"; got != want {
		t.Fatalf("encoded host path part = %q, want %q", got, want)
	}

	gotData, err := ReadManifestData(name)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(gotData, data) {
		t.Fatal("read manifest data differs from written manifest data")
	}

	manifests, err := Manifests(false)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := manifests[name]; !ok {
		t.Fatalf("manifest %s was not enumerated", name)
	}
}

func TestManifestStoreLockKeepsManifestBlobDuringConcurrentPrune(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	name := model.ParseName("example")
	data := []byte(`{"schemaVersion":2,"mediaType":"application/vnd.docker.distribution.manifest.v2+json"}`)
	sum := sha256.Sum256(data)
	digest := fmt.Sprintf("sha256:%x", sum)
	blobPath, err := BlobsPath(digest)
	if err != nil {
		t.Fatal(err)
	}

	manifestStoreMu.Lock()
	locked := true
	unlock := func() {
		if locked {
			manifestStoreMu.Unlock()
			locked = false
		}
	}
	defer unlock()

	if got, err := writeManifestBlob(data); err != nil {
		t.Fatal(err)
	} else if !SameDigest(got, digest) {
		t.Fatalf("manifest blob digest = %q, want %q", got, digest)
	}

	pruneDone := make(chan error, 1)
	go func() {
		_, err := RemoveUnreferencedBlobs(digest)
		pruneDone <- err
	}()

	select {
	case err := <-pruneDone:
		t.Fatalf("prune completed before manifest link was visible: %v", err)
	case <-time.After(100 * time.Millisecond):
	}

	if err := linkManifest(name, digest); err != nil {
		t.Fatal(err)
	}
	unlock()

	if err := <-pruneDone; err != nil {
		t.Fatal(err)
	}

	if _, err := os.Stat(blobPath); err != nil {
		t.Fatalf("manifest blob was pruned after link: %v", err)
	}
	if _, err := ParseNamedManifest(name); err != nil {
		t.Fatalf("manifest was not readable after concurrent prune: %v", err)
	}
}

func TestPruneRetainsWeightsWhenAnotherManifestIsDamaged(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	layer, err := NewLayer(strings.NewReader("shared weights"), "application/vnd.ollama.image.model")
	if err != nil {
		t.Fatal(err)
	}
	name := model.ParseName("damaged")
	if err := WriteManifest(name, Layer{}, []Layer{layer}); err != nil {
		t.Fatal(err)
	}
	// This named document is still present, but its references cannot be read.
	path, err := V2PathForName(name)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("{"), 0644); err != nil {
		t.Fatal(err)
	}
	removed, err := RemoveUnreferencedBlobs(layer.Digest)
	if len(removed) != 0 || err == nil {
		t.Fatalf("prune on incomplete catalog removed %v, error %v", removed, err)
	}
	blob, err := BlobsPath(layer.Digest)
	if err != nil {
		t.Fatal(err)
	}
	if data, err := os.ReadFile(blob); err != nil || string(data) != "shared weights" {
		t.Fatalf("lost layer: %q %v", data, err)
	}
}

func BenchmarkManifestLayerReferences(b *testing.B) {
	b.Setenv("OLLAMA_MODELS", b.TempDir())
	m := Manifest{SchemaVersion: 2, MediaType: MediaTypeManifest}
	for i := range 256 {
		m.Layers = append(m.Layers, Layer{Digest: fmt.Sprintf("sha256:%064x", i), Size: 4})
	}
	data, err := json.Marshal(m)
	if err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if got, err := referencedBlobDigestsForData("", data); err != nil || len(got) != len(m.Layers) {
			b.Fatalf("references: %d, %v", len(got), err)
		}
	}
}

func TestStoreWithLiteralBracketsKeepsNamedLayers(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", filepath.Join(t.TempDir(), "models [local]"))
	layer, err := NewLayer(strings.NewReader("named weights"), "application/vnd.ollama.image.model")
	if err != nil {
		t.Fatal(err)
	}
	name := model.ParseName("named")
	if err := WriteManifest(name, Layer{}, []Layer{layer}); err != nil {
		t.Fatal(err)
	}
	models, err := Manifests(false)
	if err != nil || len(models) != 1 {
		t.Errorf("expected one named model in literal directory, got %v, error %v", models, err)
	}
	if removed, err := RemoveUnreferencedBlobs(layer.Digest); err != nil || len(removed) != 0 {
		t.Fatalf("pruning named layer: removed %v, error %v", removed, err)
	}
	prefix := strings.TrimPrefix(layer.Digest, "sha256:")[:16]
	if digest, found, err := ResolveDigestReference(prefix); err != nil || !found || digest != layer.Digest {
		t.Fatalf("lookup by prefix: %q %v %v", digest, found, err)
	}
}

func TestWriteManifestBlobDoesNotRemoveDestinationOnRenameFailure(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	data := []byte(`{"schemaVersion":2,"mediaType":"application/vnd.docker.distribution.manifest.v2+json"}`)
	sum := sha256.Sum256(data)
	digest := fmt.Sprintf("sha256:%x", sum)
	blobPath, err := BlobsPath(digest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(blobPath, 0o755); err != nil {
		t.Fatal(err)
	}

	if _, err := writeManifestBlob(data); err == nil {
		t.Fatal("writeManifestBlob succeeded with an existing directory at the blob path")
	}

	fi, err := os.Lstat(blobPath)
	if err != nil {
		t.Fatal(err)
	}
	if !fi.IsDir() {
		t.Fatalf("blob path was replaced; mode = %s, want directory", fi.Mode())
	}
}

func TestParseNamedManifestUsesNamedPathModTime(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	name := model.ParseName("example")
	data := []byte(`{"schemaVersion":2,"mediaType":"application/vnd.docker.distribution.manifest.v2+json"}`)
	if err := WriteManifestData(name, data); err != nil {
		t.Fatal(err)
	}

	manifestPath, err := ResolvePathForName(name)
	if err != nil {
		t.Fatal(err)
	}
	namedInfo, err := os.Lstat(manifestPath)
	if err != nil {
		t.Fatal(err)
	}

	mf, err := ParseNamedManifest(name)
	if err != nil {
		t.Fatal(err)
	}
	blobPath, err := BlobsPath(mf.BlobDigest())
	if err != nil {
		t.Fatal(err)
	}
	oldBlobTime := namedInfo.ModTime().Add(-time.Hour)
	if err := os.Chtimes(blobPath, oldBlobTime, oldBlobTime); err != nil {
		t.Fatal(err)
	}

	mf, err = ParseNamedManifest(name)
	if err != nil {
		t.Fatal(err)
	}
	if got := mf.FileInfo().ModTime(); !got.Equal(namedInfo.ModTime()) {
		t.Fatalf("manifest mod time = %s, want named path %s", got, namedInfo.ModTime())
	}
}

func TestDigestReference(t *testing.T) {
	hex := strings.Repeat("a", 64)
	digest, ok := DigestReference("sha256-" + hex)
	if !ok {
		t.Fatal("DigestReference() did not parse valid reference")
	}
	if digest != "sha256:"+hex {
		t.Fatalf("digest = %q, want sha256:%s", digest, hex)
	}

	for _, ref := range []string{
		"sha256:" + hex,
		"/tmp/sha256-" + hex,
		"../sha256-" + hex,
		"library/sha256-" + hex,
		"sha256-" + strings.Repeat("g", 64),
	} {
		if _, ok := DigestReference(ref); ok {
			t.Fatalf("DigestReference(%q) parsed unexpectedly", ref)
		}
	}
}

func TestParseNamedManifestByDigestReference(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	m := createManifestForTest(
		"sha256:"+strings.Repeat("a", 64),
		"sha256:"+strings.Repeat("b", 64),
		RunnerLlamaCPP,
	)
	data, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	digest := writeManifestBlobForTest(t, data)
	digestRef := strings.Replace(digest, ":", "-", 1)

	got, err := ParseNamedManifest(model.ParseName(digestRef))
	if err != nil {
		t.Fatal(err)
	}
	if got.BlobDigest() != digest {
		t.Fatalf("BlobDigest() = %q, want %q", got.BlobDigest(), digest)
	}
	if got.Runner != RunnerLlamaCPP {
		t.Fatalf("Runner = %q, want %q", got.Runner, RunnerLlamaCPP)
	}
}

func TestParseManifestListByDigestReference(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	child := createManifestForTest(
		"sha256:"+strings.Repeat("a", 64),
		"sha256:"+strings.Repeat("b", 64),
		RunnerGGML,
	)
	childData, err := json.Marshal(child)
	if err != nil {
		t.Fatal(err)
	}
	childDigest := writeManifestBlobForTest(t, childData)
	childRef, err := NewManifestReference(childDigest, RunnerGGML, FormatGGUF)
	if err != nil {
		t.Fatal(err)
	}

	parentData := createManifestListData(t, childRef)
	parentDigest := writeManifestBlobForTest(t, parentData)
	parentRef := strings.Replace(parentDigest, ":", "-", 1)

	raw, err := ReadManifestData(model.ParseName(parentRef))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(raw, parentData) {
		t.Fatal("ReadManifestData() returned different parent manifest bytes")
	}

	got, err := ParseNamedManifestForRunner(model.ParseName(parentRef), RunnerGGML)
	if err != nil {
		t.Fatal(err)
	}
	if got.BlobDigest() != parentDigest {
		t.Fatalf("BlobDigest() = %q, want parent %q", got.BlobDigest(), parentDigest)
	}
	if got.SelectedDigest() != strings.TrimPrefix(childDigest, "sha256:") {
		t.Fatalf("SelectedDigest() = %q, want child %q", got.SelectedDigest(), strings.TrimPrefix(childDigest, "sha256:"))
	}
	if got.Runner != RunnerGGML {
		t.Fatalf("Runner = %q, want %q", got.Runner, RunnerGGML)
	}
}

func TestRemoveNamedByDigestReference(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	name := model.ParseName("example")
	if err := WriteManifest(
		name,
		Layer{
			MediaType: "application/vnd.docker.container.image.v1+json",
			Digest:    "sha256:" + strings.Repeat("a", 64),
			Size:      12,
		},
		nil,
	); err != nil {
		t.Fatal(err)
	}

	m, err := ParseNamedManifest(name)
	if err != nil {
		t.Fatal(err)
	}
	digestRef := strings.Replace(m.BlobDigest(), ":", "-", 1)

	if _, err := RemoveNamed(model.ParseName(digestRef)); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolvePathForName(name); !os.IsNotExist(err) {
		t.Fatalf("ResolvePathForName() error = %v, want not exist", err)
	}
	blobPath, err := BlobsPath(m.BlobDigest())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(blobPath); !os.IsNotExist(err) {
		t.Fatalf("manifest blob still exists, stat error = %v", err)
	}
}

func TestSelectManifestUsesRunnerPreference(t *testing.T) {
	ml := Manifest{
		SchemaVersion: 2,
		MediaType:     MediaTypeManifestList,
		Manifests: []Manifest{
			createManifestForTest("sha256:"+strings.Repeat("a", 64), "sha256:"+strings.Repeat("b", 64), RunnerGGML),
			createManifestForTest("sha256:"+strings.Repeat("c", 64), "sha256:"+strings.Repeat("d", 64), RunnerLlamaCPP),
		},
	}

	child, err := selectManifestWithPreferences(ml.Manifests, []string{RunnerLlamaCPP, RunnerGGML})
	if err != nil {
		t.Fatal(err)
	}
	if child.Runner != RunnerLlamaCPP {
		t.Fatalf("runner = %q, want %q", child.Runner, RunnerLlamaCPP)
	}
}

func TestSelectManifestReferenceDoesNotResolveBlob(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	ref, err := NewManifestReference("sha256:"+strings.Repeat("a", 64), RunnerGGML, FormatGGUF)
	if err != nil {
		t.Fatal(err)
	}

	child, err := selectManifestReferenceWithPreferences([]Manifest{ref}, []string{RunnerGGML})
	if err != nil {
		t.Fatal(err)
	}
	if got := child.BlobDigest(); got != "sha256:"+strings.Repeat("a", 64) {
		t.Fatalf("blob digest = %q, want selected reference digest", got)
	}

	child, err = SelectManifestReferenceForRunner([]Manifest{ref}, RunnerGGML)
	if err != nil {
		t.Fatal(err)
	}
	if got := child.BlobDigest(); got != "sha256:"+strings.Repeat("a", 64) {
		t.Fatalf("blob digest = %q, want selected reference digest", got)
	}
}

func TestSelectManifestRejectsOldOllamaRunner(t *testing.T) {
	_, err := selectManifestWithPreferences([]Manifest{
		createManifestForTest("sha256:"+strings.Repeat("a", 64), "sha256:"+strings.Repeat("b", 64), "ollama"),
	}, []string{RunnerGGML})
	if !errors.Is(err, ErrNoCompatibleManifest) {
		t.Fatalf("err = %v, want %v", err, ErrNoCompatibleManifest)
	}
}

func TestParseNamedManifestResolvesManifestList(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	name := model.ParseName("example")

	ggml := createManifestForTest("sha256:"+strings.Repeat("a", 64), "sha256:"+strings.Repeat("b", 64), RunnerGGML)
	ggmlData, err := json.Marshal(ggml)
	if err != nil {
		t.Fatal(err)
	}
	ggmlDigest := writeManifestBlobForTest(t, ggmlData)

	llamacpp := createManifestForTest("sha256:"+strings.Repeat("c", 64), "sha256:"+strings.Repeat("d", 64), RunnerLlamaCPP)
	llamacppData, err := json.Marshal(llamacpp)
	if err != nil {
		t.Fatal(err)
	}
	llamacppDigest := writeManifestBlobForTest(t, llamacppData)

	parentData := createManifestListData(t, llamacpp, ggml)

	if err := WriteManifestData(name, parentData); err != nil {
		t.Fatal(err)
	}

	m, err := ParseNamedManifest(name)
	if err != nil {
		t.Fatal(err)
	}

	parentSum := sha256.Sum256(parentData)
	if got := m.Digest(); got != fmt.Sprintf("%x", parentSum) {
		t.Fatalf("digest = %q, want %x", got, parentSum)
	}
	if got := m.BlobDigest(); got != fmt.Sprintf("sha256:%x", parentSum) {
		t.Fatalf("blob digest = %q, want sha256:%x", got, parentSum)
	}
	if got := m.SelectedDigest(); got != strings.TrimPrefix(llamacppDigest, "sha256:") {
		t.Fatalf("selected digest = %q, want %q", got, strings.TrimPrefix(llamacppDigest, "sha256:"))
	}
	if got := m.Runner; got != RunnerLlamaCPP {
		t.Fatalf("runner = %q, want %q", got, RunnerLlamaCPP)
	}
	if got := m.Format; got != FormatGGUF {
		t.Fatalf("format = %q, want %q", got, FormatGGUF)
	}
	if got := m.Config.Digest; got != "sha256:"+strings.Repeat("c", 64) {
		t.Fatalf("config digest = %q, want selected child config", got)
	}

	m, err = ParseNamedManifestForRunner(name, RunnerLlamaCPP)
	if err != nil {
		t.Fatal(err)
	}
	if got := m.Runner; got != RunnerLlamaCPP {
		t.Fatalf("runner = %q, want %q", got, RunnerLlamaCPP)
	}
	if got := m.SelectedDigest(); got != strings.TrimPrefix(llamacppDigest, "sha256:") {
		t.Fatalf("selected digest = %q, want %q", got, strings.TrimPrefix(llamacppDigest, "sha256:"))
	}
	if got := m.Config.Digest; got != "sha256:"+strings.Repeat("c", 64) {
		t.Fatalf("config digest = %q, want selected child config", got)
	}

	referenced, err := ReferencedBlobDigestsForName(name)
	if err != nil {
		t.Fatal(err)
	}
	for _, digest := range []string{llamacppDigest, ggmlDigest} {
		if !slices.Contains(referenced, digest) {
			t.Fatalf("referenced blob digests missing child manifest %s", digest)
		}
	}

	raw, err := ReadManifestData(name)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(raw, parentData) {
		t.Fatal("ReadManifestData did not return the parent manifest list")
	}

	selected, err := ReadSelectedManifestData(name)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(selected, llamacppData) {
		t.Fatal("ReadSelectedManifestData did not return the selected child manifest")
	}
}

func TestReferencedVariantUsesVerifiedDigest(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	claimed := "sha256:" + strings.Repeat("a", 64)
	data := []byte(fmt.Sprintf(`{"digest":%q,"config":{"digest":%q}}`, claimed, claimed))
	digest := writeManifestBlobForTest(t, data)
	ref, err := NewManifestReference(digest, RunnerGGML, FormatGGUF)
	if err != nil {
		t.Fatal(err)
	}
	name := model.ParseName("verified-child")
	if _, err := WriteManifestList(name, []Manifest{ref}); err != nil {
		t.Fatal(err)
	}
	m, err := ParseNamedManifest(name)
	if err != nil {
		t.Fatal(err)
	}
	variants, err := m.LocalVariants()
	if err != nil || len(variants) != 1 {
		t.Fatalf("variants = %v, err = %v", variants, err)
	}
	for _, child := range []*Manifest{m, &variants[0]} {
		if !SameDigest(child.SelectedDigest(), digest) {
			t.Errorf("selected digest = %q, want verified digest %q", child.SelectedDigest(), digest)
		}
	}
}

func TestRegistryValidatesAllInlineVariants(t *testing.T) {
	ref, err := NewManifestReference("sha256:"+strings.Repeat("a", 64), RunnerGGML, FormatGGUF)
	if err != nil {
		t.Fatal(err)
	}
	inline := createManifestForTest("sha256:"+strings.Repeat("b", 64), "sha256:"+strings.Repeat("c", 64), RunnerLlamaCPP)
	if _, err := ParseRegistryManifest(createManifestListData(t, ref, inline)); err != nil {
		t.Fatal(err)
	}
	inline.Layers[0].Digest = "invalid"
	for _, malformed := range []Manifest{inline, {Runner: RunnerLlamaCPP}} {
		if _, err := ParseRegistryManifest(createManifestListData(t, ref, malformed)); err == nil {
			t.Errorf("accepted invalid inline variant %+v", malformed)
		}
	}
}

func TestTotalSizeRejectsInvalidVariantSizes(t *testing.T) {
	first := Manifest{Runner: RunnerGGML, Config: Layer{Digest: "sha256:" + strings.Repeat("a", 64), Size: 1}}
	second := Manifest{Runner: RunnerLlamaCPP, Config: Layer{Digest: "sha256:" + strings.Repeat("b", 64)}}
	for _, size := range []int64{-1, math.MaxInt64} {
		second.Config.Size = size
		if got, err := totalSizeForManifestData(createManifestListData(t, first, second)); err == nil {
			t.Errorf("accepted invalid size %d, total %d", size, got)
		}
	}
}

func TestTotalSizeForNameIncludesAllManifestListChildren(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	name := model.ParseName("example")

	sharedLayerData := []byte("shared layer")
	ggufConfigData := []byte("gguf config")
	ggufLayerData := []byte("gguf layer")
	mlxConfigData := []byte("mlx config")
	mlxLayerData := []byte("mlx layer")

	sharedLayerDigest := writeManifestBlobForTest(t, sharedLayerData)
	ggufConfigDigest := writeManifestBlobForTest(t, ggufConfigData)
	ggufLayerDigest := writeManifestBlobForTest(t, ggufLayerData)
	mlxConfigDigest := writeManifestBlobForTest(t, mlxConfigData)
	mlxLayerDigest := writeManifestBlobForTest(t, mlxLayerData)

	gguf := Manifest{
		SchemaVersion: 2,
		MediaType:     MediaTypeManifest,
		Runner:        RunnerGGML,
		Format:        FormatGGUF,
		Config: Layer{
			MediaType: "application/vnd.docker.container.image.v1+json",
			Digest:    ggufConfigDigest,
			Size:      int64(len(ggufConfigData)),
		},
		Layers: []Layer{
			{
				MediaType: "application/vnd.ollama.image.model",
				Digest:    sharedLayerDigest,
				Size:      int64(len(sharedLayerData)),
			},
			{
				MediaType: "application/vnd.ollama.image.model",
				Digest:    ggufLayerDigest,
				Size:      int64(len(ggufLayerData)),
			},
		},
	}
	ggufData, err := json.Marshal(gguf)
	if err != nil {
		t.Fatal(err)
	}
	ggufManifestDigest := writeManifestBlobForTest(t, ggufData)
	ggufRef, err := NewManifestReference(ggufManifestDigest, gguf.Runner, gguf.Format)
	if err != nil {
		t.Fatal(err)
	}

	mlx := Manifest{
		SchemaVersion: 2,
		MediaType:     MediaTypeManifest,
		Runner:        RunnerMLX,
		Format:        FormatSafetensors,
		Config: Layer{
			MediaType: "application/vnd.docker.container.image.v1+json",
			Digest:    mlxConfigDigest,
			Size:      int64(len(mlxConfigData)),
		},
		Layers: []Layer{
			{
				MediaType: MediaTypeImageTensor,
				Digest:    sharedLayerDigest,
				Size:      int64(len(sharedLayerData)),
			},
			{
				MediaType: MediaTypeImageTensor,
				Digest:    mlxLayerDigest,
				Size:      int64(len(mlxLayerData)),
			},
		},
	}
	mlxData, err := json.Marshal(mlx)
	if err != nil {
		t.Fatal(err)
	}
	mlxManifestDigest := writeManifestBlobForTest(t, mlxData)
	mlxRef, err := NewManifestReference(mlxManifestDigest, mlx.Runner, mlx.Format)
	if err != nil {
		t.Fatal(err)
	}

	if err := WriteManifestData(name, createManifestListData(t, ggufRef, mlxRef)); err != nil {
		t.Fatal(err)
	}

	size, err := TotalSizeForName(name)
	if err != nil {
		t.Fatal(err)
	}

	want := int64(len(ggufConfigData) + len(sharedLayerData) + len(ggufLayerData) + len(mlxConfigData) + len(mlxLayerData))
	if size != want {
		t.Fatalf("size = %d, want %d", size, want)
	}
}

func TestManifestListRejectsIndirectChildrenBeforePruning(t *testing.T) {
	for _, kind := range []string{"list", "reference"} {
		t.Run(kind, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			weight := writeManifestBlobForTest(t, []byte("weight"))
			leaf := createManifestForTest("", weight, RunnerLlamaCPP)
			makeRef := func(m Manifest) Manifest {
				t.Helper()
				data, err := json.Marshal(m)
				if err != nil {
					t.Fatal(err)
				}
				ref, err := NewManifestReference(writeManifestBlobForTest(t, data), RunnerLlamaCPP, FormatGGUF)
				if err != nil {
					t.Fatal(err)
				}
				return ref
			}
			child := makeRef(leaf)
			if kind == "list" {
				child = Manifest{MediaType: MediaTypeManifestList, Manifests: []Manifest{child}}
			}
			name := model.ParseName("indirect")
			original, err := WriteManifestList(name, []Manifest{makeRef(leaf)})
			if err != nil {
				t.Fatal(err)
			}
			indirect := makeRef(child)
			if _, err := WriteManifestList(name, []Manifest{indirect}); err == nil {
				t.Error("published an unsupported list over a working name")
			}
			if refs, err := ReferencedBlobDigestsForName(name); err != nil || !slices.Contains(refs, original) {
				t.Fatalf("previous name lost: %v, %v", refs, err)
			}
			// Simulate an existing store created before publication validation.
			if err := WriteManifestData(name, createManifestListData(t, indirect)); err != nil {
				t.Fatal(err)
			}
			if _, err := ParseNamedManifestForRunner(name, RunnerLlamaCPP); err == nil {
				t.Error("accepted a non-runnable child")
			}
			if _, err := TotalSizeForName(name); err == nil {
				t.Error("reported size for an incomplete traversal")
			}
			if _, err := RemoveUnreferencedBlobs(weight); err == nil {
				t.Error("pruned with incomplete references")
			}
			path, err := BlobsPath(weight)
			if err != nil {
				t.Fatal(err)
			}
			if data, err := os.ReadFile(path); err != nil || string(data) != "weight" {
				t.Fatalf("lost referenced weight: %q, %v", data, err)
			}
		})
	}
}

func TestManifestRejectsAmbiguousLayoutBeforePruning(t *testing.T) {
	for _, data := range []string{
		`{"schemaVersion":2,"manifests":[{"layers":[]}]}`,
		`{"mediaType":"` + MediaTypeManifestList + `","layers":[{}],"manifests":[]}`,
		`{"mediaType":"` + MediaTypeManifestList + `","manifests":[{"manifests":[{}]}]}`,
	} {
		if _, err := referencedBlobDigestsForData("", []byte(data)); err == nil {
			t.Errorf("incomplete references accepted for %s", data)
		}
	}
}

func TestPartialManifestListTracksPresentAndMissingChildren(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	name := model.ParseName("example")

	configData := []byte("gguf config")
	layerData := []byte("gguf layer")
	configDigest := writeManifestBlobForTest(t, configData)
	layerDigest := writeManifestBlobForTest(t, layerData)

	child := Manifest{
		SchemaVersion: 2,
		MediaType:     MediaTypeManifest,
		Runner:        RunnerGGML,
		Format:        FormatGGUF,
		Config: Layer{
			MediaType: "application/vnd.docker.container.image.v1+json",
			Digest:    configDigest,
			Size:      int64(len(configData)),
		},
		Layers: []Layer{
			{
				MediaType: "application/vnd.ollama.image.model",
				Digest:    layerDigest,
				Size:      int64(len(layerData)),
			},
		},
	}
	childData, err := json.Marshal(child)
	if err != nil {
		t.Fatal(err)
	}
	childDigest := writeManifestBlobForTest(t, childData)
	childRef, err := NewManifestReference(childDigest, child.Runner, child.Format)
	if err != nil {
		t.Fatal(err)
	}

	missingDigest := "sha256:" + strings.Repeat("e", 64)
	missingRef, err := NewManifestReference(missingDigest, RunnerMLX, FormatSafetensors)
	if err != nil {
		t.Fatal(err)
	}

	parentData := createManifestListData(t, childRef, missingRef)
	if err := WriteManifestData(name, parentData); err != nil {
		t.Fatal(err)
	}
	if got, err := FindName(name); err != nil || got.String() != name.String() {
		t.Fatalf("FindName = %v, %v; want %v, nil", got, err, name)
	}
	parentSum := sha256.Sum256(parentData)
	parentDigest := fmt.Sprintf("sha256:%x", parentSum)

	referenced, err := ReferencedBlobDigestsForName(name)
	if err != nil {
		t.Fatal(err)
	}
	for _, digest := range []string{parentDigest, childDigest, missingDigest, configDigest, layerDigest} {
		if !slices.Contains(referenced, digest) {
			t.Fatalf("referenced blob digests missing %s: %#v", digest, referenced)
		}
	}

	size, err := TotalSizeForName(name)
	if err != nil {
		t.Fatal(err)
	}
	want := int64(len(configData) + len(layerData))
	if size != want {
		t.Fatalf("size = %d, want %d", size, want)
	}
}

func TestParseNamedManifestLeavesLegacyManifestInPlace(t *testing.T) {
	models := t.TempDir()
	t.Setenv("OLLAMA_MODELS", models)

	name := model.ParseName("example")
	createManifest(t, models, name.Filepath())

	manifestPath, err := PathForName(name)
	if err != nil {
		t.Fatal(err)
	}

	if _, err := ParseNamedManifest(name); err != nil {
		t.Fatal(err)
	}

	fi, err := os.Lstat(manifestPath)
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode()&os.ModeSymlink != 0 {
		t.Fatal("legacy manifest was converted to a symlink while reading")
	}

	data, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(data)
	blobPath, err := BlobsPath(fmt.Sprintf("sha256:%x", sum))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(blobPath); !os.IsNotExist(err) {
		t.Fatalf("legacy manifest read created blob: %v", err)
	}
}

func TestMigrateManifestLinks(t *testing.T) {
	models := t.TempDir()
	t.Setenv("OLLAMA_MODELS", models)

	name := model.ParseName("example")
	createManifest(t, models, name.Filepath())

	migrated, err := MigrateManifestLinks()
	if err != nil {
		t.Fatal(err)
	}
	if migrated != 1 {
		t.Fatalf("migrated = %d, want 1", migrated)
	}

	manifestPath, err := V2PathForName(name)
	if err != nil {
		t.Fatal(err)
	}
	manifestData, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(manifestData)
	blobPath, err := BlobsPath(fmt.Sprintf("sha256:%x", sum))
	if err != nil {
		t.Fatal(err)
	}
	blobData, err := os.ReadFile(blobPath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(blobData, manifestData) {
		t.Fatal("migrated manifest path and blob content differ")
	}

	legacyPath, err := PathForName(name)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(legacyPath); !os.IsNotExist(err) {
		t.Fatalf("legacy manifest still exists: %v", err)
	}

	migrated, err = MigrateManifestLinks()
	if err != nil {
		t.Fatal(err)
	}
	if migrated != 0 {
		t.Fatalf("migrated on second run = %d, want 0", migrated)
	}

	if _, err := MigrateManifestLinks(); err != nil {
		t.Fatal(err)
	}
	manifestDataAfter, err := os.ReadFile(manifestPath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(manifestDataAfter, manifestData) {
		t.Fatal("second migration changed manifest content")
	}
}

func TestRemoveNamedRemovesUnreferencedManifestBlob(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	name := model.ParseName("example")
	if err := WriteManifest(name, Layer{}, nil); err != nil {
		t.Fatal(err)
	}

	m, err := ParseNamedManifest(name)
	if err != nil {
		t.Fatal(err)
	}
	blobPath, err := BlobsPath(m.BlobDigest())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(blobPath); err != nil {
		t.Fatal(err)
	}

	if _, err := RemoveNamed(name); err != nil {
		t.Fatal(err)
	}

	if _, err := os.Stat(blobPath); !os.IsNotExist(err) {
		t.Fatalf("manifest blob still exists: %v", err)
	}
}

func TestRemoveNamedTracksManifestListChildBlobs(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	ggmlConfigDigest := writeManifestBlobForTest(t, []byte("ggml config"))
	ggmlLayerDigest := writeManifestBlobForTest(t, []byte("ggml layer"))
	ggml := createManifestForTest(ggmlConfigDigest, ggmlLayerDigest, RunnerGGML)
	ggmlData, err := json.Marshal(ggml)
	if err != nil {
		t.Fatal(err)
	}
	writeManifestBlobForTest(t, ggmlData)

	llamacppConfigDigest := writeManifestBlobForTest(t, []byte("llamacpp config"))
	llamacppLayerDigest := writeManifestBlobForTest(t, []byte("llamacpp layer"))
	llamacpp := createManifestForTest(llamacppConfigDigest, llamacppLayerDigest, RunnerLlamaCPP)
	llamacppData, err := json.Marshal(llamacpp)
	if err != nil {
		t.Fatal(err)
	}
	writeManifestBlobForTest(t, llamacppData)

	parentData := createManifestListData(t, ggml, llamacpp)

	nameA := model.ParseName("example-a")
	nameB := model.ParseName("example-b")
	if err := WriteManifestData(nameA, parentData); err != nil {
		t.Fatal(err)
	}
	if err := WriteManifestData(nameB, parentData); err != nil {
		t.Fatal(err)
	}

	parentSum := sha256.Sum256(parentData)
	parentPath, err := BlobsPath(fmt.Sprintf("sha256:%x", parentSum))
	if err != nil {
		t.Fatal(err)
	}
	referencedBlobs, err := ReferencedBlobDigestsForName(nameA)
	if err != nil {
		t.Fatal(err)
	}

	if _, err := RemoveNamed(nameA); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(parentPath); err != nil {
		t.Fatalf("parent list blob was removed while another model uses it: %v", err)
	}
	for _, digest := range referencedBlobs {
		blob, err := BlobsPath(digest)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := os.Stat(blob); err != nil {
			t.Fatalf("referenced blob %s was removed while another model uses it: %v", digest, err)
		}
	}

	if _, err := RemoveNamed(nameB); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(parentPath); !os.IsNotExist(err) {
		t.Fatalf("parent list blob still exists after final remove: %v", err)
	}
	for _, digest := range referencedBlobs {
		blob, err := BlobsPath(digest)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := os.Stat(blob); !os.IsNotExist(err) {
			t.Fatalf("referenced blob %s still exists after final remove: %v", digest, err)
		}
	}
}

func TestRemoveNamedDigestRemovesManifestListChild(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	ggmlConfigDigest := writeManifestBlobForTest(t, []byte("ggml config"))
	ggmlLayerDigest := writeManifestBlobForTest(t, []byte("ggml layer"))
	ggml := createManifestForTest(ggmlConfigDigest, ggmlLayerDigest, RunnerGGML)
	ggmlData, err := json.Marshal(ggml)
	if err != nil {
		t.Fatal(err)
	}
	ggmlDigest := writeManifestBlobForTest(t, ggmlData)

	llamacppConfigDigest := writeManifestBlobForTest(t, []byte("llamacpp config"))
	llamacppLayerDigest := writeManifestBlobForTest(t, []byte("llamacpp layer"))
	llamacpp := createManifestForTest(llamacppConfigDigest, llamacppLayerDigest, RunnerLlamaCPP)
	llamacppData, err := json.Marshal(llamacpp)
	if err != nil {
		t.Fatal(err)
	}
	llamacppDigest := writeManifestBlobForTest(t, llamacppData)

	ggmlRef, err := NewManifestReference(ggmlDigest, RunnerGGML, FormatGGUF)
	if err != nil {
		t.Fatal(err)
	}
	llamacppRef, err := NewManifestReference(llamacppDigest, RunnerLlamaCPP, FormatGGUF)
	if err != nil {
		t.Fatal(err)
	}

	name := model.ParseName("example")
	if err := WriteManifestData(name, createManifestListData(t, ggmlRef, llamacppRef)); err != nil {
		t.Fatal(err)
	}

	digestName := model.ParseName(strings.Replace(llamacppDigest, ":", "-", 1))
	if _, err := RemoveNamed(digestName); err != nil {
		t.Fatal(err)
	}

	data, err := ReadManifestData(name)
	if err != nil {
		t.Fatal(err)
	}
	var parent Manifest
	if err := json.Unmarshal(data, &parent); err != nil {
		t.Fatal(err)
	}
	if len(parent.Manifests) != 1 {
		t.Fatalf("manifest child count = %d, want 1", len(parent.Manifests))
	}
	if parent.Manifests[0].Runner != RunnerGGML {
		t.Fatalf("remaining runner = %q, want %q", parent.Manifests[0].Runner, RunnerGGML)
	}

	childPath, err := BlobsPath(llamacppDigest)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(childPath); !os.IsNotExist(err) {
		t.Fatalf("removed child manifest blob still exists: %v", err)
	}
}

func TestParseNamedManifestRejectsUnsafeSymlinks(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	name := model.ParseName("example")
	manifestPath, err := PathForName(name)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(manifestPath), 0o755); err != nil {
		t.Fatal(err)
	}

	t.Run("non blob basename", func(t *testing.T) {
		target := filepath.Join(t.TempDir(), "not-a-blob")
		if err := os.WriteFile(target, []byte(`{"schemaVersion":2}`), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Remove(manifestPath); err != nil && !os.IsNotExist(err) {
			t.Fatal(err)
		}
		if err := os.Symlink(target, manifestPath); err != nil {
			t.Skipf("symlink unavailable: %v", err)
		}

		_, err := ParseNamedManifest(name)
		if err == nil || !strings.Contains(err.Error(), "not a sha256 blob") {
			t.Fatalf("err = %v, want not a sha256 blob", err)
		}
		if _, err := FindName(name); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("FindName error = %v, want os.ErrNotExist", err)
		}
	})

	t.Run("blob basename outside blob store", func(t *testing.T) {
		data := []byte(`{"schemaVersion":2,"mediaType":"application/vnd.docker.distribution.manifest.v2+json"}`)
		sum := sha256.Sum256(data)
		target := filepath.Join(t.TempDir(), fmt.Sprintf("sha256-%x", sum))
		if err := os.WriteFile(target, data, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Remove(manifestPath); err != nil && !os.IsNotExist(err) {
			t.Fatal(err)
		}
		if err := os.Symlink(target, manifestPath); err != nil {
			t.Skipf("symlink unavailable: %v", err)
		}

		_, err := ParseNamedManifest(name)
		if err == nil || !strings.Contains(err.Error(), "does not match blob") {
			t.Fatalf("err = %v, want does not match blob", err)
		}
		if _, err := FindName(name); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("FindName error = %v, want os.ErrNotExist", err)
		}
	})
}

func TestParseNamedManifestPrefersV2(t *testing.T) {
	models := t.TempDir()
	t.Setenv("OLLAMA_MODELS", models)

	name := model.ParseName("example")

	legacyPath, err := PathForName(name)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(legacyPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(legacyPath, []byte(`{"schemaVersion":2,"mediaType":"legacy"}`), 0o644); err != nil {
		t.Fatal(err)
	}

	if err := WriteManifestData(name, []byte(`{"schemaVersion":2,"mediaType":"v2"}`)); err != nil {
		t.Fatal(err)
	}

	m, err := ParseNamedManifest(name)
	if err != nil {
		t.Fatal(err)
	}
	if m.MediaType != "v2" {
		t.Fatalf("media type = %q, want %q", m.MediaType, "v2")
	}
}

func TestManifestsV2ShadowsLegacy(t *testing.T) {
	models := t.TempDir()
	t.Setenv("OLLAMA_MODELS", models)

	name := model.ParseName("example")
	createManifest(t, models, name.Filepath())
	if err := WriteManifestData(name, []byte(`{"schemaVersion":2,"mediaType":"v2"}`)); err != nil {
		t.Fatal(err)
	}

	ms, err := Manifests(true)
	if err != nil {
		t.Fatal(err)
	}

	if len(ms) != 1 {
		t.Fatalf("manifest count = %d, want 1", len(ms))
	}

	var m *Manifest
	for gotName, gotManifest := range ms {
		if gotName.EqualFold(model.ParseName("example")) {
			m = gotManifest
			break
		}
	}
	if m == nil {
		t.Fatalf("missing v2 manifest for %s", name)
	}
	if m.MediaType != "v2" {
		t.Fatalf("media type = %q, want %q", m.MediaType, "v2")
	}
}

func TestFindName(t *testing.T) {
	for _, tc := range []struct {
		name   string
		legacy string
		v2     string
		found  bool
	}{
		{name: "missing"},
		{name: "legacy", legacy: `{}`, found: true},
		{name: "v2", v2: `{}`, found: true},
		{name: "v2 shadows corrupt legacy", legacy: `{`, v2: `{}`, found: true},
		{name: "corrupt legacy", legacy: `{`},
		{name: "corrupt v2 shadows legacy", legacy: `{}`, v2: `{`},
		{
			name: "manifest list", found: true,
			v2: `{"mediaType":"application/vnd.ollama.manifest.list.v2+json","manifests":[{"runner":"llamacpp","config":{"digest":"sha256:abc"}}]}`,
		},
		{
			name: "manifest list with missing child",
			v2:   `{"mediaType":"application/vnd.ollama.manifest.list.v2+json","manifests":[{"runner":"llamacpp","digest":"sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}`,
		},
		{
			name: "unsupported runner",
			v2:   `{"mediaType":"application/vnd.ollama.manifest.list.v2+json","manifests":[{"runner":"unsupported","config":{"digest":"sha256:abc"}}]}`,
		},
		{
			name: "nested manifest list",
			v2:   `{"mediaType":"application/vnd.ollama.manifest.list.v2+json","manifests":[{"runner":"llamacpp","mediaType":"application/vnd.ollama.manifest.list.v2+json","manifests":[{"runner":"llamacpp"}]}]}`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			name := model.ParseName("MyOrg/MyModel:Q8")
			if tc.legacy != "" {
				if err := WriteLegacyManifestData(name, []byte(tc.legacy)); err != nil {
					t.Fatal(err)
				}
			}
			if tc.v2 != "" {
				digest := writeManifestBlobForTest(t, []byte(tc.v2))
				if err := linkManifest(name, digest); err != nil {
					t.Fatal(err)
				}
			}
			got, err := FindName(model.ParseName("myorg/mymodel:q8"))
			if tc.found {
				if err != nil || got.String() != name.String() {
					t.Fatalf("FindName = %v, %v; want %v, nil", got, err, name)
				}
			} else if !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("FindName error = %v, want os.ErrNotExist", err)
			}
		})
	}
}

func BenchmarkFindNamedManifest(b *testing.B) {
	for _, count := range []int{1, 128} {
		b.Run(fmt.Sprint(count), func(b *testing.B) {
			b.Setenv("OLLAMA_MODELS", b.TempDir())
			for i := range count {
				n := model.ParseName(fmt.Sprintf("Org-%02d/Model-%03d:Q8", i%8, i))
				if err := WriteManifestData(n, []byte(`{"runner":"llamacpp"}`)); err != nil {
					b.Fatal(err)
				}
			}
			query := model.ParseName("org-00/model-000:q8")
			b.ReportAllocs()
			for b.Loop() {
				if _, err := FindNamedManifestForRunner(query, RunnerLlamaCPP); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestFindNamedManifestStoredHostAndCase(t *testing.T) {
	for _, tc := range []struct{ root, host, query, logicalHost string }{
		{v2DirName, "ollama.com", "ollama.com", defaultPublicHost},
		{legacyDirName, "REGISTRY.OLLAMA.AI", "ollama.com", defaultPublicHost},
		{v2DirName, "MyHost.test%3a5000", "myhost.test:5000", "MyHost.test:5000"},
		{legacyDirName, "MyHost.test:5000", "myhost.test:5000", "MyHost.test:5000"},
	} {
		t.Run(tc.root+"/"+tc.host, func(t *testing.T) {
			name := model.ParseName(tc.logicalHost + "/MyOrg/MyModel:Q8")
			if tc.root == legacyDirName && !legacyManifestPathSupported(name) {
				t.Skip("this filesystem cannot store a raw host:port directory")
			}
			dir := t.TempDir()
			t.Setenv("OLLAMA_MODELS", dir)
			createManifestAtRoot(t, dir, tc.root, filepath.Join(tc.host, "MyOrg", "MyModel", "Q8"))
			query := model.ParseName(tc.query + "/myorg/mymodel:q8")
			got, err := FindName(query)
			if err != nil || got.String() != name.String() {
				t.Fatalf("FindName(%s) = %s, %v; want %s", query, got, err, name)
			}
			selected, err := FindNamedManifestForRunner(query, RunnerLlamaCPP)
			if err != nil || selected.Name().String() != name.String() {
				t.Fatalf("FindNamedManifestForRunner(%s) = %v, %v; want %s", query, selected, err, name)
			}
		})
	}
}

func TestFindNamedManifestForRunner(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("MyOrg/MyModel:Q8")
	ggml := createManifestForTest("sha256:"+strings.Repeat("a", 64), "sha256:"+strings.Repeat("b", 64), RunnerGGML)
	mlx := createManifestForTest("sha256:"+strings.Repeat("c", 64), "sha256:"+strings.Repeat("d", 64), RunnerMLX)
	mlx.Format = FormatSafetensors
	if err := WriteManifestData(name, createManifestListData(t, ggml, mlx)); err != nil {
		t.Fatal(err)
	}

	query := model.ParseName("myorg/mymodel:q8")
	selected, err := FindNamedManifestForRunner(query, RunnerMLX)
	if err != nil {
		t.Fatal(err)
	}
	if got := selected.Name(); got.String() != name.String() {
		t.Fatalf("stored name = %s, want %s", got, name)
	}
	if selected.Runner != RunnerMLX {
		t.Fatalf("selected runner = %q, want %q", selected.Runner, RunnerMLX)
	}
	if _, err := FindNamedManifestForRunner(query, RunnerLlamaCPP); !errors.Is(err, ErrNoCompatibleManifest) {
		t.Fatalf("unsupported runner error = %v, want ErrNoCompatibleManifest", err)
	}

	path, err := V2PathForName(name)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if _, err := FindNamedManifestForRunner(query, RunnerMLX); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("fresh lookup error = %v, want os.ErrNotExist", err)
	}
}

func TestNamedManifestSymlinkPointsToDigest(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("Link-Test")
	if err := WriteManifestData(name, []byte(`{"schemaVersion":2}`)); err != nil {
		t.Fatal(err)
	}
	selected, err := ParseNamedManifest(name)
	if err != nil {
		t.Fatal(err)
	}
	if !NamedManifestPointsToDigest(name, selected.Digest()) {
		t.Skip("v2 tag is a regular file on this platform or filesystem")
	}
	if MatchLoadedTag(name, selected.Digest()) != LinkedTag || VerifiedNamedCopy(name, selected.Digest()) {
		t.Fatal("a matching symlink must only be reported as a link")
	}
	if NamedManifestPointsToDigest(name, strings.Repeat("a", 64)) {
		t.Fatal("v2 tag matched an unrelated digest")
	}

	if err := WriteManifestData(name, []byte(`{"schemaVersion":2,"layers":[]}`)); err != nil {
		t.Fatal(err)
	}
	if NamedManifestPointsToDigest(name, selected.Digest()) {
		t.Fatal("repointed tag still matched the old digest")
	}
	if MatchLoadedTag(name, selected.Digest()) != NoTagMatch {
		t.Fatal("repointed tag matched the old loaded model")
	}
}

func TestNamedManifestCopyDoesNotUseSymlinkShortcut(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("Copy-Test")
	data := []byte(`{"schemaVersion":2}`)
	if err := WriteManifestData(name, data); err != nil {
		t.Fatal(err)
	}
	selected, err := ParseNamedManifest(name)
	if err != nil {
		t.Fatal(err)
	}

	path, err := V2PathForName(name)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatal(err)
	}
	if NamedManifestPointsToDigest(name, selected.Digest()) {
		t.Fatal("regular-file manifest used the symlink shortcut")
	}
	if MatchLoadedTag(name, selected.Digest()) != VerifiedCopy {
		t.Fatal("matching regular tag was not verified")
	}
	if MatchLoadedTag(name, strings.Repeat("a", 64)) != NoTagMatch {
		t.Fatal("copied manifest matched an unrelated digest")
	}
	if err := os.WriteFile(path, []byte("{"), 0o644); err != nil {
		t.Fatal(err)
	}
	if MatchLoadedTag(name, selected.Digest()) != NoTagMatch {
		t.Fatal("invalid replacement matched the loaded model")
	}
}

func TestManifestsCanceledEmptyStore(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if got, err := ManifestsContext(ctx, true); !errors.Is(err, context.Canceled) || got != nil {
		t.Fatalf("canceled enumeration returned %v, %v", got, err)
	}
}

func TestManifestsTagRemovedDuringListing(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "ollama.com", "library", "example")
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	paths := []string{filepath.Join(dir, "removed"), filepath.Join(dir, "latest")}
	if err := os.WriteFile(paths[1], []byte("{}"), 0644); err != nil {
		t.Fatal(err)
	}
	refs := make(map[model.Name]namedManifestRef)
	visit := func(n model.Name, ref namedManifestRef) error {
		refs[n] = ref
		return nil
	}
	if err := visitManifestMatches(root, paths, true, visit); err != nil || len(refs) != 1 {
		t.Fatalf("wanted only the surviving tag, got %v, %v", refs, err)
	}
	if err := visitManifestMatches(root, paths, false, visit); !os.IsNotExist(err) {
		t.Fatalf("strict scan must fail, got %v", err)
	}
}

func TestManifests(t *testing.T) {
	cases := map[string]struct {
		ps               []string
		wantValidCount   int
		wantInvalidCount int
	}{
		"empty": {},
		"single": {
			ps: []string{
				filepath.Join("host", "namespace", "model", "tag"),
			},
			wantValidCount: 1,
		},
		"multiple": {
			ps: []string{
				filepath.Join("registry.ollama.ai", "library", "llama3", "latest"),
				filepath.Join("registry.ollama.ai", "library", "llama3", "q4_0"),
				filepath.Join("registry.ollama.ai", "library", "llama3", "q4_1"),
				filepath.Join("registry.ollama.ai", "library", "llama3", "q8_0"),
				filepath.Join("registry.ollama.ai", "library", "llama3", "q5_0"),
				filepath.Join("registry.ollama.ai", "library", "llama3", "q5_1"),
				filepath.Join("registry.ollama.ai", "library", "llama3", "q2_K"),
				filepath.Join("registry.ollama.ai", "library", "llama3", "q3_K_S"),
				filepath.Join("registry.ollama.ai", "library", "llama3", "q3_K_M"),
				filepath.Join("registry.ollama.ai", "library", "llama3", "q3_K_L"),
				filepath.Join("registry.ollama.ai", "library", "llama3", "q4_K_S"),
				filepath.Join("registry.ollama.ai", "library", "llama3", "q4_K_M"),
				filepath.Join("registry.ollama.ai", "library", "llama3", "q5_K_S"),
				filepath.Join("registry.ollama.ai", "library", "llama3", "q5_K_M"),
				filepath.Join("registry.ollama.ai", "library", "llama3", "q6_K"),
			},
			wantValidCount: 15,
		},
		"hidden": {
			ps: []string{
				filepath.Join("host", "namespace", "model", "tag"),
				filepath.Join("host", "namespace", "model", ".hidden"),
			},
			wantValidCount:   1,
			wantInvalidCount: 1,
		},
		"subdir": {
			ps: []string{
				filepath.Join("host", "namespace", "model", "tag", "one"),
				filepath.Join("host", "namespace", "model", "tag", "another", "one"),
			},
			wantInvalidCount: 2,
		},
		"upper tag": {
			ps: []string{
				filepath.Join("host", "namespace", "model", "TAG"),
			},
			wantValidCount: 1,
		},
		"upper model": {
			ps: []string{
				filepath.Join("host", "namespace", "MODEL", "tag"),
			},
			wantValidCount: 1,
		},
		"upper namespace": {
			ps: []string{
				filepath.Join("host", "NAMESPACE", "model", "tag"),
			},
			wantValidCount: 1,
		},
		"upper host": {
			ps: []string{
				filepath.Join("HOST", "namespace", "model", "tag"),
			},
			wantValidCount: 1,
		},
	}

	for n, wants := range cases {
		t.Run(n, func(t *testing.T) {
			d := t.TempDir()
			t.Setenv("OLLAMA_MODELS", d)

			for _, p := range wants.ps {
				createManifest(t, d, p)
			}

			ms, err := Manifests(true)
			if err != nil {
				t.Fatal(err)
			}

			var ns []model.Name
			for k := range ms {
				ns = append(ns, k)
			}

			var gotValidCount, gotInvalidCount int
			for _, p := range wants.ps {
				n := model.ParseNameFromFilepath(p)
				if n.IsValid() {
					gotValidCount++
				} else {
					gotInvalidCount++
				}

				if !n.IsValid() && slices.Contains(ns, n) {
					t.Errorf("unexpected invalid name: %s", p)
				} else if n.IsValid() && !slices.Contains(ns, n) {
					t.Errorf("missing valid name: %s", p)
				}
			}

			if gotValidCount != wants.wantValidCount {
				t.Errorf("got valid count %d, want %d", gotValidCount, wants.wantValidCount)
			}

			if gotInvalidCount != wants.wantInvalidCount {
				t.Errorf("got invalid count %d, want %d", gotInvalidCount, wants.wantInvalidCount)
			}
		})
	}
}

func TestTensorLayers(t *testing.T) {
	m := &Manifest{Layers: []Layer{
		{MediaType: MediaTypeImageTensor, Size: 1000},
		{MediaType: MediaTypeImageJSON, Size: 500},
		{MediaType: MediaTypeImageTensor, Size: 2000},
	}}

	got := m.TensorLayers()
	if len(got) != 2 || got[0].Size != 1000 || got[1].Size != 2000 {
		t.Fatalf("TensorLayers() = %+v, want the two tensor layers", got)
	}
}

func TestReadConfig(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())

	layer, err := NewLayer(strings.NewReader(`{"model_type":"test"}`), MediaTypeImageJSON)
	if err != nil {
		t.Fatal(err)
	}
	layer.Name = "config.json"
	m := &Manifest{Layers: []Layer{layer}}

	var cfg struct {
		ModelType string `json:"model_type"`
	}
	if err := m.ReadConfigJSON("config.json", &cfg); err != nil {
		t.Fatal(err)
	}
	if cfg.ModelType != "test" {
		t.Fatalf("model_type = %q, want %q", cfg.ModelType, "test")
	}
	if _, err := m.ReadConfig("missing.json"); err == nil {
		t.Fatal("ReadConfig(missing.json) returned nil error")
	}
}

func TestManifestDigestLookupRejectsSubstitutedContent(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	digest := writeManifestBlobForTest(t, []byte(`{"schemaVersion":2,"layers":[]}`))
	path, err := BlobsPath(digest)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(`{"schemaVersion":2,"layers":[],"runner":"other"}`), 0600); err != nil {
		t.Fatal(err)
	}
	for _, ref := range []string{strings.Replace(digest, ":", "-", 1), digest[7:23]} {
		if _, err := ReadManifestData(model.ParseName(ref)); err == nil || !strings.Contains(err.Error(), "digest mismatch") {
			t.Errorf("substituted %s: %v", ref, err)
		}
	}
}

func BenchmarkResolveRegularNamedManifest(b *testing.B) {
	b.Setenv("OLLAMA_MODELS", b.TempDir())
	n := model.ParseName("fixture/regular:latest")
	path, err := V2PathForName(n)
	if err != nil {
		b.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		b.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("{}"), 0o600); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if got, err := ResolvePathForName(n); err != nil || got != path {
			b.Fatalf("resolved %q: %v", got, err)
		}
	}
}

func TestRegularManifestRootAndIdentity(t *testing.T) {
	root := t.TempDir()
	inside, outside := filepath.Join(root, "tag"), filepath.Join(t.TempDir(), "tag")
	for _, path := range []string{inside, outside} {
		if err := os.WriteFile(path, []byte("{}"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	if f, _, err := OpenVerifiedManifest(outside, root); err == nil {
		f.Close()
		t.Fatal("accepted a regular file outside the store")
	}
	fi, err := os.Lstat(inside)
	if err != nil {
		t.Fatal(err)
	}
	other, err := os.Open(outside)
	if err != nil {
		t.Fatal(err)
	}
	defer other.Close()
	if checkRegularManifest(other, fi) == nil {
		t.Fatal("accepted a different file with equal contents")
	}
	if err := os.Truncate(inside, MaxMetadataBytes+1); err != nil {
		t.Fatal(err)
	}
	if f, _, err := OpenVerifiedManifest(inside, root); !errors.Is(err, ErrMetadataTooLarge) {
		if f != nil {
			f.Close()
		}
		t.Fatalf("expected oversized metadata error, got %v", err)
	}
}

func TestBoundedMetadataRead(t *testing.T) {
	for _, tc := range []struct {
		size  int64
		input string
		read  int
		ok    bool
	}{{4, "abcd", 4, true}, {3, "abcde!", 5, false}, {-1, "abcdef", 5, false}, {5, "abcde", 0, false}} {
		r := strings.NewReader(tc.input)
		got, err := readMetadataLimit(r, tc.size, 4)
		if tc.ok && (err != nil || string(got) != tc.input) || !tc.ok && (!errors.Is(err, ErrMetadataTooLarge) || got != nil) || len(tc.input)-r.Len() != tc.read {
			t.Errorf("size %d read %d data %q err %v", tc.size, len(tc.input)-r.Len(), got, err)
		}
	}
}
