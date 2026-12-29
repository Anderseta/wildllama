package server

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/version"
	"github.com/stretchr/testify/require"
)

func TestPullRejectsUnconfirmedManifestBeforeReplacingLocalModel(t *testing.T) {
	body := fmt.Sprintf(`{"schemaVersion":2,"config":{"digest":"sha256:%x","size":2}}`, sha256.Sum256([]byte("{}")))
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256([]byte(body)))
	for _, test := range []struct {
		name    string
		status  int
		payload string
		header  string
	}{
		{"partial", 206, body, ""},
		{"partial with 200", 200, body, "range"},
		{"conflicting receipt", 200, body, "digest"},
		{"error as JSON", 200, `{"error":"unavailable"}`, ""},
		{"empty document", 200, "null", ""},
		{"invalid config digest", 200, `{"config":{"digest":"sha256:abc"}}`, ""},
		{"invalid layer digest", 200, `{"layers":[{"digest":"sha256:def"}]}`, ""},
		{"negative size", 200, fmt.Sprintf(`{"layers":[{"size":-1,"digest":%q}]}`, digest), ""},
		{"total overflow", 200, fmt.Sprintf(`{"layers":[{"size":9223372036854775807,"digest":%q},{"size":1,"digest":%q}]}`, digest, digest), ""},
		{"reference without list", 200, fmt.Sprintf(`{"schemaVersion":2,"digest":%q}`, digest), ""},
		{"hidden children", 200, `{"schemaVersion":2,"manifests":[{}]}`, ""},
	} {
		t.Run(test.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			reg := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch test.header {
				case "range":
					w.Header().Set("Content-Range", "bytes 0-30/64")
				case "digest":
					w.Header().Add("Docker-Content-Digest", digest)
					w.Header().Add("Docker-Content-Digest", "sha256:"+strings.Repeat("0", 64))
				}
				w.WriteHeader(test.status)
				fmt.Fprint(w, test.payload)
			}))
			defer reg.Close()
			n := model.ParseName(strings.TrimPrefix(reg.URL, "http://") + "/library/retrieval:latest")
			old := []byte(`{"schemaVersion":2,"runner":"ggml","layers":[]}`)
			require.NoError(t, manifest.WriteManifestData(n.LocalName(), old))
			_, err := manifest.NewLayer(strings.NewReader("{}"), manifest.MediaTypeImageConfig)
			require.NoError(t, err)
			err = PullModel(t.Context(), n.String(), "", &registryOptions{Insecure: true}, func(api.ProgressResponse) {})
			require.Error(t, err)
			got, err := manifest.ReadManifestData(n.LocalName())
			require.NoError(t, err)
			require.Equal(t, old, got)
		})
	}
}

func TestPullLegacyConfigStillChecksRequiredVersion(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	prev := version.Version
	t.Cleanup(func() { version.Version = prev })
	version.Version = "0.40.0"
	body := []byte(`{"requires":"99.0.0"}`)
	config := manifest.Layer{Digest: fmt.Sprintf("sha256:%x", sha256.Sum256(body)), Size: int64(len(body)), MediaType: manifest.MediaTypeImageConfig}
	var legacy atomic.Bool
	reg := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.UserAgent(), "ollama-transfer/") {
			// Force the fast transfer to return an invalid-range error
			// without a retry. The legacy downloader can fetch this layer.
			w.Header().Set("Content-Range", "bytes 0-1/2")
			w.Write([]byte("{}"))
			return
		}
		legacy.Store(true)
		w.Header().Set("Content-Length", strconv.Itoa(len(body)))
		w.Write(body)
	}))
	defer reg.Close()
	err := checkModelRequires(t.Context(), sharedDownloadOptions(reg.URL).n, &manifest.Manifest{Config: config}, &registryOptions{Insecure: true})
	require.ErrorContains(t, err, "requires ollama version")
	require.True(t, legacy.Load())
}

func TestPullRejectsNullConfiguration(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	config, err := manifest.NewLayer(strings.NewReader("null"), manifest.MediaTypeImageConfig)
	require.NoError(t, err)
	err = checkModelRequires(t.Context(), model.ParseName("no-config"), &manifest.Manifest{Config: config}, &registryOptions{})
	require.ErrorContains(t, err, "configuration must be a JSON object")
}

func TestPullLimitsActualMetadataAndPreservesOversizedBlob(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	digest := "sha256:" + strings.Repeat("b", 64)
	path, err := manifest.BlobsPath(digest)
	require.NoError(t, err)
	f, err := os.Create(path)
	require.NoError(t, err)
	require.NoError(t, f.Truncate(manifest.MaxMetadataBytes+1))
	require.NoError(t, f.Close())
	require.NoError(t, markBlobVerificationPending(digest))
	data, err := readVerifiedPullMetadata(t.Context(), digest, os.Remove)
	require.ErrorIs(t, err, manifest.ErrMetadataTooLarge)
	require.Nil(t, data)
	require.FileExists(t, path)
	pending, err := blobVerificationPending(digest)
	require.NoError(t, err)
	require.True(t, pending)
}

func TestPullValidatesSelectedChildBeforePublication(t *testing.T) {
	for _, mode := range []string{"inline", "inline unsupported schema", "missing at commit", "runner mismatch", "format mismatch", "partial HEAD", "wrong HEAD digest", "success"} {
		t.Run(mode, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			layer, err := manifest.NewLayer(strings.NewReader("{}"), manifest.MediaTypeImageConfig)
			require.NoError(t, err)
			child := manifest.Manifest{SchemaVersion: 2, MediaType: manifest.MediaTypeManifest, Config: layer, Runner: manifest.RunnerLlamaCPP, Format: manifest.FormatGGUF}
			if mode == "inline unsupported schema" {
				child.SchemaVersion = 3
			}
			if mode == "runner mismatch" {
				child.Runner = manifest.RunnerGGML
			}
			if mode == "format mismatch" {
				child.Format = manifest.FormatSafetensors
			}
			data, err := json.Marshal(child)
			require.NoError(t, err)
			digest := fmt.Sprintf("sha256:%x", sha256.Sum256(data))
			ref, err := manifest.NewManifestReference(digest, manifest.RunnerLlamaCPP, manifest.FormatGGUF)
			require.NoError(t, err)
			if strings.HasPrefix(mode, "inline") {
				ref = child
			}
			parent, err := json.Marshal(manifest.Manifest{SchemaVersion: 2, MediaType: manifest.MediaTypeManifestList, Manifests: []manifest.Manifest{ref}})
			require.NoError(t, err)
			reg := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if strings.Contains(r.URL.Path, "/manifests/") {
					w.Header().Set("Docker-Content-Digest", fmt.Sprintf("sha256:%x", sha256.Sum256(parent)))
					w.Write(parent)
					return
				}
				if strings.HasPrefix(mode, "inline") || !strings.HasSuffix(r.URL.Path, "/"+digest) {
					http.NotFound(w, r)
					return
				}
				w.Header().Set("Content-Length", strconv.Itoa(len(data)))
				if r.Method == http.MethodHead {
					if mode == "partial HEAD" {
						w.WriteHeader(206)
					}
					if mode == "wrong HEAD digest" {
						w.Header().Set("Docker-Content-Digest", layer.Digest)
					}
					return
				}
				w.Write(data)
			}))
			defer reg.Close()
			n := model.ParseName(strings.TrimPrefix(reg.URL, "http://") + "/library/selected:latest")
			path, err := manifest.BlobsPath(digest)
			require.NoError(t, err)
			var pin bool
			err = PullModel(t.Context(), n.String(), manifest.RunnerLlamaCPP, &registryOptions{Insecure: true}, func(p api.ProgressResponse) {
				if p.Status != "writing manifest" {
					return
				}
				pins, e := manifest.DownloadPinnedBlobs()
				require.NoError(t, e)
				_, pin = pins[digest]
				if mode == "missing at commit" {
					require.NoError(t, os.Remove(path))
				}
			})
			if mode == "success" || mode == "inline" {
				require.NoError(t, err)
				require.True(t, pin, "selected child must stay pinned through publication")
				m, err := manifest.ParseNamedManifestForRunner(n.LocalName(), manifest.RunnerLlamaCPP)
				require.NoError(t, err)
				require.Equal(t, layer.Digest, m.Config.Digest)
				pins, err := manifest.DownloadPinnedBlobs()
				require.NoError(t, err)
				require.Empty(t, pins)
			} else {
				require.Error(t, err)
				_, err = manifest.ReadManifestData(n.LocalName())
				require.ErrorIs(t, err, os.ErrNotExist)
			}
		})
	}
}
