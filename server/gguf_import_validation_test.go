package server

import (
	"bytes"
	"context"
	"encoding/binary"
	"net/http"
	"os"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/stretchr/testify/require"
)

func TestGGUFCreateIdentifiesInvalidPart(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	var s Server
	part := createSplitGGUFShard(t, 0, 2, 2, "blk.0.weight")
	const bad = "model-00002-of-00002.gguf"
	for _, tc := range []struct {
		name string
		data []byte
	}{
		{"missing", nil},
		{"short header", []byte("GGUF\x03")},
		{"missing key", ggufBytes(1, nil)},
		{"oversized key", ggufBytes(1, binary.LittleEndian.AppendUint64(nil, 1<<40))},
		{"oversized count", ggufBytes(^uint64(0), nil)},
		{"invalid magic", []byte("not a GGUF")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			digest := "sha256:" + strings.Repeat("a", 64)
			if tc.data != nil {
				layer, err := manifest.NewLayer(bytes.NewReader(tc.data), manifest.MediaTypeImageModel)
				require.NoError(t, err)
				digest = layer.Digest
			}
			response := createRequest(t, s.CreateHandler, api.CreateRequest{
				Model:  "invalid-gguf-part",
				Files:  map[string]string{"model-00001-of-00002.gguf": part, bad: digest},
				Stream: &stream,
			})
			require.Equal(t, http.StatusBadRequest, response.Code, response.Body.String())
			require.Contains(t, response.Body.String(), bad)
		})
	}
}

func TestGGUFCreateRetainsStorageError(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	var s Server
	digest := "sha256:" + strings.Repeat("b", 64)
	path, err := manifest.BlobsPath(digest)
	require.NoError(t, err)
	require.NoError(t, os.MkdirAll(path, 0700))
	response := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model: "unreadable-gguf", Files: map[string]string{"model.gguf": digest}, Stream: &stream,
	})
	require.Equal(t, http.StatusInternalServerError, response.Code, response.Body.String())
	require.Contains(t, response.Body.String(), "model.gguf")

	_, base := createBinFile(t, nil, nil)
	response = createRequest(t, s.CreateHandler, api.CreateRequest{
		Model:      "unreadable-draft",
		Files:      map[string]string{"base.gguf": base},
		DraftFiles: map[string]string{"draft.gguf": digest},
		Stream:     &stream,
	})
	require.Equal(t, http.StatusInternalServerError, response.Code, response.Body.String())
	require.Contains(t, response.Body.String(), "draft.gguf")
}

func TestGGUFCreateInvalidDraft(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	var s Server
	_, base := createBinFile(t, nil, nil)
	for _, name := range []string{"missing.gguf", "missing.bin"} {
		response := createRequest(t, s.CreateHandler, api.CreateRequest{
			Model:      "missing-draft",
			Files:      map[string]string{"base.gguf": base},
			DraftFiles: map[string]string{name: "sha256:" + strings.Repeat("b", 64)},
			Stream:     &stream,
		})
		require.Equal(t, http.StatusBadRequest, response.Code, response.Body.String())
		require.Contains(t, response.Body.String(), name)
	}
}

func TestGGUFCreateTruncatedUppercase(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	var s Server
	layer, err := manifest.NewLayer(strings.NewReader("GG"), manifest.MediaTypeImageModel)
	require.NoError(t, err)
	response := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model: "truncated-gguf", Files: map[string]string{"file.GGUF": layer.Digest}, Stream: &stream,
	})
	require.Equal(t, http.StatusBadRequest, response.Code, response.Body.String())
	require.Contains(t, response.Body.String(), "file.GGUF")
}

func TestGGUFCreateCancellationAtProgress(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, valid := createBinFile(t, nil, nil)
	missing := "sha256:" + strings.Repeat("a", 64)
	for _, tc := range []struct {
		name, file, digest string
		preCanceled        bool
	}{
		{"before detection", "test.bin", missing, true},
		{"before opening missing blob", "test.gguf", missing, false},
		{"last valid file", "test.gguf", valid, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			if tc.preCanceled {
				cancel()
			}
			var progress []string
			layers, err := convertModelFromFiles(ctx, map[string]string{tc.file: tc.digest}, func(p api.ProgressResponse) {
				progress = append(progress, p.Status)
				cancel()
			})
			require.ErrorIs(t, err, context.Canceled)
			require.Empty(t, layers)
			if tc.preCanceled {
				require.Empty(t, progress)
			} else {
				require.Equal(t, []string{"parsing GGUF"}, progress)
			}
		})
	}
}
