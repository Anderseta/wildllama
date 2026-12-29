package server

import (
	"os"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
	"github.com/stretchr/testify/require"
)

func TestCreateManifestListRejectsRetiredWeights(t *testing.T) {
	target, origin := testDownloadedBase(t)
	initial, err := manifest.ReadManifestData(target)
	require.NoError(t, err)
	writeManifestListVariant(t, "first", "gguf")
	child, err := manifest.ParseNamedManifest(model.ParseName("first"))
	require.NoError(t, err)
	path, err := manifest.BlobsPath(child.Layers[0].Digest)
	require.NoError(t, err)
	err = createManifestList(t.Context(), api.CreateRequest{List: []string{"first"}}, target, func(p api.ProgressResponse) {
		if p.Status == "writing manifest list" {
			require.NoError(t, os.Remove(path))
		}
	})
	require.ErrorIs(t, err, os.ErrNotExist)
	current, err := manifest.ReadManifestData(target)
	require.NoError(t, err)
	require.Equal(t, initial, current)
	require.Equal(t, origin, manifest.ReadModelOrigin(target))
}

func TestCreateRechecksLayersAtPublication(t *testing.T) {
	dest, original := testDownloadedBase(t)
	before, err := manifest.ReadManifestData(dest)
	require.NoError(t, err)
	_, digest := createBinFile(t, map[string]any{"general.name": "new"}, nil)
	newLayers, err := convertModelFromFiles(t.Context(), map[string]string{"different.gguf": digest}, func(api.ProgressResponse) {})
	require.NoError(t, err)
	path, err := manifest.BlobsPath(digest)
	require.NoError(t, err)
	err = createModel(t.Context(), api.CreateRequest{}, dest, newLayers, &model.ConfigV2{}, func(p api.ProgressResponse) {
		if p.Status == "writing manifest" {
			require.NoError(t, os.Remove(path))
		}
	})
	require.Error(t, err)
	after, err := manifest.ReadManifestData(dest)
	require.NoError(t, err)
	require.Equal(t, before, after)
	require.Equal(t, original, manifest.ReadModelOrigin(dest))
}
