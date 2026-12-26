package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/create"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
	"github.com/stretchr/testify/require"
)

func TestProfileLayerRoundTripKeepsEffectiveParameters(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	first, err := manifest.NewLayer(strings.NewReader(`{"top_p":0.8,"num_ctx":2048,"top_k":40}`), manifest.MediaTypeImageParams)
	require.NoError(t, err)
	last, err := manifest.NewLayer(strings.NewReader(`{"top_p":0.4,"temperature":0.6}`), manifest.MediaTypeImageParams)
	require.NoError(t, err)
	mf := &manifest.Manifest{Layers: []manifest.Layer{first, last}}
	name := model.ParseName("profile")
	before, err := modelFromManifest(name, mf)
	require.NoError(t, err)
	require.Equal(t, 0.4, before.Options["top_p"])
	mf.Layers, err = create.ApplyModelfileLayers(mf.Layers, create.ModelfileLayerOptions{Parameters: map[string]any{"num_ctx": 4096}})
	require.NoError(t, err)
	after, err := modelFromManifest(name, mf)
	require.NoError(t, err)
	before.Options["num_ctx"] = float64(4096)
	require.Equal(t, before.Options, after.Options)
}

func TestProfileLayersRejectIncompleteMetadata(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	for _, tc := range []struct{ kind, data string }{
		{manifest.MediaTypeImageParams, `{} {}`},
		{manifest.MediaTypeImageParams, `null`},
		{manifest.MediaTypeImageMessages, `[{"role":"assistant","content":"ok"}] truncated`},
	} {
		layer, err := manifest.NewLayer(strings.NewReader(tc.data), tc.kind)
		require.NoError(t, err)
		mf := &manifest.Manifest{Layers: []manifest.Layer{layer}}
		_, err = modelFromManifest(model.ParseName("profile"), mf)
		require.Error(t, err, tc.data)
	}
}

func TestProfileShowOptionsConsistent(t *testing.T) {
	setTestHome(t, t.TempDir())
	name := "show-profile"
	createShowCacheModel(t, name, nil)
	req := api.ShowRequest{Model: name, Options: map[string]any{"num_ctx": float64(8192)}}
	got, err := GetModelInfo(req)
	require.NoError(t, err)
	require.Equal(t, float64(8192), got.ModelOptions["num_ctx"])
	require.Contains(t, got.Parameters, "8192")
	require.Contains(t, got.Modelfile, "PARAMETER num_ctx 8192")
	stored, err := GetModelInfo(api.ShowRequest{Model: name})
	require.NoError(t, err)
	require.NotContains(t, stored.ModelOptions, "num_ctx")
}
