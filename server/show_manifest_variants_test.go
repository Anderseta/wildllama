package server

import (
	"encoding/json"
	"net/http"
	"os"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
	"github.com/stretchr/testify/require"
)

func TestLocalOnlyShowExcludesRemoteVariants(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	writeShowManifestVariant(t, "remote-stub", manifest.RunnerGGML, manifest.FormatGGUF,
		model.ConfigV2{ModelFormat: manifest.FormatGGUF, RemoteHost: "https://example.invalid", RemoteModel: "other"},
		map[string]any{"general.architecture": "test"})
	s := &Server{}
	for _, all := range []bool{false, true} {
		w := createRequest(t, s.ShowHandler, api.ShowRequest{Model: "remote-stub:local", AllManifests: all})
		require.Equal(t, http.StatusNotFound, w.Code, w.Body.String())
	}
	writeShowManifestVariant(t, "installed", manifest.RunnerLlamaCPP, manifest.FormatGGUF,
		model.ConfigV2{ModelFormat: manifest.FormatGGUF}, map[string]any{"general.architecture": "test"})
	writeManifestListFixture(t, "mixed",
		manifestListFixtureChild{"remote-stub", manifest.RunnerGGML, manifest.FormatGGUF},
		manifestListFixtureChild{"installed", manifest.RunnerLlamaCPP, manifest.FormatGGUF},
	)
	t.Setenv("OLLAMA_NO_CLOUD", "1")
	w := createRequest(t, s.ShowHandler, api.ShowRequest{Model: "mixed:local", AllManifests: true})
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	var got api.ShowManifestsResponse
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &got))
	require.Len(t, got.Manifests, 1)
	require.Equal(t, manifest.RunnerLlamaCPP, got.Manifests[0].Runner)
	require.Empty(t, got.Manifests[0].Manifests)
}

func TestShowCacheRefreshesWhenListChildrenChange(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	for _, runner := range []string{manifest.RunnerGGML, manifest.RunnerLlamaCPP} {
		writeShowManifestVariant(t, runner, runner, manifest.FormatGGUF, model.ConfigV2{
			ModelFormat: manifest.FormatGGUF, ModelFamily: "test", ModelType: runner,
		}, map[string]any{"general.architecture": "test"})
	}
	children := writeManifestListFixture(t, "variants",
		manifestListFixtureChild{"ggml", manifest.RunnerGGML, manifest.FormatGGUF},
		manifestListFixtureChild{"llamacpp", manifest.RunnerLlamaCPP, manifest.FormatGGUF},
	)
	preferred, err := manifest.BlobsPath(children[1].BlobDigest())
	require.NoError(t, err)
	require.NoError(t, os.Rename(preferred, preferred+".pending"))
	cache := newModelShowCache()
	check := func(runner, expected string, count int) {
		t.Helper()
		response, err := cache.GetLocal(api.ShowRequest{Model: "variants", Runner: runner})
		require.NoError(t, err)
		require.Equal(t, expected, response.Details.ParameterSize)
		require.Len(t, response.Manifests, count)
	}
	check("", manifest.RunnerGGML, 0)
	check(manifest.RunnerGGML, manifest.RunnerGGML, 0)
	s := &Server{sched: &Scheduler{loaded: make(map[string]*runnerRef)}}
	fallback, err := s.getExistingModelForRunner("variants", "")
	require.NoError(t, err)
	require.Equal(t, children[0].Digest(), fallback.ManifestDigest)
	s.sched.loaded["fallback"] = withModel(&runnerRef{}, fallback)
	require.NoError(t, os.Rename(preferred+".pending", preferred))
	check("", manifest.RunnerLlamaCPP, 2)
	check(manifest.RunnerGGML, manifest.RunnerGGML, 2)
	current, err := s.getExistingModelForRunner("variants", "")
	require.NoError(t, err)
	require.Equal(t, children[1].Digest(), current.ManifestDigest, "loaded runner masked newly available variant")
	s.sched.loaded = map[string]*runnerRef{"preferred": withModel(&runnerRef{}, current)}
	again, err := s.getExistingModelForRunner("variants", "")
	require.NoError(t, err)
	require.Equal(t, current.ManifestDigest, again.ManifestDigest)
	if manifest.NamedManifestPointsToDigest(model.ParseName(current.Name), current.Digest) {
		require.Same(t, current, again, "stable linked variant should reuse the loaded model")
	} else {
		require.NotSame(t, current, again, "regular manifests require fresh validation")
	}
	require.NoError(t, os.Rename(preferred, preferred+".pending"))
	check("", manifest.RunnerGGML, 0)
	check(manifest.RunnerGGML, manifest.RunnerGGML, 0)
	current, err = s.getExistingModelForRunner("variants", "")
	require.NoError(t, err)
	require.Equal(t, children[0].Digest(), current.ManifestDigest)
	_, err = s.getExistingModelForRunner("variants", manifest.RunnerLlamaCPP)
	require.ErrorIs(t, err, manifest.ErrNoCompatibleManifest)
}

func TestShowSharedChildUsesSelectedRunner(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	writeShowManifestVariant(t, "base", manifest.RunnerGGML, manifest.FormatGGUF, model.ConfigV2{
		ModelFormat: manifest.FormatGGUF, ModelFamily: "test",
	}, map[string]any{"general.architecture": "test"})
	child, err := manifest.ParseNamedManifest(model.ParseName("base"))
	require.NoError(t, err)
	var refs []manifest.Manifest
	runners := []string{manifest.RunnerGGML, manifest.RunnerLlamaCPP}
	for _, runner := range runners {
		ref, err := manifest.NewManifestReference(child.BlobDigest(), runner, manifest.FormatGGUF)
		require.NoError(t, err)
		refs = append(refs, ref)
	}
	_, err = manifest.WriteManifestList(model.ParseName("variants"), refs)
	require.NoError(t, err)

	loaded, err := loadExistingModelForRunner("variants", manifest.RunnerLlamaCPP)
	require.NoError(t, err)
	require.Equal(t, manifest.RunnerLlamaCPP, loaded.Runner)

	response, err := GetAllManifestsInfo(api.ShowRequest{Model: "variants", AllManifests: true, SpeculativeInfo: true})
	require.NoError(t, err)
	require.Len(t, response.Manifests, 2)
	for i, variant := range response.Manifests {
		require.Equal(t, runners[i], variant.Runner)
		require.Equal(t, runners[i], variant.Details.Runner)
		require.NotNil(t, variant.SpeculativeInfo)
		require.Equal(t, []string{child.Layers[0].Digest}, variant.SpeculativeInfo.TargetDigests)
		require.Len(t, variant.Manifests, 2)
		for j, summary := range variant.Manifests {
			require.Equal(t, runners[j], summary.Runner)
			require.Equal(t, i == j, summary.Selected)
		}
	}
}

func TestShowSameRunnerVariants(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	for _, name := range []string{"first", "second"} {
		writeShowManifestVariant(t, name, manifest.RunnerGGML, manifest.FormatGGUF, model.ConfigV2{
			ModelFormat: manifest.FormatGGUF, ModelFamily: "test", ModelType: name,
		}, map[string]any{"general.architecture": "test"})
	}
	children := writeManifestListFixture(t, "variants",
		manifestListFixtureChild{"first", manifest.RunnerGGML, manifest.FormatGGUF},
		manifestListFixtureChild{"second", manifest.RunnerGGML, manifest.FormatGGUF},
	)
	response, err := GetAllManifestsInfo(api.ShowRequest{Model: "variants", AllManifests: true})
	require.NoError(t, err)
	require.Len(t, response.Manifests, 2)
	for i, variant := range response.Manifests {
		require.Equal(t, children[i].Name().Model, variant.Details.ParameterSize)
		require.Len(t, variant.Manifests, 2)
		require.Equal(t, children[i].BlobDigest(), variant.Manifests[i].Digest)
		require.True(t, variant.Manifests[i].Selected)
		require.False(t, variant.Manifests[1-i].Selected)
	}
}
