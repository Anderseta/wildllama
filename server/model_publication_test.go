package server

import (
	"net/http"
	"os"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
	"github.com/stretchr/testify/require"
)

func testDownloadedBase(t *testing.T) (model.Name, manifest.ModelOriginRecord) {
	t.Helper()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	n := model.ParseName("owner/fixture:q4")
	_, digest := createBinFile(t, nil, nil)
	s := &Server{}
	w := createRequest(t, s.CreateHandler, api.CreateRequest{Model: n.DisplayShortest(), Files: map[string]string{"base.gguf": digest}, Stream: &stream})
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	none := "none"
	origin := manifest.ModelOriginRecord{Source: "huggingface.co/owner/fixture:q4", HuggingFace: &model.HuggingFaceSelection{File: "first.gguf", Projector: &none}}
	require.NoError(t, manifest.SetModelOrigin(n, origin))
	return n, origin
}

func TestCreateOriginFollowsWeightsNotDestinationName(t *testing.T) {
	for _, kind := range []string{"import", "derive", "list", "remote"} {
		t.Run(kind, func(t *testing.T) {
			n, original := testDownloadedBase(t)
			s := &Server{}
			local := n.DisplayShortest()
			w := createRequest(t, s.CreateHandler, api.CreateRequest{Model: local, From: local, Parameters: map[string]any{"temperature": 0.7}, Stream: &stream})
			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			require.Equal(t, original, manifest.ReadModelOrigin(n))
			bad := createRequest(t, s.CreateHandler, api.CreateRequest{Model: local, Files: map[string]string{"../bad.gguf": "bad"}, Stream: &stream})
			require.Equal(t, http.StatusBadRequest, bad.Code)
			require.Equal(t, original, manifest.ReadModelOrigin(n))
			req := api.CreateRequest{Model: local, Stream: &stream}
			switch kind {
			case "import":
				_, d := createBinFile(t, map[string]any{"general.name": "replacement"}, nil)
				req.Files = map[string]string{"other.gguf": d}
			case "derive":
				w := createRequest(t, s.CreateHandler, api.CreateRequest{Model: "second", From: local, Stream: &stream})
				require.Equal(t, http.StatusOK, w.Code, w.Body.String())
				req.From = "second"
			case "list":
				writeManifestListVariant(t, "other", "gguf")
				req.List = []string{"other"}
			case "remote":
				req.From = "remote-base"
				req.RemoteHost = "https://ollama.com"
			}
			w = createRequest(t, s.CreateHandler, req)
			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
			require.Empty(t, manifest.ModelOrigin(n), "an update would pull the old registry weights")
		})
	}
}

func TestInPlaceProfileEditKeepsParentModel(t *testing.T) {
	base, _ := testDownloadedBase(t)
	s := &Server{}
	local := base.DisplayShortest()
	for _, target := range []string{local, "derived"} {
		if target != local {
			w := createRequest(t, s.CreateHandler, api.CreateRequest{Model: target, From: local, Stream: &stream})
			require.Equal(t, http.StatusOK, w.Code, w.Body.String())
		}
		before, err := GetModel(target)
		require.NoError(t, err)
		if target != local {
			require.Equal(t, local, before.ParentModel)
		}
		w := createRequest(t, s.CreateHandler, api.CreateRequest{Model: target, From: target, System: "new", Stream: &stream})
		require.Equal(t, http.StatusOK, w.Code, w.Body.String())
		after, err := GetModel(target)
		require.NoError(t, err)
		require.Equal(t, "new", after.System)
		require.Equal(t, before.ParentModel, after.ParentModel)
	}
}

func TestCreateRejectsConflictingGGUFSources(t *testing.T) {
	n, original := testDownloadedBase(t)
	data, err := manifest.ReadManifestData(n)
	require.NoError(t, err)
	_, other := createBinFile(t, map[string]any{"general.name": "other"}, nil)
	s := &Server{}
	w := createRequest(t, s.CreateHandler, api.CreateRequest{
		Model: n.DisplayShortest(), From: n.DisplayShortest(), Stream: &stream,
		Files: map[string]string{"another.gguf": other}, System: "unintended edit",
	})
	require.Equal(t, http.StatusBadRequest, w.Code, w.Body.String())
	after, err := manifest.ReadManifestData(n)
	require.NoError(t, err)
	require.Equal(t, data, after)
	require.Equal(t, original, manifest.ReadModelOrigin(n))
}

func TestModelWriteChecksExplicitSourceBeforeFallingBackToLocal(t *testing.T) {
	n, original := testDownloadedBase(t)
	s := &Server{}
	wrong := "different.example/owner/fixture:q4"
	w := createRequest(t, s.CopyHandler, api.CopyRequest{Source: wrong, Destination: "other"})
	require.Equal(t, http.StatusConflict, w.Code, w.Body.String())
	_, err := manifest.ReadManifestData(model.ParseName("other"))
	require.ErrorIs(t, err, os.ErrNotExist)
	w = createRequest(t, s.DeleteHandler, api.DeleteRequest{Model: wrong})
	require.Equal(t, http.StatusConflict, w.Code, w.Body.String())
	require.Equal(t, original, manifest.ReadModelOrigin(n))
	alias := "hf.co/owner/fixture:q4"
	w = createRequest(t, s.CreateHandler, api.CreateRequest{Model: "derived", From: alias, Stream: &stream})
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	w = createRequest(t, s.CopyHandler, api.CopyRequest{Source: alias, Destination: "other"})
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	w = createRequest(t, s.DeleteHandler, api.DeleteRequest{Model: alias})
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	_, err = manifest.ReadManifestData(n)
	require.ErrorIs(t, err, os.ErrNotExist)
}

func TestCreateManifestListDoesNotPublishStaleChild(t *testing.T) {
	target, origin := testDownloadedBase(t)
	initial, err := manifest.ReadManifestData(target)
	require.NoError(t, err)
	writeManifestListVariant(t, "first", "gguf")
	err = createManifestList(t.Context(), api.CreateRequest{List: []string{"first"}}, target, func(p api.ProgressResponse) {
		if p.Status == "writing manifest list" {
			writeManifestListVariant(t, "first", "safetensors")
		}
	})
	require.ErrorIs(t, err, manifest.ErrCreateSourceChanged)
	current, err := manifest.ReadManifestData(target)
	require.NoError(t, err)
	require.Equal(t, initial, current)
	require.Equal(t, origin, manifest.ReadModelOrigin(target))
}

func TestCreateSourceRecheckedAtPublication(t *testing.T) {
	for _, change := range []string{"remove", "replace"} {
		t.Run(change, func(t *testing.T) {
			n, _ := testDownloadedBase(t)
			noProgress := func(api.ProgressResponse) {}
			base, err := createSource(t.Context(), n, noProgress)
			require.NoError(t, err)
			layers, config, err := parseFromModel(n, base)
			require.NoError(t, err)
			out := model.ParseName("local-copy")
			writeManifestListVariant(t, out.DisplayShortest(), "gguf")
			before, err := manifest.ReadManifestData(out)
			require.NoError(t, err)
			err = createModel(t.Context(), api.CreateRequest{From: n.String()}, out, layers, &config, func(p api.ProgressResponse) {
				if p.Status != "writing manifest" {
					return
				}
				if change == "remove" {
					_, err := manifest.RemoveNamed(n)
					require.NoError(t, err)
				} else {
					writeManifestListVariant(t, n.DisplayShortest(), "gguf")
				}
			}, base.SourceRevision())
			require.ErrorIs(t, err, manifest.ErrCreateSourceChanged)
			after, err := manifest.ReadManifestData(out)
			require.NoError(t, err)
			require.Equal(t, before, after)
		})
	}
}

func TestModelWriteLocalAndQualifiedCopies(t *testing.T) {
	n, _ := testDownloadedBase(t)
	s := &Server{}
	release, _ := reserveModelTarget(n)
	require.NotNil(t, release)
	defer release()
	w := createRequest(t, s.CopyHandler, api.CopyRequest{Source: "hf.co/owner/fixture:q4", Destination: "copy"})
	require.Equal(t, http.StatusConflict, w.Code, w.Body.String())
	require.True(t, matchesModelSource(model.ParseName("ollama.com/owner/fixture:q4"), n))
	require.False(t, matchesModelSource(model.ParseName("ollama.com/owner/fixture:q8"), n))
}
