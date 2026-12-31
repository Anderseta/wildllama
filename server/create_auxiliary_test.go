package server

import (
	"net/http"
	"slices"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
	"github.com/stretchr/testify/require"
)

func TestCreateInPlaceEditRetainsOtherInstalledRunners(t *testing.T) {
	first, _ := testDownloadedBase(t)
	writeManifestListVariant(t, "alternate", manifest.FormatSafetensors)
	s := &Server{}
	name := model.ParseName("editable-bundle")
	names := []string{first.DisplayShortest(), "alternate"}
	w := createRequest(t, s.CreateHandler, api.CreateRequest{Model: name.String(), List: names, Stream: &stream})
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	original, err := manifest.ParseNamedManifest(name)
	require.NoError(t, err)
	before, err := original.LocalVariants()
	require.NoError(t, err)
	require.Len(t, before, 2)
	// Leave the bundle as the only reference. An in-place edit prunes
	// obsolete layers and must not collect the other runner's files.
	for _, source := range names {
		_, err := manifest.RemoveNamed(model.ParseName(source))
		require.NoError(t, err)
	}
	t.Setenv("OLLAMA_NOPRUNE", "false")
	w = createRequest(t, s.CreateHandler, api.CreateRequest{
		Model: name.String(), From: name.String(), System: "updated system", Stream: &stream,
	})
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	updated, err := manifest.ParseNamedManifest(name)
	require.NoError(t, err)
	require.Equal(t, original.SelectedRunner(), updated.SelectedRunner())
	after, err := updated.LocalVariants()
	require.NoError(t, err)
	require.Len(t, after, 2)
	for i, v := range after {
		require.Equal(t, before[i].SelectedRunner(), v.SelectedRunner())
		if v.SelectedRunner() == original.SelectedRunner() {
			require.NotEqual(t, before[i].SelectedDigest(), v.SelectedDigest())
			require.True(t, slices.ContainsFunc(v.Layers, func(l manifest.Layer) bool {
				return l.MediaType == "application/vnd.ollama.image.system"
			}))
		} else {
			require.Equal(t, before[i].SelectedDigest(), v.SelectedDigest())
			for _, l := range v.Layers {
				p, err := manifest.BlobsPath(l.Digest)
				require.NoError(t, err)
				require.FileExists(t, p)
			}
		}
	}
}

func TestCreateLoRAChecksStandaloneSplitMetadata(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	const arch = "muse-glimmer"
	_, base := createBinFile(t, gguftest.KV{"general.architecture": arch}, []*gguftest.Tensor{
		loraTestTensor(loraTestWeight, gguf.TensorTypeF16, 256, 8),
	})
	for _, tc := range []struct {
		name string
		file string
		kv   gguftest.KV
		ok   bool
	}{
		{"explicit single", "a-00001-of-00001.gguf", gguftest.KV{"split.count": uint32(1), "split.no": uint32(0), "split.tensors.count": uint32(2)}, true},
		{"zero parts", "a.gguf", gguftest.KV{"split.count": uint32(0)}, true},
		{"missing sibling", "a-00001-of-00002.gguf", nil, false},
		{"invalid part", "a.gguf", gguftest.KV{"split.no": uint32(1)}, false},
		{"truncated pair set", "a.gguf", gguftest.KV{"split.tensors.count": uint32(4)}, false},
		{"multiple parts", "a-00001-of-00002.gguf", gguftest.KV{"split.count": uint32(2), "split.no": uint32(0)}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			kv, tensors := loraTestAdapter(arch)
			for key, v := range tc.kv {
				kv[key] = v
			}
			_, digest := createBinFile(t, kv, tensors)
			layers, err := ggufLayersWithMediaType(base, "target.gguf", "")
			require.NoError(t, err)
			_, err = attachGGUFLoRA(layers, map[string]string{tc.file: digest})
			if tc.ok {
				require.NoError(t, err)
			} else {
				require.ErrorIs(t, err, errAdaptersUnsupported)
			}
		})
	}
}

func TestCreateQwen4DraftAllowsLoopedLayoutWithoutEnablingMod(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	s := &Server{}
	name := model.ParseName("qwen4-draft-test")
	_, target := createBinFile(t, gguftest.KV{
		"general.architecture": "qwen4exp", "qwen4exp.block_count": uint32(40),
		"tokenizer.ggml.tokens": []string{"a", "b", "c", "mask"},
	}, nil)
	for _, tc := range []struct {
		vocab, layer uint32
		status       int
	}{
		{4, 72, http.StatusOK},
		{4, 73, http.StatusBadRequest},
		{5, 40, http.StatusBadRequest},
	} {
		_, draft := createBinFile(t, gguftest.KV{
			"general.architecture": "dflash", "dflash.selector_top_k": uint32(2), "dflash.vocab_size": tc.vocab,
			"tokenizer.ggml.mask_token_id": uint32(3), "dflash.target_layers": []uint32{1, tc.layer},
		}, nil)
		w := createRequest(t, s.CreateHandler, api.CreateRequest{
			Model: name.String(), Stream: &stream,
			Files: map[string]string{"main.gguf": target}, DraftFiles: map[string]string{"dflash.gguf": draft},
		})
		require.Equal(t, tc.status, w.Code, w.Body.String())
	}
	m, err := GetModel(name.String())
	require.NoError(t, err)
	require.NotContains(t, m.Options, "runner_env")
}

func TestCreateMuseDraftChecksAllTargetShardsBeforeReplacingProfile(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	s := &Server{}
	name := model.ParseName("muse-test")
	makeTarget := func(vocab uint64) map[string]string {
		t.Helper()
		_, first := createBinFile(t, gguftest.KV{
			"general.architecture": "muse-glimmer", "general.name": "Muse-Glimmer-1.5",
			"muse-glimmer.block_count": uint32(4), "muse-glimmer.embedding_length": uint32(8),
			"split.count": uint32(2), "split.no": uint32(0), "split.tensors.count": uint32(2),
		}, []*gguftest.Tensor{loraTestTensor("token_embd.weight", gguf.TensorTypeF32, 8, 32)})
		_, second := createBinFile(t, gguftest.KV{
			"general.architecture": "muse-glimmer", "split.count": uint32(2), "split.no": uint32(1), "split.tensors.count": uint32(2),
		}, []*gguftest.Tensor{loraTestTensor("output.weight", gguf.TensorTypeF32, 8, vocab)})
		return map[string]string{"muse-00001-of-00002.gguf": first, "muse-00002-of-00002.gguf": second}
	}
	makeDraft := func(version string) map[string]string {
		t.Helper()
		_, digest := createBinFile(t, gguftest.KV{
			"general.architecture": "dflash", "general.name": "DFlash2-Muse-Glimmer-" + version,
			"dflash.block_count": uint32(2), "dflash.embedding_length": uint32(8), "dflash.block_size": uint32(4),
			"dflash.selector_top_k": uint32(8), "dflash.selector_rank": uint32(4), "dflash.target_layers": []uint32{1, 3},
		}, []*gguftest.Tensor{
			loraTestTensor("selector_hidden.weight", gguf.TensorTypeF32, 8, 4),
			loraTestTensor("fc.weight", gguf.TensorTypeF32, 16, 8),
			loraTestTensor("selector_predecessor.weight", gguf.TensorTypeF32, 4, 32),
			loraTestTensor("selector_successor.weight", gguf.TensorTypeF32, 4, 32),
		})
		return map[string]string{"assistant.gguf": digest}
	}
	good := makeDraft("1.5")
	req := api.CreateRequest{Model: name.String(), Files: makeTarget(32), DraftFiles: good, Stream: &stream}
	w := createRequest(t, s.CreateHandler, req)
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	old, err := manifest.ReadManifestData(name)
	require.NoError(t, err)
	for _, invalid := range []api.CreateRequest{
		{From: name.String(), DraftFiles: makeDraft("1.0")},
		{Files: makeTarget(31), DraftFiles: good},
	} {
		invalid.Model, invalid.Stream = name.String(), &stream
		w = createRequest(t, s.CreateHandler, invalid)
		require.Equal(t, http.StatusBadRequest, w.Code, w.Body.String())
		require.Contains(t, w.Body.String(), "Muse Glimmer")
		current, err := manifest.ReadManifestData(name)
		require.NoError(t, err)
		require.Equal(t, old, current)
	}
}
