package server

import (
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
	"github.com/stretchr/testify/require"
)

func TestSchedulerLegacyArchitectureGuards(t *testing.T) {
	m := &Model{ModelPath: "test.gguf", metadata: ggufMetadata{KV: map[string]any{"general.architecture": "qwen35moe"}}}
	require.Equal(t, "qwen35moe", singleSequenceFamily(m))
	details := modelDetailsFor(m, m.Config, "")
	require.Equal(t, "qwen35moe", details.Family)
	require.Equal(t, []string{"qwen35moe"}, details.Families)
	require.Equal(t, "gguf", details.Format)
	require.Empty(t, m.Config.ModelFamily)
	m.metadata.KV["general.architecture"] = "deepseek2"
	require.Empty(t, singleSequenceFamily(m))
	require.False(t, resolveContextShift(nil, m))
	require.True(t, resolveContextShift(new(true), m))
	m.Config.ModelFamilies = []string{"llama", "nemotron_h_omni"}
	require.Equal(t, "nemotron_h_omni", singleSequenceFamily(m))
	m.Config.ModelFamily = "mllama"
	require.True(t, m.hasFamily("mllama"))
}

func TestPsHandlerSeparatesActiveWindowFromGGUFDetails(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	createListedModelFromKV(t, "context-size", map[string]any{
		"test.context_length": uint32(65536), "test.embedding_length": uint32(4096), "general.file_type": uint32(15),
	}, "")
	m, err := GetModel("context-size")
	require.NoError(t, err)
	opts := api.DefaultOptions()
	opts.NumCtx = 8192
	s := &Server{sched: InitScheduler(t.Context())}
	runner := withModel(&runnerRef{Options: &opts}, m)
	runner.publishStatusLocked()
	s.sched.loaded[m.ModelPath] = runner
	s.sched.publishLoadedSnapshotLocked()
	w := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(w)
	c.Request = httptest.NewRequest("GET", "/api/ps", nil)
	s.PsHandler(c)
	var result api.ProcessResponse
	require.NoError(t, json.Unmarshal(w.Body.Bytes(), &result))
	require.Len(t, result.Models, 1)
	loaded := result.Models[0]
	require.Equal(t, 8192, loaded.ContextLength)
	require.Equal(t, 65536, loaded.Details.ContextLength)
	require.Equal(t, 4096, loaded.Details.EmbeddingLength)
	require.Equal(t, "Q4_K_M", loaded.Details.QuantizationLevel)
}

func TestSchedulerLoopAdapterIdentity(t *testing.T) {
	root := t.TempDir()
	t.Setenv("OLLAMA_MODELS", root)
	path := filepath.Join(root, "mods", "qwen4-loop-t3.gguf")
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
	s := InitScheduler(t.Context())
	m := &Model{ModelPath: "qwen4.gguf", Name: "qwen4"}
	opts := api.DefaultOptions()
	opts.RunnerEnv = map[string]string{"WILDLLAMA_QWEN4_LOOP": "t3"}
	submit := func() *LlmRequest {
		_, failed := s.getRunner(t.Context(), m, opts, nil, false, false, nil)
		select {
		case err := <-failed:
			t.Fatal(err)
		case req := <-s.pendingReqCh:
			s.releasePendingSlot(req)
			return req
		default:
			t.Fatal("missing pending request")
		}
		return nil
	}
	_, failed := s.getRunner(t.Context(), m, opts, nil, false, false, nil)
	require.Len(t, failed, 1)
	require.ErrorContains(t, <-failed, "Looped T3")
	require.Empty(t, s.pendingReqCh)
	require.NoError(t, os.WriteFile(path, []byte("first"), 0600))
	first, next := submit(), submit()
	r := withModel(&runnerRef{Options: &first.opts, llama: &kvTestRunner{}, contextShift: true, loopAdapter: first.loopAdapter}, m)
	prev := modelAffinity(first)
	require.True(t, r.matchesRequestLocked(next))
	require.True(t, prev.compatibleOptions(next))
	require.NoError(t, first.checkStartupSidecars())
	// Same path, size and timestamp but a different physical adapter.
	require.NoError(t, os.Rename(path, path+".old"))
	require.NoError(t, os.WriteFile(path, []byte("other"), 0600))
	stamp := first.loopAdapter.ModTime()
	require.NoError(t, os.Chtimes(path, stamp, stamp))
	changed := submit()
	require.False(t, r.matchesRequestLocked(changed))
	require.False(t, prev.compatibleOptions(changed))
	require.ErrorContains(t, first.checkStartupSidecars(), "changed")
	require.NoError(t, changed.checkStartupSidecars())
	require.NoError(t, os.Remove(path))
	require.Error(t, changed.checkStartupSidecars())
	opts.RunnerEnv = nil
	require.Nil(t, submit().loopAdapter)
}

func TestImageHandoffRechecksSelectedModel(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	s := &Server{sched: InitScheduler(t.Context())}
	gg := manifestListFixtureChild{name: "text-original", runner: manifest.RunnerGGML, format: manifest.FormatGGUF}
	mlx := manifestListFixtureChild{name: "text-other", runner: manifest.RunnerMLX, format: manifest.FormatSafetensors}
	writeShowManifestVariant(t, gg.name, gg.runner, gg.format, model.ConfigV2{ModelFormat: gg.format}, map[string]any{"general.architecture": "llama"})
	writeShowManifestVariant(t, mlx.name, mlx.runner, mlx.format, model.ConfigV2{ModelFormat: mlx.format}, nil)
	writeManifestListFixture(t, "working-profile", gg, mlx)
	m, err := s.getExistingModelForRunner("working-profile", gg.runner)
	require.NoError(t, err)
	state := imageTextState{model: m, duration: time.Minute}
	writeManifestListFixture(t, "working-profile", gg)
	got, err := state.restoreModel()
	require.NoError(t, err)
	require.Same(t, m, got)
	backend := schedulerImageText{server: s}
	changed := model.ParseName("working-profile")
	require.NoError(t, manifest.WriteManifestData(changed, []byte(`{"schemaVersion":2,"layers":[]}`)))
	_, err = state.restoreModel()
	require.Error(t, err)
	require.Len(t, backend.Restore(t.Context(), []imageTextState{state}), 1)
	require.Empty(t, s.sched.pendingReqCh)
}
