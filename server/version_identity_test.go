package server

import (
	"encoding/json"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/version"
	"github.com/stretchr/testify/require"
)

func versionProbe(t *testing.T, server *Server, query string, header ...string) map[string]any {
	t.Helper()
	response := httptest.NewRecorder()
	context, _ := gin.CreateTestContext(response)
	context.Request = httptest.NewRequest("GET", "/api/version"+query, nil)
	if len(header) > 0 {
		context.Request.Header.Set("X-Wildllama-Profile-Model", header[0])
	}
	server.versionHandler(context)
	require.Equal(t, 200, response.Code)
	var body map[string]any
	require.NoError(t, json.Unmarshal(response.Body.Bytes(), &body))
	return body["wildllama"].(map[string]any)
}

func TestVersionProfileIdentityStableAndDistinct(t *testing.T) {
	first, second := &Server{}, &Server{}
	identity := versionProbe(t, first, "")["instance_id"]
	require.NotEmpty(t, identity)
	require.Equal(t, identity, versionProbe(t, first, "")["instance_id"])
	require.NotEqual(t, identity, versionProbe(t, second, "")["instance_id"])
	require.Equal(t, true, versionProbe(t, first, "")["features"].(map[string]any)["profile_identity"])
	require.Equal(t, true, versionProbe(t, first, "")["features"].(map[string]any)["chat_model_identity"])
	var pending sync.WaitGroup
	for range 8 {
		pending.Go(func() { require.Equal(t, identity, versionProbe(t, first, "")["instance_id"]) })
	}
	pending.Wait()
}

func TestVersionProfileDoesNotLeakBetweenConcurrentProbes(t *testing.T) {
	s := &Server{}
	s.requestAdmission().limits.EmbedItems = 17
	plain := versionProbe(t, s, "")
	require.Equal(t, float64(17), plain["limits"].(map[string]any)["embedding_items"])
	var wg sync.WaitGroup
	for i := range 24 {
		wg.Go(func() {
			name := strings.Repeat("q", i+1) + ":cloud"
			result := versionProbe(t, s, "", name)
			require.Equal(t, name, result["profile_check"].(map[string]any)["model"])
			delete(result, "profile_check")
			require.Equal(t, plain, result)
			require.Equal(t, plain, versionProbe(t, s, ""))
		})
	}
	wg.Wait()
}

func BenchmarkVersionProfileProbe(b *testing.B) {
	previous := gin.Mode()
	gin.SetMode(gin.TestMode)
	b.Cleanup(func() { gin.SetMode(previous) })
	for _, tc := range []struct{ name, query string }{
		{"health", ""},
		{"profile-metadata", "?model=example:cloud"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			s := &Server{}
			router := gin.New()
			router.GET("/api/version", s.versionHandler)
			req := httptest.NewRequest("GET", "/api/version"+tc.query, nil)
			b.ReportAllocs()
			for b.Loop() {
				w := httptest.NewRecorder()
				router.ServeHTTP(w, req)
				if w.Code != 200 || w.Body.Len() == 0 {
					b.Fatal("empty version response")
				}
			}
		})
	}
}

func TestChatProfileIdentityChecksSelectedManifest(t *testing.T) {
	parent, child := strings.Repeat("a", 64), strings.Repeat("b", 64)
	selected := &Model{Digest: parent, ManifestDigest: "sha256:" + child}
	for _, tc := range []struct {
		name  string
		model *Model
		want  []string
		ok    bool
	}{
		{"legacy local request", selected, nil, true},
		{"legacy cloud request", nil, nil, true},
		{"guarded cloud request", nil, []string{child}, false},
		{"old manifest", selected, []string{parent}, false},
		{"matching child", selected, []string{child}, true},
		{"conflicting headers", selected, []string{child, parent}, false},
		{"empty header", selected, []string{""}, false},
		{"single manifest", &Model{Digest: child}, []string{child}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			recorder := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(recorder)
			c.Request = httptest.NewRequest("POST", "/api/chat", nil)
			for _, h := range tc.want {
				c.Request.Header.Add(expectedDigestHeader, h)
			}
			require.Equal(t, tc.ok, checkInferenceModelIdentity(c, tc.model))
			if !tc.ok {
				require.Equal(t, 412, recorder.Code)
				require.Contains(t, recorder.Body.String(), "model_changed")
			}
			if tc.ok && tc.want != nil {
				require.Equal(t, child, recorder.Header().Get("X-Wildllama-Model-Digest"))
				require.Equal(t, version.Version, recorder.Header().Get("X-Wildllama-Version"))
			} else {
				require.Empty(t, recorder.Header().Get("X-Wildllama-Model-Digest"))
			}
		})
	}
}

func TestChatProfileIdentityRejectsChangedModelBeforeScheduling(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("profile-check:latest")
	require.NoError(t, manifest.WriteManifestData(name, []byte(`{"schemaVersion":2,"layers":[]}`)))
	s := &Server{}
	probe := versionProbe(t, s, "?model=profile-check:latest")["profile_check"].(map[string]any)
	require.NoError(t, manifest.WriteManifestData(name, []byte(`{"schemaVersion":2,"layers":[],"changed":true}`)))
	w := httptest.NewRecorder()
	c, _ := gin.CreateTestContext(w)
	c.Request = httptest.NewRequest("POST", "/api/chat", strings.NewReader(`{"model":"profile-check:latest","messages":[{"role":"user","content":"test"}]}`))
	c.Request.Header.Set("Content-Type", "application/json")
	c.Request.Header.Set(expectedDigestHeader, probe["digest"].(string))
	s.ChatHandler(c)
	require.Equal(t, 412, w.Code, w.Body.String())
	require.Nil(t, s.sched)
}

func TestVersionProfileProbeTracksManifestChangesWithoutRunner(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("version-profile:latest")
	write := func(data string) string {
		require.NoError(t, manifest.WriteManifestData(name, []byte(data)))
		mf, err := manifest.ParseNamedManifest(name)
		require.NoError(t, err)
		return mf.Digest()
	}
	first := write(`{"schemaVersion":2,"layers":[]}`)
	server := &Server{} // No scheduler and no runnable weights.
	query := "?model=" + url.QueryEscape("version-profile:latest")
	probe := versionProbe(t, server, query)["profile_check"].(map[string]any)
	require.Equal(t, first, probe["digest"])
	headerProbe := versionProbe(t, server, "", "version-profile:latest")["profile_check"].(map[string]any)
	require.Equal(t, probe, headerProbe)
	second := write(`{"schemaVersion":2,"layers":[],"updated":true}`)
	require.NotEqual(t, first, second)
	probe = versionProbe(t, server, query)["profile_check"].(map[string]any)
	require.Equal(t, second, probe["digest"])
	require.Nil(t, server.sched)
}

func TestProfileProbeMatchesRunnerAndLocalSuffix(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	writeShowManifestVariant(t, "profile-gguf", manifest.RunnerGGML, manifest.FormatGGUF, model.ConfigV2{ModelFormat: manifest.FormatGGUF}, map[string]any{"general.architecture": "llama"})
	writeShowManifestVariant(t, "profile-mlx", manifest.RunnerMLX, manifest.FormatSafetensors, model.ConfigV2{ModelFormat: manifest.FormatSafetensors}, nil)
	writeManifestListFixture(t, "profile-selection",
		manifestListFixtureChild{name: "profile-gguf", runner: manifest.RunnerGGML, format: manifest.FormatGGUF},
		manifestListFixtureChild{name: "profile-mlx", runner: manifest.RunnerMLX, format: manifest.FormatSafetensors})
	s := &Server{}
	for _, runner := range []string{manifest.RunnerGGML, manifest.RunnerMLX} {
		selected, err := s.getExistingModelForRunner("profile-selection", runner)
		require.NoError(t, err)
		for _, suffix := range []string{"", ":local"} {
			probe := versionProbe(t, s, "?runner="+runner, "profile-selection"+suffix)["profile_check"].(map[string]any)
			require.Equal(t, strings.TrimPrefix(selected.selectedDigest(), "sha256:"), probe["digest"], "%s%s", runner, suffix)
		}
	}
	for _, query := range []string{"?model=profile-selection&runner=missing", "?model=profile-selection:cloud"} {
		probe := versionProbe(t, s, query)["profile_check"].(map[string]any)
		require.NotEmpty(t, probe["error"])
		require.Empty(t, probe["digest"])
	}
	require.Nil(t, s.sched)
}

func TestVersionProfileProbeInvalidAndMissingPreserveVersionResponse(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	for _, query := range []string{"?model=../escape", "?model=missing:latest", "?model="} {
		probe := versionProbe(t, &Server{}, query)
		require.NotEmpty(t, probe["instance_id"])
		require.Empty(t, probe["profile_check"].(map[string]any)["digest"])
		require.NotEmpty(t, probe["profile_check"].(map[string]any)["error"])
	}
}

func TestVersionProfileProbeMatchesStoredSpellingAndWarmSelection(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	writeShowManifestVariant(t, "MixedCase:Q4", manifest.RunnerGGML, manifest.FormatGGUF, model.ConfigV2{ModelFormat: manifest.FormatGGUF}, map[string]any{"general.architecture": "llama"})
	s := &Server{sched: &Scheduler{loaded: make(map[string]*runnerRef)}}
	explicit, err := s.getExistingModelForRunner("mixedcase:q4", manifest.RunnerGGML)
	require.NoError(t, err)
	s.sched.loaded["first"] = withModel(&runnerRef{}, explicit)
	probe := versionProbe(t, s, "?model=MIXEDCASE:q4&runner=ggml")["profile_check"].(map[string]any)
	require.Equal(t, strings.TrimPrefix(explicit.selectedDigest(), "sha256:"), probe["digest"])
	warm, err := s.getExistingModelForRunner("mixedcase:q4", "")
	require.NoError(t, err)
	require.Empty(t, warm.runnerSelection)
	require.Equal(t, manifest.RunnerGGML, explicit.runnerSelection)
	require.Equal(t, explicit.selectedDigest(), warm.selectedDigest())
}

func TestVersionProfileHeaderProbeReturnsFreshNamedDigest(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("header-profile:latest")
	server := &Server{}
	probe := func() map[string]any {
		response := httptest.NewRecorder()
		context, _ := gin.CreateTestContext(response)
		context.Request = httptest.NewRequest("GET", "/api/version?model=other-profile:latest", nil)
		context.Request.Header.Set("X-Wildllama-Profile-Model", "header-profile:latest")
		server.versionHandler(context)
		require.Equal(t, 200, response.Code)
		var value struct {
			Wildllama struct {
				Check map[string]any `json:"profile_check"`
			} `json:"wildllama"`
		}
		require.NoError(t, json.Unmarshal(response.Body.Bytes(), &value))
		return value.Wildllama.Check
	}
	require.NoError(t, manifest.WriteManifestData(name, []byte(`{"schemaVersion":2,"layers":[]}`)))
	first := probe()
	require.Equal(t, "header-profile:latest", first["model"])
	require.NotEmpty(t, first["digest"])
	require.NoError(t, manifest.WriteManifestData(name, []byte(`{"schemaVersion":2,"layers":[],"changed":true}`)))
	second := probe()
	require.NotEqual(t, first["digest"], second["digest"])
	require.Empty(t, second["error"])
	require.Nil(t, server.sched)
}
