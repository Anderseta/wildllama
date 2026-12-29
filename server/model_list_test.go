package server

import (
	"context"
	"net/http/httptest"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func listedModel(t *testing.T, name string) api.ListModelResponse {
	t.Helper()
	models, err := listModels(context.Background())
	if err != nil {
		t.Fatalf("listModels failed: %v", err)
	}
	for _, m := range models {
		if m.Name == name {
			return m
		}
	}
	t.Fatalf("%s not listed; got %v", name, models)
	return api.ListModelResponse{}
}

func TestListModelsDescribesModel(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())
	createListedModelFromKV(t, "list-describe", map[string]any{
		"test.context_length":   uint32(4096),
		"test.embedding_length": uint32(384),
	}, "{{ .prompt }}{{ if .tools }}{{ .tools }}{{ end }}{{ if .suffix }}{{ .suffix }}{{ end }}")

	got := listedModel(t, "list-describe:latest")
	if !got.DownloadedAt.IsZero() {
		t.Fatalf("a locally created model had a download date: %v", got.DownloadedAt)
	}
	downloaded := time.Now().UTC().Add(-24 * time.Hour)
	if err := manifest.SetModelOrigin(model.ParseName(got.Name), manifest.ModelOriginRecord{
		Source: "huggingface.co/library/list-describe:latest", DownloadedAt: downloaded,
	}); err != nil {
		t.Fatal(err)
	}
	got = listedModel(t, got.Name)
	if !got.DownloadedAt.Equal(downloaded) || !got.ModifiedAt.After(got.DownloadedAt) {
		t.Fatalf("download date was lost or replaced by manifest modification time: %+v", got)
	}

	if got.Model != "list-describe:latest" {
		t.Errorf("model = %q", got.Model)
	}
	if got.Digest == "" || got.Size == 0 {
		t.Errorf("digest = %q size = %d, want both set", got.Digest, got.Size)
	}
	if got.Details.Family != "test" || got.Details.Format != "gguf" {
		t.Errorf("details = %+v, want gguf/test", got.Details)
	}
	if got.Details.ContextLength != 4096 {
		t.Errorf("context length = %d, want 4096", got.Details.ContextLength)
	}
	if got.Details.EmbeddingLength != 384 {
		t.Errorf("embedding length = %d, want 384", got.Details.EmbeddingLength)
	}
	// The test GGUF has no general.file_type; the list must not guess F32
	// (FileType 0) from a missing key.
	if !isUnknownQuantization(got.Details.QuantizationLevel) {
		t.Errorf("quantization = %q, want unknown (no general.file_type in GGUF)", got.Details.QuantizationLevel)
	}
	for _, capability := range []model.Capability{model.CapabilityCompletion, model.CapabilityTools, model.CapabilityInsert} {
		if !slices.Contains(got.Capabilities, capability) {
			t.Errorf("capabilities = %v, want %s", got.Capabilities, capability)
		}
	}
}

// Listing reads the manifests every time, so a model created or deleted after
// the last call shows up without anything needing to be told about it.
func TestListModelsFollowsManifestChanges(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())
	createListedModelFromKV(t, "list-follow-a", map[string]any{"test.context_length": uint32(1024)}, "")

	listedModel(t, "list-follow-a:latest")

	createListedModelFromKV(t, "list-follow-b", map[string]any{"test.context_length": uint32(2048)}, "")
	listedModel(t, "list-follow-a:latest")
	listedModel(t, "list-follow-b:latest")

	deleteModelNamed(t, "list-follow-a")

	models, err := listModels(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	names := make([]string, 0, len(models))
	for _, m := range models {
		names = append(names, m.Name)
	}
	if slices.Contains(names, "list-follow-a:latest") || !slices.Contains(names, "list-follow-b:latest") {
		t.Fatalf("names after delete = %v, want only list-follow-b", names)
	}
}

func TestCapabilitiesExposeNemotronSafetensorsVision(t *testing.T) {
	caps := []model.Capability{
		model.CapabilityCompletion,
		model.CapabilityTools,
		model.CapabilityThinking,
		model.CapabilityVision,
		model.CapabilityAudio,
	}
	got := (&Model{Config: model.ConfigV2{
		ModelFormat: "safetensors",
		Renderer:    "nemotron-3-nano",
		Parser:      "nemotron-3-nano",
	}}).filterUnsupportedCapabilities(caps, "")

	for _, capability := range []model.Capability{
		model.CapabilityCompletion,
		model.CapabilityTools,
		model.CapabilityThinking,
		model.CapabilityVision,
	} {
		if !slices.Contains(got, capability) {
			t.Errorf("capabilities = %v, want %s", got, capability)
		}
	}
	if slices.Contains(got, model.CapabilityAudio) {
		t.Errorf("capabilities = %v, did not expect audio", got)
	}
}

// A model whose layers no longer parse must still be listed: it is the one the
// user most needs to see, in order to remove it.
func TestListModelsCanceledRequest(t *testing.T) {
	setTestHome(t, t.TempDir())
	for _, test := range []struct {
		deadline time.Time
		want     int
	}{
		{time.Now().Add(time.Minute), 499}, {time.Unix(1, 0), 504},
	} {
		res := httptest.NewRecorder()
		c, _ := gin.CreateTestContext(res)
		ctx, cancel := context.WithDeadline(context.Background(), test.deadline)
		cancel()
		c.Request = httptest.NewRequestWithContext(ctx, "GET", "/api/tags", nil)
		(&Server{}).ListHandler(c)
		if res.Code != test.want {
			t.Fatalf("got %d, want %d", res.Code, test.want)
		}
	}
}

func TestListModelsSkipsConversationPayloads(t *testing.T) {
	setTestHome(t, t.TempDir())
	createListedModelFromKV(t, "catalog", map[string]any{"test.context_length": uint32(4096)}, "{{ .Prompt }}")
	name := model.ParseName("catalog")
	mf, err := manifest.ParseNamedManifest(name)
	if err != nil {
		t.Fatal(err)
	}
	before, err := describeModelRow(name, mf)
	if err != nil {
		t.Fatal(err)
	}
	// No files exist for these layers. A normal model load must still fail.
	for _, kind := range []string{"messages", "system", "params", "license"} {
		mf.Layers = append(mf.Layers, manifest.Layer{MediaType: "application/vnd.ollama.image." + kind, Digest: "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", Size: 1024})
	}
	after, err := describeModelRow(name, mf)
	if err != nil || after.Details.ContextLength != 4096 || len(after.Capabilities) == 0 ||
		!slices.Equal(before.Capabilities, after.Capabilities) || after.Size != before.Size+4096 {
		t.Fatalf("summary %v, error %v", after, err)
	}
	if _, err := modelFromManifest(name, mf); err == nil {
		t.Fatal("full model load accepted missing payloads")
	}
}

func TestListModelsDamagedConfigRetainsIdentityOnly(t *testing.T) {
	setTestHome(t, t.TempDir())
	name := model.ParseName("broken-config")
	for _, content := range []string{"null", `{"model_family":"invalid"}{}`, `{"model_family":`} {
		cfg, err := manifest.NewLayer(strings.NewReader(content), manifest.MediaTypeImageConfig)
		if err != nil {
			t.Fatal(err)
		}
		mf := &manifest.Manifest{Config: cfg}
		if _, err := modelFromManifest(name, mf); err == nil {
			t.Errorf("loaded invalid config %s", content)
		}
		if _, err := readModelListConfig(mf); err == nil {
			t.Errorf("accepted invalid config %s for variant comparison", content)
		}
		got, err := describeModelRow(name, mf)
		if err != nil || got.Name != name.DisplayShortest() || got.Size != cfg.Size || got.Details.Family != "" || len(got.Capabilities) != 0 {
			t.Errorf("listing invalid config %s: %+v, %v", content, got, err)
		}
	}
}

func TestListModelsKeepsUnloadableModel(t *testing.T) {
	gin.SetMode(gin.TestMode)
	setTestHome(t, t.TempDir())
	createListedModelFromKV(t, "broken", map[string]any{"test.context_length": uint32(1024)}, "{{ .Prompt }}")

	mf, err := manifest.ParseNamedManifest(model.ParseName("broken"))
	if err != nil {
		t.Fatal(err)
	}
	var corrupted bool
	for _, layer := range mf.Layers {
		if layer.MediaType != "application/vnd.ollama.image.template" {
			continue
		}
		path, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte("{{ if }"), 0o644); err != nil {
			t.Fatal(err)
		}
		corrupted = true
	}
	if !corrupted {
		t.Fatal("no template layer to corrupt")
	}
	if _, err := GetModel("broken"); err == nil {
		t.Fatal("model still loads, so the listing is not being asked the question")
	}

	got := listedModel(t, "broken:latest")
	if got.Details.Family != "test" {
		t.Errorf("details = %+v, want the manifest config's family", got.Details)
	}
}

func createListedModelFromKV(t *testing.T, name string, kv map[string]any, tmpl string) {
	t.Helper()
	_, digest := createBinFile(t, kv, nil)
	createModelFromBlob(t, name, digest, tmpl)
}
