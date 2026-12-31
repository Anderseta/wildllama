package imagegen

import (
	"bytes"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestBundleProfileLayering(t *testing.T) {
	defaults := DefaultProfile(MiniMaxH3RecipeID)
	legacy, err := json.Marshal(Profile{})
	require.NoError(t, err)
	for _, input := range []json.RawMessage{nil, legacy, []byte("null"), []byte("{}")} {
		got, err := bundleProfile(input, MiniMaxH3RecipeID)
		require.NoError(t, err)
		require.Equal(t, defaults, got)
	}
	got, err := bundleProfile([]byte(`{"steps":10,"height":768,"max_ram_mib":2048,"vram_reserve_mib":0,"flash_attention":false}`), MiniMaxH3RecipeID)
	require.NoError(t, err)
	require.Equal(t, 10, got.Steps)
	require.Empty(t, got.Sigmas)
	require.Equal(t, 768, got.Height)
	require.Equal(t, defaults.Width, got.Width)
	require.Equal(t, 2048, got.MaxRAMMiB)
	require.Zero(t, got.VRAMReserveMiB)
	require.False(t, got.FlashAttention)
	require.True(t, got.OffloadToCPU)
	got, err = bundleProfile([]byte(`{"cfg_scale":0,"offload_to_cpu":false}`), MiniMaxH3RecipeID)
	require.NoError(t, err)
	require.Zero(t, got.CFGScale)
	require.False(t, got.OffloadToCPU)
	require.Equal(t, defaults.Sigmas, got.Sigmas)
}

func TestImportedProfileCatalogTracksSidecars(t *testing.T) {
	source, models := t.TempDir(), t.TempDir()
	p := testImportProfile(t, source)
	manifest := filepath.Join(source, ManifestName)
	adapter := filepath.Join(source, "style.safetensors")
	projector := filepath.Join(source, "projector.gguf")
	tokenizer := filepath.Join(source, "words.json")
	writeSafeFixture(t, adapter, []fixtureTensor{
		{"x.lora_down.weight", "F16", []int64{1, 2}, make([]byte, 4)},
		{"x.lora_up.weight", "F16", []int64{2, 1}, make([]byte, 4)},
	})
	data, err := os.ReadFile(p.TextEncoder)
	require.NoError(t, err)
	putModel(t, projector, data)
	putModel(t, tokenizer, []byte(`{"model":{}}`))
	raw, err := json.Marshal(map[string]any{
		"id": "local",
		"components": []InstalledComponent{
			{Component: Component{Role: "diffusion_model"}, Path: p.DiffusionModel},
			{Component: Component{Role: "text_encoder"}, Path: p.TextEncoder},
			{Component: Component{Role: "vae"}, Path: p.VAE},
		},
		"profile": map[string]any{
			"vision_encoder": "projector.gguf", "tokenizer": "words.json",
			"loras": []LoRA{{Path: "style.safetensors", Scale: 0.6}, {Path: "disabled.safetensors"}},
		},
	})
	require.NoError(t, err)
	putModel(t, manifest, raw)
	b, err := ImportLocal(t.Context(), models, manifest)
	require.NoError(t, err)
	require.True(t, b.Ready)
	require.Len(t, b.Profile.LoRAs, 2)
	require.Equal(t, adapter, b.Profile.LoRAs[0].Path)
	require.Equal(t, 0.6, b.Profile.LoRAs[0].Scale)
	read := func() Bundle {
		bundles, _, err := Catalog(models)
		require.NoError(t, err)
		require.Len(t, bundles, 1)
		return bundles[0]
	}
	for path, role := range map[string]string{tokenizer: "tokenizer", projector: "vision_encoder", adapter: "LoRA"} {
		require.NoError(t, os.Rename(path, path+".missing"))
		missing := read()
		require.False(t, missing.Ready)
		require.Contains(t, strings.Join(missing.Missing, "; "), role)
		require.NoError(t, os.Rename(path+".missing", path))
		repaired := read()
		require.True(t, repaired.Ready)
		require.Equal(t, b.Profile.LoRAs, repaired.Profile.LoRAs)
	}
	// Valid base weights cannot silently replace a profile-only adapter.
	require.NoError(t, os.Rename(adapter, adapter+".valid"))
	writeSafeFixture(t, adapter, []fixtureTensor{{"decoder.weight", "F16", []int64{1, 2}, make([]byte, 4)}})
	require.Contains(t, strings.Join(read().Missing, "; "), "LoRA")
	_, err = ImportLocal(t.Context(), t.TempDir(), manifest)
	require.ErrorContains(t, err, "LoRA")
}

func TestLoRAInstallRejectsReplacementAfterHash(t *testing.T) {
	root := t.TempDir()
	source := filepath.Join(root, "style.safetensors")
	writeSafeFixture(t, source, []fixtureTensor{
		{"x.lora_down.weight", "F16", []int64{1, 2}, make([]byte, 4)},
		{"x.lora_up.weight", "F16", []int64{2, 1}, make([]byte, 4)},
	})
	data, err := os.ReadFile(source)
	require.NoError(t, err)
	c := Component{Repo: "example/lora", Revision: strings.Repeat("a", 40), Filename: "style.safetensors", SHA256: digest(data), Size: int64(len(data))}
	stage := filepath.Join(root, "loras", ".incoming-"+c.SHA256, "adapter.safetensors")
	putModel(t, stage+".part", data)
	asset, err := installLoRA(t.Context(), root, c, func(p DownloadProgress) {
		if p.Phase == "completed" {
			original, err := os.Stat(stage)
			require.NoError(t, err)
			other := bytes.Clone(data)
			other[len(other)-1] ^= 1
			require.NoError(t, os.Rename(stage, stage+".old"))
			putModel(t, stage, other)
			require.NoError(t, os.Chtimes(stage, original.ModTime(), original.ModTime().Add(-time.Second)))
		}
	}, http.DefaultClient, "")
	require.ErrorContains(t, err, "changed after verification")
	require.False(t, asset.Ready)
	require.NoDirExists(t, filepath.Join(root, "loras", c.SHA256))
	require.NoFileExists(t, filepath.Join(filepath.Dir(stage), loraManifestName))
}

func TestCatalogChecksActiveImportedLoRAAfterSameSizeReplacement(t *testing.T) {
	root, models := t.TempDir(), t.TempDir()
	p := testImportProfile(t, root)
	path := filepath.Join(root, "adapter.safetensors")
	writeSafeFixture(t, path, []fixtureTensor{
		{"x.lora_down.weight", "F16", []int64{1, 2}, make([]byte, 4)},
		{"x.lora_up.weight", "F16", []int64{2, 1}, make([]byte, 4)},
	})
	p.LoRAs = []LoRA{{Path: path, Scale: 1}}
	b := Bundle{ID: "local", Profile: p, Components: []InstalledComponent{
		{Component: Component{Role: "diffusion_model"}, Path: p.DiffusionModel},
		{Component: Component{Role: "text_encoder"}, Path: p.TextEncoder},
		{Component: Component{Role: "vae"}, Path: p.VAE},
		{Component: Component{Role: "lora"}, Path: path},
	}}
	manifest := filepath.Join(root, ManifestName)
	require.NoError(t, writeBundle(manifest, b))
	_, err := ImportLocal(t.Context(), models, manifest)
	require.NoError(t, err)
	data, err := os.ReadFile(path)
	require.NoError(t, err)
	require.NoError(t, os.Rename(path, path+".original"))
	putModel(t, path, bytes.Replace(data, []byte("lora_down"), []byte("not_a_key"), 1))
	got, _, err := Catalog(models)
	require.NoError(t, err)
	require.Len(t, got, 1)
	require.False(t, got[0].Ready)
	require.Contains(t, strings.Join(got[0].Missing, "; "), "LoRA")
}

func TestConditioningCacheUsesStagedAdaptersAfterLibraryReplacement(t *testing.T) {
	root := t.TempDir()
	p := testProfile(t, root)
	cfg := Config{WorkDir: filepath.Join(root, "work"), ConditioningCacheMiB: 128}
	a := LoRA{Path: filepath.Join(root, "a.gguf"), Scale: 1}
	b := LoRA{Path: filepath.Join(root, "b.gguf"), Scale: -0.25}
	p.LoRAs = []LoRA{a, {Path: "disabled"}, b}
	putModel(t, a.Path, modelBytes())
	putModel(t, b.Path, modelBytes())
	key := func(req Request) string {
		t.Helper()
		env, err := conditioningCacheEnvironment(t.Context(), cfg, p, req, "native")
		require.NoError(t, err)
		return envValue(env, "WILDIMAGE_CONDITION_NAMESPACE")
	}
	stage := func() Request {
		t.Helper()
		job := t.TempDir()
		_, err := prepareLoRAs(t.Context(), p.LoRAs, job)
		require.NoError(t, err)
		return Request{loraDir: filepath.Join(job, "loras"), loraAliases: true}
	}
	original := key(Request{})
	require.NotEmpty(t, original)
	first := stage()
	require.Equal(t, original, key(first))
	require.NoError(t, os.Rename(b.Path, b.Path+".old"))
	other := modelBytes()
	other[len(other)-1] ^= 1
	putModel(t, b.Path, other)
	replacement := key(Request{})
	require.NotEqual(t, original, replacement)
	require.Equal(t, original, key(first))
	require.Equal(t, replacement, key(stage()))
	require.NoError(t, os.Remove(filepath.Join(first.loraDir, "lora-1.gguf")))
	_, err := conditioningCacheEnvironment(t.Context(), cfg, p, first, "native")
	require.ErrorIs(t, err, os.ErrNotExist)
}

func TestImageManifestRejectsCaseDuplicateLoRAOnWindows(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("case-insensitive Windows model paths")
	}
	path := filepath.Join(t.TempDir(), ManifestName)
	b := Bundle{ID: "local", Components: []InstalledComponent{
		{Component: Component{Role: "diffusion_model"}, Path: "model.gguf"},
		{Component: Component{Role: "text_encoder"}, Path: "encoder.gguf"},
		{Component: Component{Role: "vae"}, Path: "vae.safetensors"},
		{Component: Component{Role: "lora"}, Path: "style.safetensors"},
		{Component: Component{Role: "lora"}, Path: "STYLE.safetensors"},
	}}
	require.NoError(t, writeBundle(path, b))
	_, err := readBundle(path)
	require.ErrorContains(t, err, "duplicate image LoRA")
}
