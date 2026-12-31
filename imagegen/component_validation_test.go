package imagegen

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/stretchr/testify/require"
)

func TestCopyJobLoRARespectsReserveAndExistingFiles(t *testing.T) {
	dir := t.TempDir()
	src, target := filepath.Join(dir, "source.gguf"), filepath.Join(dir, "copy.gguf")
	content := bytes.Repeat([]byte("test"), (1<<18)+1)
	putModel(t, src, content)
	require.ErrorIs(t, copyJobLoRA(WithDiskReserve(t.Context(), 1<<30), src, target), ErrInsufficientDiskSpace)
	require.NoFileExists(t, target)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	require.ErrorIs(t, copyJobLoRA(ctx, src, target), context.Canceled)
	require.NoFileExists(t, target)
	require.NoError(t, copyJobLoRA(t.Context(), src, target))
	require.NoError(t, os.WriteFile(src, content[:128], 0600))
	require.ErrorIs(t, copyJobLoRA(t.Context(), src, target), os.ErrExist)
	got, err := os.ReadFile(target)
	require.NoError(t, err)
	require.True(t, bytes.Equal(got, content))
}

// Bundle imports use the same header checks as independently selected files.
// Runner mocks elsewhere only need magic bytes.
func testImportProfile(t *testing.T, dir string) Profile {
	t.Helper()
	p := testProfile(t, dir)
	ggufFile, _ := writeGGUFTensorFixture(t, []string{"visual.patch_embed.proj.weight", "visual.merger.linear_fc2.weight"})
	data, err := os.ReadFile(ggufFile)
	require.NoError(t, err)
	putModel(t, p.DiffusionModel, data)
	putModel(t, p.TextEncoder, data)
	writeSafeFixture(t, p.VAE, []fixtureTensor{{"decoder.weight", "F16", []int64{1, 2}, make([]byte, 4)}})
	return p
}

func TestImportLocalSidecarChangedDuringVerification(t *testing.T) {
	path := filepath.Join(t.TempDir(), "style.safetensors")
	require.NoError(t, os.WriteFile(path, []byte("initial"), 0600))
	files := make(importSidecars)
	require.NoError(t, files.capture("LoRA", path))
	require.NoError(t, files.check())
	stamp := files[path].info.ModTime()
	require.NoError(t, os.Rename(path, path+".previous"))
	require.NoError(t, os.WriteFile(path, []byte("changed"), 0600))
	require.NoError(t, os.Chtimes(path, stamp, stamp))
	require.ErrorContains(t, files.check(), "changed during import")
	require.NoError(t, os.Remove(path))
	require.ErrorContains(t, files.check(), "changed during import")
}

func TestImportLocalComponentIdentityAndSize(t *testing.T) {
	root := t.TempDir()
	models := filepath.Join(root, "models")
	manifest := filepath.Join(root, ManifestName)
	p := testImportProfile(t, root)
	data, err := os.ReadFile(p.TextEncoder)
	require.NoError(t, err)
	p.VisionEncoder = p.TextEncoder
	b := Bundle{ID: "local-integrated", Profile: p, Components: []InstalledComponent{
		{Component: Component{Role: "diffusion_model", Size: int64(len(data)) + 1}, Path: p.DiffusionModel},
		{Component: Component{Role: "text_encoder", SHA256: digest(data)}, Path: p.TextEncoder},
		{Component: Component{Role: "vae"}, Path: p.VAE},
		{Component: Component{Role: "vision_encoder", SHA256: strings.Repeat("0", 64)}, Path: p.TextEncoder},
	}}
	try := func() (Bundle, error) {
		require.NoError(t, writeBundle(manifest, b))
		return ImportLocal(t.Context(), models, manifest)
	}
	_, err = try()
	require.ErrorContains(t, err, "component size mismatch")
	b.Components[0].Size = 0
	_, err = try()
	require.ErrorIs(t, err, errComponentChecksum)
	b.Components[3].SHA256 = digest(data)
	// The same claimed hash cannot authorize another file.
	b.Components[3].Path = filepath.Join(root, "unrelated.gguf")
	data[len(data)-1] ^= 1
	putModel(t, b.Components[3].Path, data)
	_, err = try()
	require.ErrorIs(t, err, errComponentChecksum)
	require.NoFileExists(t, filepath.Join(models, b.ID, ManifestName))
	b.Components[3].Path = p.TextEncoder
	got, err := try()
	require.NoError(t, err)
	require.True(t, got.Ready)
	require.Equal(t, int64(len(data)), got.Components[0].Size)
}

func TestImportLocalValidatesWeightsAndActiveAdapters(t *testing.T) {
	root := t.TempDir()
	p := testImportProfile(t, root)
	adapter := filepath.Join(root, "style.safetensors")
	writeSafeFixture(t, adapter, []fixtureTensor{
		{"x.lora_down.weight", "F16", []int64{1, 2}, make([]byte, 4)},
		{"x.lora_up.weight", "F16", []int64{2, 1}, make([]byte, 4)},
	})
	broken, size := writeGGUFTensorFixture(t, []string{"x.weight"})
	require.NoError(t, os.Truncate(broken, int64(size-1)))
	for _, tc := range []struct {
		name, base, lora, declared, wantErr string
		disabled                            bool
	}{
		{name: "adapter-as-base", base: adapter, wantErr: "diffusion_model"},
		{name: "truncated", base: broken, wantErr: "diffusion_model"},
		{name: "base-as-adapter", declared: p.VAE, wantErr: "lora"},
		{name: "unlisted-wrong-adapter", lora: p.VAE, wantErr: "LoRA"},
		{name: "missing-active", lora: "gone.safetensors", wantErr: "LoRA"},
		{name: "missing-disabled", lora: "gone.safetensors", disabled: true},
		{name: "relative-active", lora: "style.safetensors", declared: adapter},
	} {
		t.Run(tc.name, func(t *testing.T) {
			models := t.TempDir()
			b := Bundle{ID: tc.name, Profile: p, Components: []InstalledComponent{
				{Component: Component{Role: "diffusion_model"}, Path: p.DiffusionModel},
				{Component: Component{Role: "text_encoder"}, Path: p.TextEncoder},
				{Component: Component{Role: "vae"}, Path: p.VAE},
			}}
			if tc.base != "" {
				b.Components[0].Path = tc.base
			}
			if tc.declared != "" {
				b.Components = append(b.Components, InstalledComponent{Component: Component{Role: "lora"}, Path: tc.declared})
			}
			if tc.lora != "" {
				b.Profile.LoRAs = []LoRA{{Path: tc.lora, Scale: 1}}
				if tc.disabled {
					b.Profile.LoRAs[0].Scale = 0
				}
			}
			if tc.wantErr != "" {
				// A later invalid component must fail before streaming the
				// first large file for checksum verification.
				b.Components[0].SHA256 = strings.Repeat("0", 64)
			}
			manifest := filepath.Join(root, ManifestName)
			require.NoError(t, writeBundle(manifest, b))
			got, err := ImportLocal(t.Context(), models, manifest)
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				require.NotErrorIs(t, err, errComponentChecksum)
				require.NoFileExists(t, filepath.Join(models, b.ID, ManifestName))
				return
			}
			require.NoError(t, err)
			require.True(t, got.Ready)
			require.Equal(t, filepath.Join(root, tc.lora), got.Profile.LoRAs[0].Path)
		})
	}
}

func TestImportLocalRelativeProfileFiles(t *testing.T) {
	root, models := t.TempDir(), t.TempDir()
	p := testImportProfile(t, root)
	b := Bundle{ID: MOSSRecipeID, Profile: p, Components: []InstalledComponent{
		{Component: Component{Role: "diffusion_model"}, Path: p.DiffusionModel},
		{Component: Component{Role: "text_encoder"}, Path: p.TextEncoder},
		{Component: Component{Role: "vae"}, Path: p.VAE},
	}}
	manifest := filepath.Join(root, ManifestName)
	try := func() (Bundle, error) {
		require.NoError(t, writeBundle(manifest, b))
		return ImportLocal(t.Context(), models, manifest)
	}
	b.Profile.Tokenizer = "tokenizer.json"
	_, err := try()
	require.ErrorContains(t, err, "tokenizer")
	tokenizer := filepath.Join(root, b.Profile.Tokenizer)
	putModel(t, tokenizer, []byte(`{"model":{}}`))
	adapter := filepath.Join(root, "edit.safetensors")
	writeSafeFixture(t, adapter, []fixtureTensor{
		{"x.lora_A", "F16", []int64{1, 2}, make([]byte, 4)},
		{"x.lora_B", "F16", []int64{2, 1}, make([]byte, 4)},
	}, map[string]string{"adapter_config": `{"format":"moss-edit-lora","format_version":1,"modules":{"x":{"rank":1}}}`})
	b.Profile.LoRAs = []LoRA{{Path: "edit.safetensors", Scale: 1}}
	_, err = try()
	require.ErrorContains(t, err, "dedicated slot")
	b.Profile.LoRAs = nil
	b.Profile.MOSSEditLoRA = &LoRA{Path: "edit.safetensors", Scale: 1}
	got, err := try()
	require.NoError(t, err)
	installed, err := readBundle(filepath.Join(got.Directory, ManifestName))
	require.NoError(t, err)
	require.Equal(t, tokenizer, installed.Profile.Tokenizer)
	require.Equal(t, adapter, installed.Profile.MOSSEditLoRA.Path)

	b.ID, b.Profile = "local-image", p
	b.Profile.VisionEncoder = "edit.safetensors"
	_, err = try()
	require.ErrorContains(t, err, "vision_encoder")
	textOnly, _ := writeGGUFTensorFixture(t, []string{"layer.weight"})
	b.Components[1].Path = textOnly
	b.Profile.TextEncoder = textOnly
	b.Profile.VisionEncoder = textOnly
	_, err = try()
	require.ErrorContains(t, err, "embedded vision tower")
	b.Profile.VisionEncoder = filepath.Base(p.TextEncoder)
	got, err = try()
	require.NoError(t, err)
	require.Equal(t, p.TextEncoder, got.Profile.VisionEncoder)
}

func TestMiniMaxRecipeFollowsMovedEmbeddedTower(t *testing.T) {
	p := DefaultProfile(MiniMaxH3RecipeID)
	p.TextEncoder = filepath.Join(t.TempDir(), "old.gguf")
	p.VisionEncoder = p.TextEncoder
	moved := filepath.Join(t.TempDir(), "moved.gguf")
	b := Bundle{ID: MiniMaxH3RecipeID, RecipeID: MiniMaxH3RecipeID, Profile: p,
		Components: []InstalledComponent{{Component: Component{Role: "text_encoder"}, Path: moved}}}
	bindProfile(&b)
	require.Equal(t, moved, b.Profile.VisionEncoder)
	projector := filepath.Join(t.TempDir(), "projector.gguf")
	b.Components = append(b.Components, InstalledComponent{Component: Component{Role: "vision_encoder"}, Path: projector})
	bindProfile(&b)
	require.Equal(t, projector, b.Profile.VisionEncoder)
}

func TestInspectGGUFAdapterRole(t *testing.T) {
	for _, tc := range []struct {
		name           string
		kv             gguftest.KV
		baseOK, loraOK bool
	}{
		{"ordinary", gguftest.KV{"general.type": "model"}, true, false},
		{"adapter", gguftest.KV{"general.type": "adapter", "adapter.type": "lora"}, false, true},
		{"legacy", gguftest.KV{"adapter.type": "lora"}, false, true},
		{"other", gguftest.KV{"general.type": "adapter", "adapter.type": "unknown"}, false, false},
		{"partial", gguftest.KV{"adapter.type": "lora", "split.count": uint16(2)}, false, false},
		{"partial index", gguftest.KV{"split.no": uint16(1)}, false, false},
		{"wrong total", gguftest.KV{"split.tensors.count": int32(3)}, false, false},
		{"conflicting split alias", gguftest.KV{"adapter.type": "lora", "split.count": uint16(1), "sd.split.count": uint16(2)}, false, false},
		{"malformed split", gguftest.KV{"adapter.type": "lora", "split.count": "two"}, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "component.gguf")
			f, err := os.Create(path)
			require.NoError(t, err)
			tc.kv["general.architecture"] = "sd"
			err = gguftest.Write(f, tc.kv, []*gguftest.Tensor{
				{Name: "unet.proj.lora_a", Type: gguf.TensorTypeF32, Shape: []uint64{1, 1}, WriterTo: bytes.NewReader(make([]byte, 4))},
				{Name: "unet.proj.lora_b", Type: gguf.TensorTypeF32, Shape: []uint64{1, 1}, WriterTo: bytes.NewReader(make([]byte, 4))},
			})
			require.NoError(t, f.Close())
			require.NoError(t, err)
			for role, want := range map[string]bool{"diffusion_model": tc.baseOK, "lora": tc.loraOK} {
				got, err := InspectLocalComponent(path, role)
				require.NoError(t, err)
				require.Equal(t, want, got.Compatibility == "supported", "%s: %s", role, got.Hint)
			}
		})
	}
}

func TestInspectSafeTensorLoRAIsNotABaseComponent(t *testing.T) {
	path := filepath.Join(t.TempDir(), "adapter.safetensors")
	writeSafeFixture(t, path, []fixtureTensor{
		{"model.visual.patch_embed.proj.lora_A.weight", "F16", []int64{1, 2}, make([]byte, 4)},
		{"model.visual.patch_embed.proj.lora_B.weight", "F16", []int64{2, 1}, make([]byte, 4)},
		{"model.visual.merger.linear_fc2.lora_down.weight", "F16", []int64{1, 2}, make([]byte, 4)},
		{"model.visual.merger.linear_fc2.lora_up.weight", "F16", []int64{2, 1}, make([]byte, 4)},
		{"model.visual.merger.linear_fc2.alpha", "F32", []int64{1}, make([]byte, 4)},
	})
	for _, role := range []string{"diffusion_model", "text_encoder", "vision_encoder", "vae", "lora"} {
		got, err := InspectLocalComponent(path, role)
		require.NoError(t, err)
		require.Equal(t, role == "lora", got.Compatibility == "supported", role)
		require.False(t, got.SupportsEditing)
	}
}

func TestInspectVisionRequiresWeights(t *testing.T) {
	for _, tc := range []struct {
		patch, merger string
		ok            bool
	}{
		{"visual.patch_embed.proj.weight", "visual.merger.mlp.2.weight", true},
		{"model.visual.patch_embed.proj.bias", "model.visual.merger.linear_fc2.weight", false},
		{"visual.patch_embed.proj.weight", "visual.merger.linear_fc2.weight_scale", false},
		{"visual.patch_embed.proj.weight", "visual.merger.mlp.20.weight", false},
	} {
		ggufPath, _ := writeGGUFTensorFixture(t, []string{tc.patch, tc.merger})
		safePath := filepath.Join(t.TempDir(), "encoder.safetensors")
		writeSafeFixture(t, safePath, []fixtureTensor{
			{tc.patch, "F16", []int64{2}, make([]byte, 4)},
			{tc.merger, "F16", []int64{2}, make([]byte, 4)},
		})
		for _, path := range []string{ggufPath, safePath} {
			got, err := InspectLocalComponent(path, "text_encoder")
			require.NoError(t, err)
			require.Equal(t, "supported", got.Compatibility)
			require.Equal(t, tc.ok, got.SupportsEditing, "%s %s", tc.patch, tc.merger)
		}
	}
}

func TestInspectAdapterChecksFullTensorLayout(t *testing.T) {
	const a = "\"x.lora_A.weight\":{\"dtype\":\"F16\",\"shape\":[1,2],\"data_offsets\":[0,4]}"
	const b = "\"x.lora_B.weight\":{\"dtype\":\"F16\",\"shape\":[2,1],\"data_offsets\":[4,8]}"
	for name, pair := range map[string]string{
		"duplicate":    a + "," + a + "," + b,
		"overlap":      a + "," + strings.Replace(b, "[4,8]", "[2,6]", 1),
		"shape":        strings.Replace(a, "[1,2]", "[1,3]", 1) + "," + b,
		"zero columns": strings.Replace(strings.Replace(a, "[1,2]", "[1,0]", 1), "[0,4]", "[0,0]", 1) + "," + b,
		"orphan up":    a + "," + b + "," + strings.Replace(strings.Replace(b, "x.", "y.", 1), "[4,8]", "[8,12]", 1),
	} {
		t.Run(name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "adapter.safetensors")
			header := []byte("{" + pair + "}")
			require.True(t, json.Valid(header))
			data := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
			putModel(t, path, append(append(data, header...), make([]byte, 12)...))
			got, err := InspectLocalComponent(path, "lora")
			if err == nil && got.Compatibility == "supported" {
				t.Fatal("malformed adapter accepted")
			}
		})
	}
}

func TestLoRALibraryRequiresConsistentRecord(t *testing.T) {
	root := t.TempDir()
	id := strings.Repeat("a", 64)
	dir := filepath.Join(root, "loras", id)
	path := filepath.Join(dir, "adapter.safetensors")
	require.NoError(t, os.MkdirAll(dir, 0700))
	writeSafeFixture(t, path, []fixtureTensor{
		{"x.lora_down.weight", "F16", []int64{1, 2}, make([]byte, 4)},
		{"x.lora_up.weight", "F16", []int64{2, 1}, make([]byte, 4)},
	})
	st, err := os.Stat(path)
	require.NoError(t, err)
	manifest := filepath.Join(dir, loraManifestName)
	asset := LoRAAsset{ID: id, SHA256: id, Filename: "test.safetensors", Path: path, Size: st.Size()}
	require.NoError(t, writeLoRAAsset(manifest, asset))
	list, err := LoRALibrary(root)
	require.NoError(t, err)
	require.Len(t, list, 1)
	require.True(t, list[0].Ready)
	record, err := json.Marshal(asset)
	require.NoError(t, err)
	for _, bad := range []string{string(record) + " {}", string(record) + strings.Repeat(" ", 65536), strings.Replace(string(record), "\"sha256\":\""+id, "\"sha256\":\""+strings.Repeat("b", 64), 1)} {
		require.NoError(t, os.WriteFile(manifest, []byte(bad), 0600))
		list, err := LoRALibrary(root)
		require.NoError(t, err)
		require.Empty(t, list)
	}
	asset.Name = strings.Repeat("n", 65536)
	require.Error(t, writeLoRAAsset(manifest, asset))
}
