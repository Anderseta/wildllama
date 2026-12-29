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
