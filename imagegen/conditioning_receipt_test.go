package imagegen

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestConditioningManagedRecipeComponents(t *testing.T) {
	root := t.TempDir()
	library := conditioningLibrary(root)
	for _, recipe := range Recipes() {
		for _, c := range recipe.Components {
			path := filepath.Join(root, recipe.ID, c.Role, filepath.Base(c.Filename))
			switch c.Role {
			case "text_encoder", "vision_encoder", "tokenizer", "lora":
				got := library.component(path, c.Size)
				require.NotNil(t, got, path)
				require.Equal(t, c, got.Component)
				require.Equal(t, path, got.Path)
				require.Nil(t, library.component(path, c.Size-1))
				require.Nil(t, library.component(filepath.Join(root, "imported", c.Role, filepath.Base(c.Filename)), c.Size))
			default:
				require.Nil(t, library.component(path, c.Size))
			}
		}
	}
	for _, id := range []string{"", strings.Repeat("a", 63), strings.Repeat("g", 64), strings.Repeat("a", 65)} {
		require.Nil(t, library.component(filepath.Join(root, "loras", id, "adapter.gguf"), 1024))
	}
}

func conditioningTestAdapter(t testing.TB, modelsDir string, bytes int) InstalledComponent {
	t.Helper()
	data := make([]byte, bytes)
	data[0] = 1
	digest := conditioningDigestString(data)
	path := filepath.Join(modelsDir, "loras", digest, "adapter.safetensors")
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
	require.NoError(t, os.WriteFile(path, data, 0600))
	c := InstalledComponent{Component: Component{Role: "lora", Size: int64(bytes), SHA256: digest}, Path: path}
	file, err := os.Open(path)
	require.NoError(t, err)
	info, err := file.Stat()
	require.NoError(t, err)
	stamp, reliable := conditioningFileStamp(file, info)
	require.NoError(t, file.Close())
	if !reliable {
		t.Skip("no stable file identity")
	}
	require.NoError(t, writeReceipt(c, info))
	require.Eventually(t, func() bool { return conditioningStampCanReuse(stamp) }, 3*time.Second, 10*time.Millisecond)
	return c
}

func TestConditioningColdManagedAdapter(t *testing.T) {
	config := Config{WorkDir: t.TempDir(), ModelsDir: t.TempDir(), ConditioningCacheMiB: 32}
	base := filepath.Join(config.ModelsDir, "model")
	putModel(t, base, []byte("base"))
	c := conditioningTestAdapter(t, config.ModelsDir, 2<<20)
	profile := Profile{DiffusionModel: base, TextEncoder: base, VAE: base, LoRAs: []LoRA{{Path: c.Path, Scale: 1}}}
	request := Request{loraDir: filepath.Dir(c.Path)}
	fingerprint := func(expectRead bool) string {
		t.Helper()
		forgetConditioningDigest(c.Path)
		read := false
		env, err := conditioningCacheEnvironment(t.Context(), config, profile, request, "test", func(p Progress) {
			if p.Current == 2 {
				read = true
			}
		})
		require.NoError(t, err)
		require.Equal(t, expectRead, read)
		return envValue(env, "WILDIMAGE_CONDITION_NAMESPACE")
	}
	key := fingerprint(false)
	require.Len(t, key, 64)
	// A missing sidecar must fall back to the actual bytes, producing
	// exactly the same cache namespace as the receipt path.
	require.NoError(t, os.Remove(c.Path+".verified.json"))
	require.Equal(t, key, fingerprint(true))
	// Even when a verified library adapter exists, the child may be
	// reading different content from a per-job alias instead.
	request.loraDir, request.loraAliases = t.TempDir(), true
	putModel(t, filepath.Join(request.loraDir, jobLoRAName(0, c.Path)), make([]byte, c.Size))
	require.NotEqual(t, key, fingerprint(true))
}

func BenchmarkConditioningColdManagedAdapter(b *testing.B) {
	config := Config{WorkDir: b.TempDir(), ModelsDir: b.TempDir(), ConditioningCacheMiB: 32}
	base := filepath.Join(config.ModelsDir, "model")
	require.NoError(b, os.WriteFile(base, []byte("base"), 0600))
	c := conditioningTestAdapter(b, config.ModelsDir, 32<<20)
	profile := Profile{DiffusionModel: base, TextEncoder: base, VAE: base, LoRAs: []LoRA{{Path: c.Path, Scale: 1}}}
	request := Request{loraDir: filepath.Dir(c.Path)}
	index := filepath.Join(config.WorkDir, conditioningDigestMemoName)
	var hashed int
	for b.Loop() {
		// First use in a new process with an empty persistent digest index.
		forgetConditioningDigest(c.Path)
		if err := os.Remove(index); err != nil && !errors.Is(err, os.ErrNotExist) {
			b.Fatal(err)
		}
		_, err := conditioningCacheEnvironment(b.Context(), config, profile, request, "test", func(p Progress) {
			if p.Current == p.Total && p.Total == 32 {
				hashed += p.Total
			}
		})
		if err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(hashed)/float64(b.N), "MiB-hashed/op")
}
