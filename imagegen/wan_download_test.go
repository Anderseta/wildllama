package imagegen

import (
	"context"
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestWanPackageResumesAndReusesExactLocalComponents(t *testing.T) {
	root := t.TempDir()
	ext := filepath.Join(root, "custom.gguf")
	weights := []byte("GGUF78901234567890")
	tokens := []byte(`["accelerating","zooms"]`)
	require.NoError(t, os.WriteFile(ext, weights, 0600))
	component := func(role, file string, data []byte) Component {
		return Component{Role: role, Repo: "wan/test", Revision: "revision", Filename: file, Size: int64(len(data)), SHA256: fmt.Sprintf("%x", sha256.Sum256(data))}
	}
	components := []Component{component("text_encoder", "model.gguf", weights), component("wan_vocabulary", "words.json", tokens)}
	dir := filepath.Join(root, "videos", WanI2VPackageID)
	require.NoError(t, os.MkdirAll(dir, 0700))
	require.NoError(t, os.WriteFile(filepath.Join(dir, "words.json.part"), tokens[:4], 0600))
	requests := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		if r.URL.Path != "/wan/test/resolve/revision/words.json" || r.Header.Get("Range") != "bytes=4-" {
			http.Error(w, "unexpected request", 400)
			return
		}
		w.Header().Set("Content-Range", fmt.Sprintf("bytes 4-%d/%d", len(tokens)-1, len(tokens)))
		w.WriteHeader(206)
		_, _ = w.Write(tokens[4:])
	}))
	defer srv.Close()
	for i := 0; i < 2; i++ {
		paths, err := downloadVideoPackage(context.Background(), root, WanI2VPackageID, map[string]string{"text_encoder": ext}, components, srv.Client(), srv.URL, nil)
		require.NoError(t, err)
		require.Equal(t, ext, paths["text_encoder"])
		require.NoFileExists(t, filepath.Join(dir, "model.gguf"))
		require.NoError(t, validateWanVocabulary(paths["wan_vocabulary"]))
	}
	require.Equal(t, 1, requests)
	file := InstalledComponent{Component: components[1], Path: filepath.Join(dir, "words.json")}
	require.True(t, file.RecordedDownload())
	file.SHA256 = "another-source"
	require.False(t, file.RecordedDownload())
	require.Len(t, VideoPackageFiles(root), len(wanComponents())+len(MiniMaxVideoComponents())+1)
	published := wanComponents()
	require.Len(t, published, 5)
	for _, c := range published {
		if c.Role == "vision_encoder" {
			require.Equal(t, "olivv-cs/wan_nsfw_clip_vision_h", c.Repo)
			require.Equal(t, int64(3944517804), c.Size)
		}
		if c.Role == "text_encoder" {
			require.Contains(t, c.Filename, "fp8_e4m3fn_scaled")
		}
	}
}

func TestMiniMaxTinyResumesOnlyDiffusionAndSharesVerifiedFiles(t *testing.T) {
	root := t.TempDir()
	normal, tiny := MiniMaxVideoComponents(), MiniMaxVideoComponentsFor(MiniMaxTinyPackageID)
	require.Equal(t, normal[1:], tiny[1:])
	require.Equal(t, int64(10864054296), tiny[0].Size)
	require.Equal(t, "3749372e7f2c248dc282b2396d0e79fb193237650cc5897c293a68e946fe6687", tiny[0].SHA256)
	require.Contains(t, tiny[0].Filename, "_h3tiny17b_w4a8_mixed.")
	require.Empty(t, MiniMaxVideoComponentsFor("unknown"))

	// Keep the production names and layout, with small deterministic payloads.
	fixture := filepath.Join(root, "tiny.safetensors")
	writeSafeFixture(t, fixture, []fixtureTensor{{name: "weight", dtype: "U8", shape: []int64{1}, data: []byte{7}}})
	weights, err := os.ReadFile(fixture)
	require.NoError(t, err)
	for i, c := range tiny {
		data := weights
		if c.Role == "text_encoder" {
			data = []byte("GGUF78901234567890")
		}
		tiny[i].Size = int64(len(data))
		tiny[i].SHA256 = fmt.Sprintf("%x", sha256.Sum256(data))
		path := VideoComponentPath(root, MiniMaxVideoPackageID, normal[i])
		require.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
		if i == 0 {
			data = []byte("original")
		}
		require.NoError(t, os.WriteFile(path, data, 0600))
	}
	target := VideoComponentPath(root, MiniMaxTinyPackageID, tiny[0])
	require.NoError(t, os.MkdirAll(filepath.Dir(target), 0700))
	require.NoError(t, os.WriteFile(target+".part", weights[:8], 0600))
	requests := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		if r.URL.Path != "/"+tiny[0].Repo+"/resolve/"+tiny[0].Revision+"/"+tiny[0].Filename || r.Header.Get("Range") != "bytes=8-" {
			http.Error(w, "unexpected download", 400)
			return
		}
		w.Header().Set("Content-Range", fmt.Sprintf("bytes 8-%d/%d", len(weights)-1, len(weights)))
		w.WriteHeader(http.StatusPartialContent)
		_, _ = w.Write(weights[8:])
	}))
	defer srv.Close()
	for range 2 {
		paths, err := downloadVideoPackage(context.Background(), root, MiniMaxTinyPackageID, nil, tiny, srv.Client(), srv.URL, nil)
		require.NoError(t, err)
		require.Equal(t, target, paths["diffusion"])
		for _, c := range tiny[1:] {
			require.Equal(t, VideoComponentPath(root, MiniMaxVideoPackageID, c), paths[c.Role])
		}
	}
	require.Equal(t, 1, requests)
	original, err := os.ReadFile(VideoComponentPath(root, MiniMaxVideoPackageID, normal[0]))
	require.NoError(t, err)
	require.Equal(t, "original", string(original))
	require.NoFileExists(t, target+".part")
}
