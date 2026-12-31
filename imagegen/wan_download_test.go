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

func TestMiniMaxVideoPackageRemainingPerVolume(t *testing.T) {
	root := t.TempDir()
	const pkg = MiniMaxTinyPackageID
	files := MiniMaxVideoComponentsFor(pkg)
	for i := range files {
		files[i].Size = 16
	}
	// Eight diffusion bytes and sixteen audio VAE bytes are still missing.
	// The encoder is shared, and the video VAE only needs verification.
	putModel(t, VideoComponentPath(root, pkg, files[0])+".part", make([]byte, 8))
	putModel(t, SharedMiniMaxEncoder(root), make([]byte, 16))
	putModel(t, VideoComponentPath(root, pkg, files[2])+".part", make([]byte, 16))
	configured := map[string]string{"text_encoder": filepath.Join(root, "moved.gguf")}
	for i, want := range []int64{8, 0, 0, 16} {
		c := files[i]
		remaining, local := VideoComponentRemaining(root, pkg, c, configured[c.Role])
		require.Equal(t, want, remaining, c.Role)
		require.Equal(t, c.Role == "text_encoder", local, c.Role)
	}

	ctx := WithDiskReserve(t.Context(), 1)
	check := func(free uint64, volume func(string) (string, error)) error {
		return checkVideoPackageSpace(ctx, root, pkg, configured, files, volume, func(string) (uint64, error) {
			return (1 << 20) + free, nil
		})
	}
	require.NoError(t, check(24, DiskFilesystem))
	require.ErrorIs(t, check(23, DiskFilesystem), ErrInsufficientDiskSpace)
	separate := func(path string) (string, error) { return filepath.Dir(path), nil }
	require.NoError(t, check(16, separate))
	require.ErrorIs(t, check(15, separate), ErrInsufficientDiskSpace)
}

func TestMiniMaxVideoEncoderFallbackAndCancellation(t *testing.T) {
	root := t.TempDir()
	data := modelBytes()
	c := miniMaxVideoEncoder()
	c.Size, c.SHA256 = int64(len(data)), digest(data)
	custom := filepath.Join(root, "custom.gguf")
	shared := SharedMiniMaxEncoder(root)
	target := VideoComponentPath(root, MiniMaxTinyPackageID, c)
	putModel(t, shared, data)
	client := &http.Client{Transport: testRoundTrip(func(*http.Request) (*http.Response, error) {
		return nil, fmt.Errorf("unexpected network request")
	})}
	install := func(ctx context.Context, configured string, progress func(DownloadProgress)) (map[string]string, error) {
		return downloadVideoPackage(ctx, root, MiniMaxTinyPackageID, map[string]string{c.Role: configured}, []Component{c}, client, "https://test.invalid", progress)
	}
	for _, missing := range []string{custom, target} {
		paths, err := install(t.Context(), missing, nil)
		require.NoError(t, err)
		require.Equal(t, shared, paths[c.Role])
	}
	putModel(t, custom, data)
	paths, err := install(t.Context(), custom, nil)
	require.NoError(t, err)
	require.Equal(t, custom, paths[c.Role])

	// A matching header and size alone cannot authorize reuse.
	data[22] ^= 1
	putModel(t, custom, data)
	paths, err = install(t.Context(), custom, nil)
	require.NoError(t, err)
	require.Equal(t, shared, paths[c.Role])
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	paths, err = install(ctx, custom, func(p DownloadProgress) {
		require.Equal(t, "verifying", p.Phase)
		require.Zero(t, p.Completed)
		cancel()
	})
	require.ErrorIs(t, err, context.Canceled)
	require.Nil(t, paths)
	require.NoFileExists(t, target)

	// The configured path may itself be the default location. A stale
	// managed file must not hide an intact image pipeline's encoder.
	putModel(t, target, data)
	paths, err = install(t.Context(), target, nil)
	require.NoError(t, err)
	require.Equal(t, shared, paths[c.Role])
	unchanged, err := os.ReadFile(target)
	require.NoError(t, err)
	require.Equal(t, data, unchanged)
	require.NoError(t, os.Remove(shared))
	paths, err = install(t.Context(), target, nil)
	require.ErrorIs(t, err, errComponentChecksum)
	require.Nil(t, paths)
}

func TestMiniMaxVideoPackageRejectsLateReplacement(t *testing.T) {
	for _, managed := range []bool{false, true} {
		t.Run(fmt.Sprintf("managed=%v", managed), func(t *testing.T) {
			root := t.TempDir()
			data := modelBytes()
			first := miniMaxVideoEncoder()
			first.Size, first.SHA256 = int64(len(data)), digest(data)
			second := first
			second.Role, second.Filename = "vae", "vae.gguf"
			path := SharedMiniMaxEncoder(root)
			if managed {
				path = VideoComponentPath(root, MiniMaxTinyPackageID, first)
			}
			putModel(t, path, data)
			putModel(t, VideoComponentPath(root, MiniMaxTinyPackageID, second), data)
			info, err := os.Stat(path)
			require.NoError(t, err)
			replaced := false
			paths, err := downloadVideoPackage(t.Context(), root, MiniMaxTinyPackageID, nil,
				[]Component{first, second}, http.DefaultClient, "", func(p DownloadProgress) {
					if p.Role == second.Role && p.Phase == "completed" {
						data[200] ^= 1
						putModel(t, path+".new", data)
						require.NoError(t, os.Chtimes(path+".new", info.ModTime(), info.ModTime()))
						require.NoError(t, os.Rename(path+".new", path))
						replaced = true
					}
				})
			require.True(t, replaced)
			require.ErrorContains(t, err, "changed after verification")
			require.Nil(t, paths)
		})
	}
}
