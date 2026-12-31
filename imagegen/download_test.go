package imagegen

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func tinyDownload(t *testing.T, data []byte) InstalledComponent {
	t.Helper()
	return InstalledComponent{Component: Component{Repo: "example/tiny", Revision: "rev", Filename: "weights.gguf", SHA256: digest(data), Size: int64(len(data))}, Path: filepath.Join(t.TempDir(), "weights.gguf")}
}

func TestDownloadRejectsChangedFileWithRestoredTimestamp(t *testing.T) {
	data := modelBytes()
	c := tinyDownload(t, data)
	putModel(t, c.Path, data)
	require.NoError(t, downloadComponent(t.Context(), http.DefaultClient, "", c, nil))
	require.True(t, c.RecordedDownload())
	info, err := os.Stat(c.Path)
	require.NoError(t, err)
	// A replacement can have the same size and mtime as the original.
	data[200] ^= 1
	putModel(t, c.Path+".other", data)
	require.NoError(t, os.Chtimes(c.Path+".other", info.ModTime(), info.ModTime()))
	require.NoError(t, os.Rename(c.Path+".other", c.Path))
	require.ErrorContains(t, downloadComponent(t.Context(), http.DefaultClient, "", c, nil), "SHA256")
}

func TestDownloadDetectsReplacementDuringVerification(t *testing.T) {
	data := modelBytes()
	c := tinyDownload(t, data)
	putModel(t, c.Path+".part", data)
	changed := false
	err := downloadComponent(t.Context(), http.DefaultClient, "", c, func(p DownloadProgress) {
		if p.Phase == "verifying" && p.Completed == c.Size && !changed {
			changed = true
			data[300] ^= 1
			putModel(t, c.Path+".part", data)
			require.NoError(t, os.Chtimes(c.Path+".part", time.Unix(1, 0), time.Unix(1, 0)))
		}
	})
	require.True(t, changed)
	require.Error(t, err)
	require.NoFileExists(t, c.Path)
	require.NoFileExists(t, c.Path+".verified.json")
}

func TestDownloadPreservesDestinationCreatedDuringVerification(t *testing.T) {
	data := modelBytes()
	c := tinyDownload(t, data)
	putModel(t, c.Path+".part", data)
	other := []byte("another writer's data")
	err := downloadComponent(t.Context(), http.DefaultClient, "", c, func(p DownloadProgress) {
		if p.Phase == "verifying" && p.Completed == c.Size {
			putModel(t, c.Path, other)
		}
	})
	require.Error(t, err)
	got, err := os.ReadFile(c.Path)
	require.NoError(t, err)
	require.Equal(t, other, got)
	require.NoFileExists(t, c.Path+".verified.json")
	got, err = os.ReadFile(c.Path + ".part")
	require.NoError(t, err)
	require.Equal(t, data, got)
}

func TestDownloadPreservesPartialChangedWhileWaitingForResponse(t *testing.T) {
	data := modelBytes()
	for _, prefix := range []int{0, 99} {
		t.Run(fmt.Sprint(prefix), func(t *testing.T) {
			c := tinyDownload(t, data)
			part := c.Path + ".part"
			if prefix > 0 {
				putModel(t, part, data[:prefix])
			}
			client := &http.Client{Transport: testRoundTrip(func(r *http.Request) (*http.Response, error) {
				putModel(t, part, data[:200])
				return &http.Response{StatusCode: 200, Body: io.NopCloser(bytes.NewReader(data)), ContentLength: c.Size, Request: r}, nil
			})}
			require.Error(t, downloadComponent(t.Context(), client, "https://test.invalid", c, nil))
			got, err := os.ReadFile(part)
			require.NoError(t, err)
			require.Equal(t, data[:200], got)
			require.NoFileExists(t, c.Path)
		})
	}
}

func TestDownloadReceiptRequiresVerifiedFile(t *testing.T) {
	data := modelBytes()
	c := tinyDownload(t, data)
	putModel(t, c.Path, data)
	f, err := os.Open(c.Path)
	require.NoError(t, err)
	verified, err := f.Stat()
	require.NoError(t, err)
	require.NoError(t, f.Close())
	require.NoError(t, os.Rename(c.Path, c.Path+".old"))
	data[101] ^= 1
	putModel(t, c.Path, data)
	require.NoError(t, os.Chtimes(c.Path, verified.ModTime(), verified.ModTime()))
	require.Error(t, writeReceipt(c, verified))
	require.NoFileExists(t, c.Path+".verified.json")
}

func TestDownloadPublishesOnlyAfterAppendingExpectedRange(t *testing.T) {
	data := modelBytes()
	for _, prefix := range []int{0, 99} {
		t.Run(fmt.Sprint(prefix), func(t *testing.T) {
			c := tinyDownload(t, data)
			if prefix > 0 {
				putModel(t, c.Path+".part", data[:prefix])
			}
			client := &http.Client{Transport: testRoundTrip(func(r *http.Request) (*http.Response, error) {
				res := &http.Response{StatusCode: 200, Header: make(http.Header), Body: io.NopCloser(bytes.NewReader(data[prefix:])), ContentLength: int64(len(data) - prefix), Request: r}
				if prefix > 0 {
					require.Equal(t, "bytes=99-", r.Header.Get("Range"))
					res.StatusCode = 206
					res.Header.Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", prefix, len(data)-1, len(data)))
				}
				return res, nil
			})}
			require.NoError(t, downloadComponent(t.Context(), client, "https://test.invalid", c, nil))
			require.True(t, c.RecordedDownload())
			require.NoFileExists(t, c.Path+".part")
			got, err := os.ReadFile(c.Path)
			require.NoError(t, err)
			require.Equal(t, data, got)
		})
	}
}

func TestDownloadLimitsCredentialToOriginOnRedirect(t *testing.T) {
	data := modelBytes()
	c := tinyDownload(t, data)
	transport := testRoundTrip(func(r *http.Request) (*http.Response, error) {
		if r.URL.Host == "huggingface.co" {
			require.Equal(t, "Bearer fixture", r.Header.Get("Authorization"))
			h := make(http.Header)
			h.Set("Location", "https://cdn.huggingface.co/weights")
			return &http.Response{StatusCode: 302, Header: h, Body: http.NoBody, Request: r}, nil
		}
		require.Equal(t, "cdn.huggingface.co", r.URL.Host)
		require.Empty(t, r.Header.Get("Authorization"))
		return &http.Response{StatusCode: 200, Body: io.NopCloser(bytes.NewReader(data)), ContentLength: c.Size, Request: r}, nil
	})
	ctx := WithDownloadToken(t.Context(), "fixture")
	client := &http.Client{Transport: transport}
	require.NoError(t, downloadComponent(ctx, client, "https://huggingface.co", c, nil))
}

func TestDownloadNeverReusesMalformedExistingModel(t *testing.T) {
	data := bytes.Repeat([]byte{0}, 32)
	c := tinyDownload(t, data)
	putModel(t, c.Path, data)
	require.ErrorContains(t, downloadComponent(t.Context(), http.DefaultClient, "", c, nil), "GGUF")
	require.NoFileExists(t, c.Path+".verified.json")
}

func TestDownloadDoesNotPublishInvalidPartial(t *testing.T) {
	for _, tc := range []struct {
		role, name string
		data       []byte
	}{
		{"diffusion_model", "weights.gguf", bytes.Repeat([]byte{0}, 32)},
		{"tokenizer", "tokenizer.json", []byte("not an object")},
		{"wan_vocabulary", "words.json", []byte(`["one"] ["two"]`)},
	} {
		t.Run(tc.role, func(t *testing.T) {
			c := tinyDownload(t, tc.data)
			c.Role, c.Path = tc.role, filepath.Join(filepath.Dir(c.Path), tc.name)
			putModel(t, c.Path+".part", tc.data)
			require.Error(t, downloadComponent(t.Context(), http.DefaultClient, "", c, nil))
			require.NoFileExists(t, c.Path)
			require.NoFileExists(t, c.Path+".verified.json")
		})
	}
}

func TestInstallRecipePreservesAvailableVisionAndLastWorkingManifest(t *testing.T) {
	root := t.TempDir()
	recipe := Recipes()[0]
	data := modelBytes()
	for i := range recipe.Components {
		c := &recipe.Components[i]
		c.Filename = c.Role + ".gguf"
		c.Size, c.SHA256 = int64(len(data)), digest(data)
		putModel(t, filepath.Join(root, recipe.ID, c.Role, c.Filename), data)
	}
	client := &http.Client{Transport: testRoundTrip(func(*http.Request) (*http.Response, error) { return nil, fmt.Errorf("offline") })}
	installed, err := installRecipe(t.Context(), root, recipe, true, client, "https://test.invalid", nil)
	require.NoError(t, err)
	require.NotEmpty(t, installed.Profile.VisionEncoder)
	manifest := filepath.Join(installed.Directory, ManifestName)
	t.Run("failed update", func(t *testing.T) {
		updated := recipe
		updated.Components = append([]Component(nil), recipe.Components...)
		updated.Components[0].Filename = "new.gguf"
		before, err := os.ReadFile(manifest)
		require.NoError(t, err)
		_, err = installRecipe(t.Context(), root, updated, true, client, "https://test.invalid", nil)
		require.Error(t, err)
		after, err := os.ReadFile(manifest)
		require.NoError(t, err)
		require.True(t, bytes.Equal(before, after), "failed update replaced a working pipeline")
	})
	t.Run("base refresh", func(t *testing.T) {
		reinstalled, err := installRecipe(t.Context(), root, recipe, false, client, "https://test.invalid", nil)
		require.NoError(t, err)
		require.Equal(t, installed.Profile.VisionEncoder, reinstalled.Profile.VisionEncoder)
	})
}

func TestDownloadConfiguredVideoUsesOnlyCompatibleFiles(t *testing.T) {
	root := t.TempDir()
	data := modelBytes()
	component := tinyDownload(t, data).Component
	component.Role = "text_encoder"
	invalid := filepath.Join(root, "weights.txt")
	putModel(t, invalid, data)
	target := VideoComponentPath(root, MiniMaxVideoPackageID, component)
	putModel(t, target, data)
	paths, err := downloadVideoPackage(t.Context(), root, MiniMaxVideoPackageID, map[string]string{"text_encoder": invalid}, []Component{component}, http.DefaultClient, "", nil)
	require.NoError(t, err)
	require.Equal(t, target, paths[component.Role])
}

func TestInstallRecipeReservesOnlyItsOwnManifest(t *testing.T) {
	root := t.TempDir()
	recipe := Recipes()[0]
	data := modelBytes()
	for i := range recipe.Components {
		c := &recipe.Components[i]
		c.Filename = c.Role + ".gguf"
		c.Size, c.SHA256 = int64(len(data)), digest(data)
		putModel(t, filepath.Join(root, recipe.ID, c.Role, c.Filename), data)
	}
	source := t.TempDir()
	p := testImportProfile(t, source)
	local := Bundle{ID: "other", Profile: p, Components: []InstalledComponent{
		{Component: Component{Role: "diffusion_model"}, Path: p.DiffusionModel},
		{Component: Component{Role: "text_encoder"}, Path: p.TextEncoder},
		{Component: Component{Role: "vae"}, Path: p.VAE},
	}}
	manifest := filepath.Join(source, ManifestName)
	require.NoError(t, writeBundle(manifest, local))
	checked := false
	_, err := installRecipe(t.Context(), root, recipe, false, http.DefaultClient, "", func(progress DownloadProgress) {
		if checked {
			return
		}
		checked = true
		ctx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
		defer cancel()
		_, err := ImportLocal(ctx, root, manifest)
		require.NoError(t, err)
		local.ID = recipe.ID
		require.NoError(t, writeBundle(manifest, local))
		_, err = ImportLocal(ctx, root, manifest)
		require.ErrorContains(t, err, "already being updated")
	})
	require.NoError(t, err)
	require.True(t, checked)
}

func TestDownloadRejectsInconsistentResponsesWithoutDamagingPartial(t *testing.T) {
	data := modelBytes()
	prefix := data[:99]
	for _, tc := range []struct {
		name         string
		status       int
		contentRange string
		body         []byte
	}{
		{"truncated replacement", 200, "", []byte("upstream unavailable")},
		{"short range", 206, "bytes 99-105/4096", data[99:]},
		{"trailing bytes", 206, "bytes 99-4095/4096 trailing", data[99:]},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c := tinyDownload(t, data)
			putModel(t, c.Path+".part", prefix)
			client := &http.Client{Transport: testRoundTrip(func(r *http.Request) (*http.Response, error) {
				h := make(http.Header)
				if tc.contentRange != "" {
					h.Set("Content-Range", tc.contentRange)
				}
				return &http.Response{StatusCode: tc.status, Header: h, Body: io.NopCloser(bytes.NewReader(tc.body)), ContentLength: int64(len(tc.body)), Request: r}, nil
			})}
			require.Error(t, downloadComponent(t.Context(), client, "https://test.invalid", c, nil))
			got, err := os.ReadFile(c.Path + ".part")
			require.NoError(t, err)
			require.Equal(t, prefix, got)
			require.NoFileExists(t, c.Path)
		})
	}
}

func TestDownloadIgnoredRangeInterruptedBeforeExistingPrefix(t *testing.T) {
	data := modelBytes()
	c := tinyDownload(t, data)
	putModel(t, c.Path+".part", data[:99])
	client := &http.Client{Transport: testRoundTrip(func(r *http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader("truncated proxy response")), ContentLength: -1, Request: r}, nil
	})}
	require.Error(t, downloadComponent(t.Context(), client, "https://test.invalid", c, nil))
	got, err := os.ReadFile(c.Path + ".part")
	require.NoError(t, err)
	require.Equal(t, data[:99], got)
}

type stalledComponentBody struct{ calls int }

func (b *stalledComponentBody) Read([]byte) (int, error) {
	b.calls++
	if b.calls > 100 {
		return 0, io.EOF
	}
	return 0, nil
}

func TestDownloadStopsOnRepeatedEmptyReads(t *testing.T) {
	for _, prefix := range []int{0, 99} {
		data := modelBytes()
		c := tinyDownload(t, data)
		if prefix > 0 {
			putModel(t, c.Path+".part", data[:prefix])
		}
		body := &stalledComponentBody{}
		client := &http.Client{Transport: testRoundTrip(func(r *http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(body), ContentLength: -1, Request: r}, nil
		})}
		require.ErrorIs(t, downloadComponent(t.Context(), client, "https://test.invalid", c, nil), io.ErrNoProgress)
		got, err := os.ReadFile(c.Path + ".part")
		require.NoError(t, err)
		require.Equal(t, data[:prefix], got)
		require.NoFileExists(t, c.Path)
	}
}

func TestDownloadContinuesCappedRanges(t *testing.T) {
	data := modelBytes()
	c := tinyDownload(t, data)
	putModel(t, c.Path+".part", data[:99])
	offset, calls := 99, 0
	client := &http.Client{Transport: testRoundTrip(func(r *http.Request) (*http.Response, error) {
		require.Equal(t, fmt.Sprintf("bytes=%d-", offset), r.Header.Get("Range"))
		calls++
		first := offset
		offset = min(offset+1024, len(data))
		h := make(http.Header)
		h.Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", first, offset-1, len(data)))
		return &http.Response{StatusCode: 206, Header: h, Body: io.NopCloser(bytes.NewReader(data[first:offset])), ContentLength: int64(offset - first), Request: r}, nil
	})}
	require.NoError(t, downloadComponent(t.Context(), client, "https://test.invalid", c, nil))
	require.Equal(t, 4, calls)
	got, err := os.ReadFile(c.Path)
	require.NoError(t, err)
	require.Equal(t, data, got)
	require.True(t, c.RecordedDownload())
}

func TestDownloadRejectsAmbiguousRange(t *testing.T) {
	data := modelBytes()
	for _, status := range []int{200, 206} {
		t.Run(fmt.Sprint(status), func(t *testing.T) {
			c := tinyDownload(t, data)
			putModel(t, c.Path+".part", data[:99])
			client := &http.Client{Transport: testRoundTrip(func(r *http.Request) (*http.Response, error) {
				h := make(http.Header)
				start := 0
				if status == 206 {
					start = 99
					h.Add("Content-Range", "bytes 99-4095/4096")
				}
				h.Add("Content-Range", "bytes 0-4095/4096")
				return &http.Response{StatusCode: status, Header: h, Body: io.NopCloser(bytes.NewReader(data[start:])), ContentLength: int64(len(data) - start), Request: r}, nil
			})}
			require.ErrorContains(t, downloadComponent(t.Context(), client, "https://test.invalid", c, nil), "Content-Range")
			got, err := os.ReadFile(c.Path + ".part")
			require.NoError(t, err)
			require.Equal(t, data[:99], got)
		})
	}
}

func TestDownloadTinyRangesAreBounded(t *testing.T) {
	data := modelBytes()
	c := tinyDownload(t, data)
	n := 0
	client := &http.Client{Transport: testRoundTrip(func(r *http.Request) (*http.Response, error) {
		require.Less(t, n, 8)
		start := n
		n++
		h := make(http.Header)
		h.Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", start, start, len(data)))
		return &http.Response{StatusCode: 206, Header: h, Body: io.NopCloser(bytes.NewReader(data[start:n])), ContentLength: 1, Request: r}, nil
	})}
	require.ErrorContains(t, downloadComponent(t.Context(), client, "https://test.invalid", c, nil), "tiny ranges")
	require.Equal(t, 8, n)
	got, err := os.ReadFile(c.Path + ".part")
	require.NoError(t, err)
	require.Equal(t, data[:n], got)
}

func TestDownloadRetainsShortContiguousRange(t *testing.T) {
	data := modelBytes()
	c := tinyDownload(t, data)
	putModel(t, c.Path+".part", data[:99])
	client := &http.Client{Transport: testRoundTrip(func(r *http.Request) (*http.Response, error) {
		h := make(http.Header)
		h.Set("Content-Range", "bytes 99-105/4096")
		return &http.Response{StatusCode: 206, Header: h, Body: io.NopCloser(bytes.NewReader(data[99:106])), ContentLength: 7, Request: r}, nil
	})}
	require.ErrorContains(t, downloadComponent(t.Context(), client, "https://test.invalid", c, nil), "resume")
	got, err := os.ReadFile(c.Path + ".part")
	require.NoError(t, err)
	require.Equal(t, data[:106], got)
}

func TestDownloadRejectsCancelledCachedResponse(t *testing.T) {
	c := tinyDownload(t, modelBytes())
	putModel(t, c.Path, modelBytes())
	require.NoError(t, downloadComponent(t.Context(), http.DefaultClient, "", c, nil))
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	err := downloadComponent(ctx, http.DefaultClient, "", c, func(p DownloadProgress) {
		if p.Phase == "completed" {
			cancel()
		}
	})
	require.ErrorIs(t, err, context.Canceled)
}

func TestDownloadConfiguredVideoCancellationStopsCompletion(t *testing.T) {
	root := t.TempDir()
	data := modelBytes()
	c := tinyDownload(t, data)
	putModel(t, c.Path, data)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	_, err := downloadVideoPackage(ctx, root, MiniMaxVideoPackageID, map[string]string{c.Role: c.Path}, []Component{c.Component}, http.DefaultClient, "", func(p DownloadProgress) {
		if p.Phase == "completed" {
			cancel()
		}
	})
	require.ErrorIs(t, err, context.Canceled)
}

func TestDownloadRejectsConflictingImportWithoutRewritingManifest(t *testing.T) {
	root := t.TempDir()
	recipe := Recipes()[0]
	manifest := filepath.Join(root, recipe.ID, ManifestName)
	original := []byte("{bad json}")
	putModel(t, manifest, original)
	_, err := installRecipe(t.Context(), root, recipe, false, http.DefaultClient, "", nil)
	require.Error(t, err)
	got, err := os.ReadFile(manifest)
	require.NoError(t, err)
	require.Equal(t, original, got)
}

func TestInstallRecipeRejectsUnverifiedLocalFilesBeforeListing(t *testing.T) {
	root := t.TempDir()
	recipe := Recipes()[0]
	data := modelBytes()
	for i := range recipe.Components {
		c := &recipe.Components[i]
		c.Filename = c.Role + ".gguf"
		c.Size, c.SHA256 = int64(len(data)), digest(data)
		putModel(t, filepath.Join(root, recipe.ID, c.Role, c.Filename), data)
	}
	recipe.Components[0].SHA256 = strings.Repeat("0", 64)
	_, err := installRecipe(t.Context(), root, recipe, true, http.DefaultClient, "", nil)
	require.ErrorContains(t, err, "SHA256")
	models, _, err := Catalog(root)
	require.NoError(t, err)
	require.Empty(t, models)
}

func TestInstallRecipeFailedVerificationStaysIncompleteUntilRetry(t *testing.T) {
	root := t.TempDir()
	recipe := Recipes()[0]
	data := modelBytes()
	paths := make([]string, len(recipe.Components))
	for i := range recipe.Components {
		c := &recipe.Components[i]
		c.Filename = c.Role + ".gguf"
		c.Size, c.SHA256 = int64(len(data)), digest(data)
		paths[i] = filepath.Join(root, recipe.ID, c.Role, c.Filename)
	}
	// Finishing the first transfer leaves all required files present with
	// valid headers, but the second file has the wrong content.
	putModel(t, paths[0]+".part", data)
	bad := bytes.Clone(data)
	bad[200] ^= 1
	putModel(t, paths[1], bad)
	putModel(t, paths[2], data)
	bundle, err := installRecipe(t.Context(), root, recipe, false, http.DefaultClient, "", nil)
	require.ErrorIs(t, err, errComponentChecksum)
	require.False(t, bundle.Ready)
	models, _, err := Catalog(root)
	require.NoError(t, err)
	require.Len(t, models, 1)
	require.False(t, models[0].Ready)
	require.True(t, models[0].Components[0].Ready)
	require.Equal(t, "pending_verification", models[0].Components[1].DownloadState)
	require.False(t, models[0].Components[2].Ready)

	putModel(t, paths[1], data)
	bundle, err = installRecipe(t.Context(), root, recipe, false, http.DefaultClient, "", nil)
	require.NoError(t, err)
	require.True(t, bundle.Ready)
	models, _, err = Catalog(root)
	require.NoError(t, err)
	require.Len(t, models, 1)
	require.True(t, models[0].Ready)
}

func TestImportRejectsOversizedManifestWithoutReplacingValidRecord(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, ManifestName)
	p := testProfile(t, root)
	b := Bundle{ID: "fixture", Profile: p, Components: []InstalledComponent{
		{Component: Component{Role: "diffusion_model"}, Path: p.DiffusionModel},
		{Component: Component{Role: "text_encoder"}, Path: p.TextEncoder},
		{Component: Component{Role: "vae"}, Path: p.VAE},
	}}
	require.NoError(t, writeBundle(path, b))
	original, err := os.ReadFile(path)
	require.NoError(t, err)
	b.Name = strings.Repeat("x", 1<<20)
	require.Error(t, writeBundle(path, b))
	current, err := os.ReadFile(path)
	require.NoError(t, err)
	require.True(t, bytes.Equal(original, current))
	padded := append(original, bytes.Repeat([]byte(" "), (1<<20)-len(original))...)
	putModel(t, path, append(padded, []byte("{}")...))
	_, err = readBundle(path)
	require.Error(t, err)
}

func TestLoRAInstallCancellationDoesNotPublishStagedAsset(t *testing.T) {
	root := t.TempDir()
	fixture := filepath.Join(root, "test.safetensors")
	writeSafeFixture(t, fixture, []fixtureTensor{{"transformer_blocks.0.attn.to_q.lora_A.default.weight", "BF16", []int64{2, 4}, make([]byte, 16)}, {"transformer_blocks.0.attn.to_q.lora_B.default.weight", "BF16", []int64{4, 2}, make([]byte, 16)}})
	data, err := os.ReadFile(fixture)
	require.NoError(t, err)
	c := Component{Repo: "example/tiny", Revision: strings.Repeat("a", 40), Filename: "adapter.safetensors", SHA256: digest(data), Size: int64(len(data))}
	dir := filepath.Join(root, "loras", fmt.Sprintf(".incoming-%s", c.SHA256))
	putModel(t, filepath.Join(dir, "adapter.safetensors.part"), data)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	_, err = installLoRA(ctx, root, c, func(p DownloadProgress) {
		if p.Message == "Component verified" {
			cancel()
		}
	}, http.DefaultClient, "")
	require.ErrorIs(t, err, context.Canceled)
	require.DirExists(t, dir)
	require.NoDirExists(t, filepath.Join(root, "loras", c.SHA256))
	asset, err := installLoRA(t.Context(), root, c, nil, http.DefaultClient, "")
	require.NoError(t, err)
	require.True(t, asset.Ready)
}

func TestDownloadProtectsReplacementWithOriginalSizeAndTimestamp(t *testing.T) {
	for _, prefix := range []int{99, len(modelBytes())} {
		t.Run(fmt.Sprint(prefix), func(t *testing.T) {
			data := modelBytes()
			c := tinyDownload(t, data)
			part := c.Path + ".part"
			putModel(t, part, data[:prefix])
			original, err := os.Stat(part)
			require.NoError(t, err)
			other := bytes.Clone(data[:prefix])
			other[10] ^= 1
			replaced := false
			replace := func() {
				require.NoError(t, os.Rename(part, part+".other"))
				putModel(t, part, other)
				require.NoError(t, os.Chtimes(part, original.ModTime(), original.ModTime()))
				replaced = true
			}
			client := &http.Client{Transport: testRoundTrip(func(r *http.Request) (*http.Response, error) {
				replace()
				return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(bytes.NewReader(data)), ContentLength: c.Size, Request: r}, nil
			})}
			err = downloadComponent(t.Context(), client, "https://test.invalid", c, func(p DownloadProgress) {
				if p.Phase == "verifying" && p.Completed == 0 && !replaced {
					replace()
				}
			})
			require.True(t, replaced)
			require.Error(t, err)
			got, err := os.ReadFile(part)
			require.NoError(t, err)
			require.Equal(t, other, got)
			require.NoFileExists(t, c.Path)
			require.NoFileExists(t, c.Path+".verified.json")
		})
	}
}
