package imagegen

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestReferenceProbeRechecksSameSizeFile(t *testing.T) {
	h3, _ := writeGGUFTensorFixture(t, []string{"video_patch_proj.weight", "condition_proj.weight"})
	other := filepath.Join(t.TempDir(), "other.safetensors")
	writeSafeFixture(t, other, []fixtureTensor{
		{"video_patch_proj.weight", "F32", []int64{1}, make([]byte, 4)},
		{"different_proj.weight", "F32", []int64{1}, make([]byte, 4)},
	})
	bad := filepath.Join(t.TempDir(), "invalid.safetensors")
	putModel(t, bad, []byte("invalid metadata"))
	snap, err := snapshotModelComponent(bad)
	require.NoError(t, err)
	if snap.stamp == "" {
		t.Skip("no stable file identity")
	}
	require.Eventually(t, func() bool { return conditioningStampCanReuse(snap.stamp) }, 3*time.Second, 10*time.Millisecond)
	cached := func(path string) bool {
		referenceProbes.Lock()
		defer referenceProbes.Unlock()
		for _, result := range referenceProbes.recent {
			if result.path == path {
				return true
			}
		}
		return false
	}
	require.Nil(t, detectImageReferenceAdapter(bad))
	require.False(t, cached(bad), "a read error must not be cached as a no-match")
	for _, tc := range []struct {
		path     string
		match    bool
		from, to string
	}{
		{h3, true, "condition_proj", "different_proj"},
		{other, false, "different_proj", "condition_proj"},
	} {
		before, err := os.Stat(tc.path)
		require.NoError(t, err)
		for range 2 {
			require.Equal(t, tc.match, detectImageReferenceAdapter(tc.path) != nil)
		}
		require.True(t, cached(tc.path))
		data, err := os.ReadFile(tc.path)
		require.NoError(t, err)
		putModel(t, tc.path, bytes.Replace(data, []byte(tc.from), []byte(tc.to), 1))
		require.NoError(t, os.Chtimes(tc.path, before.ModTime(), before.ModTime()))
		require.Equal(t, !tc.match, detectImageReferenceAdapter(tc.path) != nil)
	}
}

func TestInspectedReferenceAdapter(t *testing.T) {
	names := []string{"model.video_patch_proj.weight", "model.diffusion_model.condition_proj.weight"}
	gguf, _ := writeGGUFTensorFixture(t, names)
	safe := filepath.Join(t.TempDir(), "model.safetensors")
	writeSafeFixture(t, safe, []fixtureTensor{
		{names[0], "F32", []int64{1}, make([]byte, 4)},
		{names[1], "F32", []int64{1}, make([]byte, 4)},
		{"diffusion_model.audio_patch_proj.weight", "F32", []int64{1}, make([]byte, 4)},
	})
	for _, tc := range []struct {
		path, from, to string
		match          bool
	}{
		{gguf, "condition_proj", "different_proj", true},
		{safe, "audio_patch", "other_patch", false},
	} {
		snap, err := snapshotModelComponent(tc.path)
		require.NoError(t, err)
		if snap.stamp == "" {
			t.Skip("no stable file identity")
		}
		require.Eventually(t, func() bool { return conditioningStampCanReuse(snap.stamp) }, 3*time.Second, 10*time.Millisecond)
		got, err := InspectLocalComponent(tc.path, "diffusion_model")
		require.NoError(t, err)
		require.Equal(t, "supported", got.Compatibility)
		require.Equal(t, tc.match, detectImageReferenceAdapter(tc.path) != nil)
		referenceProbes.Lock()
		recent := referenceProbes.recent
		referenceProbes.Unlock()
		for _, probe := range recent {
			require.NotEqual(t, tc.path, probe.path, "reparsed a previously inspected header")
		}
		data, err := os.ReadFile(tc.path)
		require.NoError(t, err)
		putModel(t, tc.path, bytes.Replace(data, []byte(tc.from), []byte(tc.to), 1))
		require.NoError(t, os.Chtimes(tc.path, snap.info.ModTime(), snap.info.ModTime()))
		require.Equal(t, !tc.match, detectImageReferenceAdapter(tc.path) != nil)
	}
}

func TestRunnerReferencePrompts(t *testing.T) {
	names := []string{"video_patch_proj.weight", "model.diffusion_model.condition_proj.weight"}
	h3, _ := writeGGUFTensorFixture(t, names)
	video, _ := writeGGUFTensorFixture(t, append(names, "diffusion_model.audio_patch_proj.weight"))
	qwen, _ := writeGGUFTensorFixture(t, []string{"model.diffusion_model.txt_in.text_norm.weight"})
	safe := filepath.Join(t.TempDir(), "renamed.safetensors")
	safeVideo := filepath.Join(t.TempDir(), "renamed-video.safetensors")
	features := []fixtureTensor{
		{"diffusion_model.video_patch_proj.weight", "F32", []int64{1}, make([]byte, 4)},
		{"model.diffusion_model.condition_proj.weight", "F32", []int64{1}, make([]byte, 4)},
	}
	writeSafeFixture(t, safe, features)
	writeSafeFixture(t, safeVideo, append(features, fixtureTensor{"model.audio_patch_proj.weight", "F32", []int64{1}, make([]byte, 4)}))

	const prompt = "Coloque <image1> no fundo de <image2>; preserve <Picture 1> e <image3>."
	const negative = "Não copie a sombra de <image2>."
	const adapted = "Coloque <Picture 1> no fundo de <Picture 2>; preserve <Picture 1> e <image3>."
	for _, test := range []struct {
		name, model, positive, negative string
		references                      []string
	}{
		{"MiniMax GGUF", h3, adapted, "Não copie a sombra de <Picture 2>.", []string{"one", "two"}},
		{"imported MiniMax", safe, adapted, "Não copie a sombra de <Picture 2>.", []string{"one", "two"}},
		{"Qwen", qwen, prompt, negative, []string{"one", "two"}},
		{"H3 video", video, prompt, negative, []string{"one", "two"}},
		{"imported H3 video", safeVideo, prompt, negative, []string{"one", "two"}},
		{"no attachments", h3, prompt, negative, nil},
		{"unrecognized file", "missing.gguf", prompt, negative, []string{"one", "two"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			got, neg := (Profile{DiffusionModel: test.model}).runnerReferencePrompts(len(test.references), prompt, negative)
			if got != test.positive || neg != test.negative {
				t.Fatalf("unexpected prompts: %q and %q", got, neg)
			}
		})
	}
}

func TestReferenceProbeIsLazyAndScopedToRun(t *testing.T) {
	h3, _ := writeGGUFTensorFixture(t, []string{"video_patch_proj.weight", "condition_proj.weight"})
	video, _ := writeGGUFTensorFixture(t, []string{"video_patch_proj.weight", "condition_proj.weight", "audio_patch_proj.weight"})
	model := filepath.Join(t.TempDir(), "image.gguf")
	profile := Profile{DiffusionModel: model}
	run := profile.withReferenceProbe()
	if prompt, _ := run.runnerReferencePrompts(1, "use the reference", ""); prompt != "use the reference" {
		t.Fatal(prompt)
	}
	install := func(path string) {
		t.Helper()
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(model, data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	install(h3)
	if prompt, _ := run.runnerReferencePrompts(1, "use <image1>", ""); prompt != "use <Picture 1>" {
		t.Fatal(prompt)
	}
	install(video)
	if profile.withReferenceProbe().referenceAdapter() != nil {
		t.Fatal("new run reused an adapter from the preceding model")
	}
}
