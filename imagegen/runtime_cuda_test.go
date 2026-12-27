package imagegen

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func cudaImageFixture(t *testing.T) (Config, runtimeManifest) {
	t.Helper()
	base := t.TempDir()
	var m runtimeManifest
	m.Revision = "pinned"
	m.Build.SourceRevision = "upstream-source"
	m.Build.GGMLRevision = "ggml-source"
	m.Build.Inputs = []runtimeFile{{Name: "third_party/wildimage/patches/budget.patch", SHA256: digest([]byte("same"))}}
	m.Features.RAMBudget = true
	m.Features.WanSageFP8 = true
	m.Build.CUDAArchitectures = "120a"
	m.Build.CUDAVersion = "13.3"
	m.Features.MiniMaxVideoFlash4 = true
	names := []string{"sd-cli.exe", "ggml.dll", "ggml-base.dll", "ggml-cuda.dll", "stable-diffusion.dll", "cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"}
	for i, name := range names {
		m.Files = append(m.Files, runtimeFile{Name: name, Size: int64(len(name)), SHA256: digest([]byte(name))})
		if i == 0 {
			putModel(t, filepath.Join(base, name), []byte(name))
			writeImageFixtureManifest(t, base, m)
		}
		putModel(t, filepath.Join(base, "cuda_v12", name), []byte(name))
	}
	m.Features.MiniMaxVideoFlash4 = false
	m.Build.CUDAArchitectures = "61-real"
	m.Build.CUDAVersion = "12.9"
	writeImageFixtureManifest(t, filepath.Join(base, "cuda_v12"), m)
	return Config{RunnerPath: filepath.Join(base, "sd-cli.exe")}, m
}

func writeImageFixtureManifest(t *testing.T, dir string, m runtimeManifest) {
	t.Helper()
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	putModel(t, filepath.Join(dir, "wildimage-runtime.json"), b)
}

func TestImageSelectsMatchingCUDAFiles(t *testing.T) {
	c, _ := cudaImageFixture(t)
	original := c.RunnerPath
	for _, tc := range []struct {
		major, minor         int
		alternate, sage, fp8 bool
	}{
		{6, 1, true, false, false}, {8, 0, false, false, false}, {8, 9, false, false, false}, {12, 0, false, true, true},
	} {
		chosen, err := c.WithCUDADevice(t.Context(), tc.major, tc.minor)
		if err != nil {
			t.Fatal(err)
		}
		if c.RunnerPath != original || (chosen.RunnerPath != original) != tc.alternate {
			t.Fatalf("device %d.%d picked %q", tc.major, tc.minor, chosen.RunnerPath)
		}
		status := (&Engine{config: chosen}).Status()
		if !status.Ready || status.WanSageFP8Supported != tc.fp8 || status.WanGGMLOnly != !tc.sage ||
			slices.Contains(status.MiniMaxAttentionBackends(), MiniMaxAttentionSage) != tc.sage ||
			status.MiniMaxVideoFlash4 != (tc.major == 12) {
			t.Fatalf("device %d.%d: %+v", tc.major, tc.minor, status)
		}
	}
}

func TestImageMissingCUDADeviceIsDistinctFromUnknownDevice(t *testing.T) {
	c, _ := cudaImageFixture(t)
	s := (&Engine{config: c.WithoutCUDADevice()}).Status()
	if !s.Ready || !s.WanGGMLOnly || s.WanSageFP8Supported || !s.SageAttentionUnavailable ||
		!slices.Equal(s.MiniMaxAttentionBackends(), []string{MiniMaxAttentionFlash}) {
		t.Fatalf("no adapter: %+v", s)
	}
	s = (&Engine{config: c}).Status()
	if !s.Ready || !s.WanSageFP8Supported || s.SageAttentionUnavailable || !s.MiniMaxVideoFlash4 {
		t.Fatalf("unknown adapter: %+v", s)
	}
}

func TestImageSavedSageUsesAvailableKernelsOnly(t *testing.T) {
	p := DefaultProfile(MiniMaxH3RecipeID)
	p.SageAttention, p.FlashAttention = true, true
	for _, unavailable := range []bool{false, true, false} {
		s := RunnerStatus{SageAttentionUnavailable: unavailable}
		args := s.buildArgumentsForMode(p, Request{}, "job", "out.png", 42, imageGPUResident)
		if slices.Contains(args, "--sage-attn") == unavailable || imageArgument(t, args, "--flash-attn") != "on" {
			t.Fatalf("unavailable=%v arguments=%v", unavailable, args)
		}
	}
}

func TestImageKeepsCompatiblePrimaryAndRestrictsSage(t *testing.T) {
	c, m := cudaImageFixture(t)
	m.Build.CUDAArchitectures = "80-real;89-real;120a"
	m.Build.CUDAVersion = "13.1"
	m.Features.MiniMaxVideoFlash4 = true
	m.Files = m.Files[:1]
	writeImageFixtureManifest(t, filepath.Dir(c.RunnerPath), m)
	for _, cc := range []int{80, 86, 89, 120} {
		cfg, err := c.WithCUDADevice(t.Context(), cc/10, cc%10)
		if err != nil || cfg.RunnerPath != c.RunnerPath {
			t.Fatal("compatible engine was replaced", err)
		}
		status := (&Engine{config: cfg}).Status()
		if !status.Ready || status.SageAttentionUnavailable || status.WanSageFP8Supported != (cc >= 89) || status.MiniMaxVideoFlash4 != (cc == 120) {
			t.Fatalf("SM%d: %+v", cc, status)
		}
	}
}

func TestImageRefusesStaleOrPartialCUDAFiles(t *testing.T) {
	for _, tc := range []struct {
		name   string
		change func(*runtimeManifest)
	}{
		{"wrong CUDA generation", func(m *runtimeManifest) { m.Build.CUDAVersion = "13.0" }},
		{"old source", func(m *runtimeManifest) { m.Build.SourceRevision = "old" }},
		{"wrong ggml", func(m *runtimeManifest) { m.Build.GGMLRevision = "old" }},
		{"old patch", func(m *runtimeManifest) { m.Build.Inputs[0].SHA256 = strings.Repeat("a", 64) }},
		{"no patch record", func(m *runtimeManifest) { m.Build.Inputs = nil }},
		{"missing DLL record", func(m *runtimeManifest) { m.Files = m.Files[:len(m.Files)-1] }},
		{"duplicate DLL record", func(m *runtimeManifest) { m.Files = append(m.Files, m.Files[1]) }},
		{"incorrect digest", func(m *runtimeManifest) { m.Files[2].SHA256 = strings.Repeat("0", 64) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, m := cudaImageFixture(t)
			tc.change(&m)
			writeImageFixtureManifest(t, filepath.Join(filepath.Dir(c.RunnerPath), "cuda_v12"), m)
			if _, err := c.WithCUDADevice(t.Context(), 6, 1); err == nil {
				t.Fatal("accepted invalid package")
			}
			if got, err := c.WithCUDADevice(t.Context(), 12, 0); err != nil || got.RunnerPath != c.RunnerPath {
				t.Fatal("broke the original", err)
			}
		})
	}
}

func TestImageCUDARechecksDLLAndCancellation(t *testing.T) {
	c, _ := cudaImageFixture(t)
	chosen, err := c.WithCUDADevice(t.Context(), 6, 1)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := c.WithCUDADevice(ctx, 6, 1); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	p := filepath.Join(filepath.Dir(chosen.RunnerPath), "ggml-cuda.dll")
	info, err := os.Stat(p)
	if err != nil {
		t.Fatal(err)
	}
	putModel(t, p, []byte("GGML-CUDA.DLL"))
	if err := os.Chtimes(p, info.ModTime(), info.ModTime()); err != nil {
		t.Fatal(err)
	}
	if _, err := c.WithCUDADevice(t.Context(), 6, 1); err == nil || !strings.Contains(err.Error(), "SHA256") {
		t.Fatal(err)
	}
}
