//go:build windows

package imagegen

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

func libraryAdapter(t testing.TB, models string) string {
	t.Helper()
	dir := filepath.Join(models, "loras", strings.Repeat("a", 64))
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "adapter.safetensors")
	if err := os.WriteFile(path, []byte("test adapter weights"), 0600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestManagedLoRAAndConditioningCacheRespectJunctions(t *testing.T) {
	work, target := t.TempDir(), t.TempDir()
	adapter := libraryAdapter(t, target)
	link := filepath.Join(work, "conditioning-cache")
	cmd := exec.Command("powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command",
		"New-Item -ItemType Junction -Path $env:TEST_LINK -Target $env:TEST_TARGET -ErrorAction Stop | Out-Null")
	cmd.Env = append(os.Environ(), "TEST_LINK="+link, "TEST_TARGET="+target)
	if output, err := cmd.CombinedOutput(); err != nil {
		t.Skipf("directory junction unavailable: %v: %s", err, output)
	}
	t.Cleanup(func() {
		if err := os.Remove(link); err != nil {
			t.Error(err)
		}
	})
	alias := filepath.Join(link, strings.TrimPrefix(adapter, target))
	if pin := pinRunnerFile(alias); pin != nil {
		pin.Close()
		t.Fatal("pinned adapter through a redirectable directory")
	}
	config := Config{WorkDir: work, ConditioningCacheMiB: 16}
	if _, err := conditioningCacheEnvironment(t.Context(), config, Profile{}, Request{}, "test"); err == nil || !strings.Contains(err.Error(), "outside the work directory") {
		t.Fatalf("redirected cache was not rejected: %v", err)
	}
	path, err := resolvedWritePath(filepath.Join(link, "new", "file.bin"))
	if err != nil || !sameComponentPath(path, filepath.Join(target, "new", "file.bin")) {
		t.Fatalf("future output path %q: %v", path, err)
	}
}

func TestManagedLoRAPinnedAcrossRunnerAttempts(t *testing.T) {
	root, job := t.TempDir(), t.TempDir()
	path := libraryAdapter(t, root)
	selection := []LoRA{{Path: "disabled"}, {Path: path, Scale: 0.75}}
	tags, pin, err := prepareRunnerLoRAs(t.Context(), selection, root, job)
	if err != nil || pin == nil {
		t.Fatalf("pin installed adapter: %v", err)
	}
	defer pin.Close()
	if tags != "\n<lora:adapter.safetensors:0.75>" {
		t.Fatalf("unexpected native tag %q", tags)
	}
	if _, err := os.Stat(filepath.Join(job, "loras")); !errors.Is(err, os.ErrNotExist) {
		t.Fatal("created per-job adapter directory", err)
	}
	f, err := os.Open(path)
	if err != nil {
		t.Fatal("runner could not read pinned weights", err)
	}
	info, err := f.Stat()
	if err != nil {
		t.Fatal(err)
	}
	stamp, ok := conditioningFileStamp(f, info)
	f.Close()
	if !ok {
		t.Fatal("missing file stamp")
	}
	if file, err := os.OpenFile(path, os.O_WRONLY, 0); err == nil {
		file.Close()
		t.Fatal("opened pinned weights for writing")
	}
	if err := os.Rename(path, path+".old"); err == nil {
		t.Fatal("replaced pinned path before runner exit")
	}
	profile := DefaultProfile(OmniFP8RecipeID)
	profile.LoRAs = selection
	request := Request{loraDir: filepath.Dir(pin.Name())}
	for _, mode := range []imageMemoryMode{imageGPUResident, imageRAMGPU, imageRAMCPU} {
		args := buildArgumentsForMode(profile, request, job, filepath.Join(job, "out.png"), 42, mode)
		i := slices.Index(args, "--lora-model-dir")
		if i < 0 || args[i+1] != filepath.Dir(path) {
			t.Fatalf("mode %d did not use the pinned adapter", mode)
		}
	}
	pin.Close()
	reopenedTags, pin, err := prepareRunnerLoRAs(t.Context(), selection, root, job)
	if err != nil || pin == nil {
		t.Fatal("failed to reopen adapter", err)
	}
	defer pin.Close()
	if reopenedTags != tags {
		t.Fatalf("adapter tag changed between jobs: %q -> %q", tags, reopenedTags)
	}
	info, err = pin.Stat()
	if err != nil {
		t.Fatal(err)
	}
	stamp2, _ := conditioningFileStamp(pin, info)
	pin.Close()
	if stamp2 != stamp {
		t.Fatal("starting a second job invalidated the fingerprint")
	}
	if err := os.Rename(path, path+".old"); err != nil {
		t.Fatal("pin was not released", err)
	}
}

func TestManagedLoRAFallsBackToOrderedAliases(t *testing.T) {
	root, job := t.TempDir(), t.TempDir()
	path := libraryAdapter(t, root)
	selection := []LoRA{{Path: path, Scale: 1}, {Path: path, Scale: -0.5}}
	tags, pin, err := prepareRunnerLoRAs(t.Context(), selection, root, job)
	if err != nil || pin != nil || tags != "\n<lora:lora-0.safetensors:1>\n<lora:lora-1.safetensors:-0.5>" {
		t.Fatal(tags, pin, err)
	}
	job = t.TempDir()
	writer, err := os.OpenFile(path, os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer writer.Close()
	tags, pin, err = prepareRunnerLoRAs(t.Context(), selection[:1], root, job)
	if err != nil || pin != nil || tags != "\n<lora:lora-0.safetensors:1>" {
		t.Fatal("writer sharing conflict lost staged fallback", tags, pin, err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, pin, err := prepareRunnerLoRAs(ctx, selection[:1], root, job); !errors.Is(err, context.Canceled) || pin != nil {
		t.Fatal("ignored canceled preparation", pin, err)
	}
}

func TestRecipeLoRAPinsOnlyInstalledNames(t *testing.T) {
	root := t.TempDir()
	for _, path := range []string{
		filepath.Join(root, MOSSRecipeID, "lora", mossFocusedLoRA),
		filepath.Join(root, MOSSRecipeID, "lora", mossOriginalLoRA),
	} {
		putModel(t, path, modelBytes())
		active := []LoRA{{Path: path, Scale: 0.8}}
		tags, pin, err := prepareRunnerLoRAs(t.Context(), active, root, t.TempDir())
		if err != nil || pin == nil {
			t.Fatal("failed to pin recipe adapter", err)
		}
		pin.Close()
		if tags != "\n<lora:"+filepath.Base(path)+":0.8>" {
			t.Fatal("wrong installed adapter tag", tags)
		}
	}
	for _, path := range []string{
		filepath.Join(root, "imported", "lora", mossFocusedLoRA),
		filepath.Join(root, MOSSRecipeID, "lora", "private.gguf"),
	} {
		putModel(t, path, modelBytes())
		active := []LoRA{{Path: path, Scale: 1}}
		tags, pin, err := prepareRunnerLoRAs(t.Context(), active, root, t.TempDir())
		if pin != nil {
			pin.Close()
			t.Fatal("exposed a non-recipe adapter")
		}
		if err != nil || tags != "\n<lora:lora-0.gguf:1>" {
			t.Fatal(tags, err)
		}
	}
}

func BenchmarkManagedLoRAFingerprint(b *testing.B) {
	for _, name := range []string{"staged", "pinned"} {
		b.Run(name, func(b *testing.B) {
			models, job := b.TempDir(), b.TempDir()
			path := libraryAdapter(b, models)
			if err := os.Truncate(path, 64<<20); err != nil {
				b.Fatal(err)
			}
			// NTFS's conservative fingerprint reuse guard waits one second
			// after the last change. Installed adapters normally predate the job.
			time.Sleep(1100 * time.Millisecond)
			expected, err := conditioningFileIdentity(b.Context(), path, true)
			if err != nil {
				b.Fatal(err)
			}
			active := []LoRA{{Path: path, Scale: 1}}
			var hashed int64
			for b.Loop() {
				var pin *os.File
				if name == "staged" {
					_, err = prepareLoRAs(b.Context(), active, job)
				} else {
					_, pin, err = prepareRunnerLoRAs(b.Context(), active, models, job)
					if pin == nil {
						b.Fatal("missing adapter pin", err)
					}
				}
				if err != nil {
					b.Fatal(err)
				}
				got, err := conditioningFileIdentity(b.Context(), path, true, func(done, total int64) {
					if done == total {
						hashed += done
					}
				})
				if pin != nil {
					pin.Close()
				} else if err := os.Remove(filepath.Join(job, "loras", "lora-0.safetensors")); err != nil {
					b.Fatal(err)
				}
				if err != nil || got != expected {
					b.Fatal("wrong content identity", err)
				}
			}
			b.ReportMetric(float64(hashed)/float64(b.N), "hashed-B/op")
		})
	}
}

func BenchmarkRecipeLoRAConditioning(b *testing.B) {
	config := Config{WorkDir: b.TempDir(), ModelsDir: b.TempDir(), ConditioningCacheMiB: 32}
	base := filepath.Join(config.ModelsDir, "model")
	putModel(b, base, []byte("base"))
	job := b.TempDir()
	path := filepath.Join(config.ModelsDir, MOSSRecipeID, "lora", mossFocusedLoRA)
	putModel(b, path, modelBytes())
	if err := os.Truncate(path, 32<<20); err != nil {
		b.Fatal(err)
	}
	profile := Profile{DiffusionModel: base, TextEncoder: base, VAE: base, LoRAs: []LoRA{{Path: path, Scale: 0.8}}}
	time.Sleep(1100 * time.Millisecond)
	first, err := conditioningCacheEnvironment(b.Context(), config, profile, Request{}, "test")
	if err != nil {
		b.Fatal(err)
	}
	var hashed int
	b.ReportAllocs()
	for b.Loop() {
		_, pin, err := prepareRunnerLoRAs(b.Context(), profile.LoRAs, config.ModelsDir, job)
		if err != nil {
			b.Fatal(err)
		}
		request := Request{loraDir: filepath.Join(job, "loras"), loraAliases: pin == nil}
		if pin != nil {
			request.loraDir = filepath.Dir(pin.Name())
		}
		got, err := conditioningCacheEnvironment(b.Context(), config, profile, request, "test", func(p Progress) {
			if p.Current == p.Total && p.Total == 32 {
				hashed += p.Total
			}
		})
		if pin != nil {
			pin.Close()
		} else if err := os.Remove(filepath.Join(request.loraDir, jobLoRAName(0, path))); err != nil {
			b.Fatal(err)
		}
		if err != nil || !slices.Equal(first, got) {
			b.Fatal("changed conditioning namespace", err)
		}
	}
	b.ReportMetric(float64(hashed)/float64(b.N), "MiB-hashed/op")
}
