//go:build windows

package imagegen

import (
	"context"
	"errors"
	"os"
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
	tags, pin, err = prepareRunnerLoRAs(t.Context(), selection, root, job)
	if err != nil || pin == nil {
		t.Fatal("failed to reopen adapter", err)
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
