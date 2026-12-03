//go:build windows || linux

package imagegen

import (
	"bytes"
	"encoding/binary"
	"errors"
	"image"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func TestWanReferenceViewBounds(t *testing.T) {
	for _, size := range []int64{-1, 0} {
		if m := newWanReference(size); m.close != nil {
			m.release()
			t.Fatalf("created a mapping of size %d", size)
		}
	}
	m := newWanReference(32)
	defer m.release()
	if m.view == nil {
		t.Fatal("shared mapping unavailable")
	}
	for _, length := range []int{-1, 0, 33, 8192} {
		err := m.view(length, func([]byte) error {
			t.Fatal("callback received an invalid mapping")
			return nil
		})
		if !errors.Is(err, os.ErrInvalid) {
			t.Fatalf("length %d: %v", length, err)
		}
	}
}

func TestWanCheckpointRoundTrip(t *testing.T) {
	for _, step := range []int{1, 2} {
		const size = 1024
		m := newWanReference(16 + 2*size)
		if m.view == nil {
			t.Fatal("shared mapping unavailable")
		}
		c := &VideoCheckpoint{memory: m, size: 16 + 2*size, step: step, seed: 98765432109876}
		p := filepath.Join(t.TempDir(), "steps", "video.wanstep")
		payload := bytes.Repeat([]byte{byte(step)}, size)
		if err := m.view(int(c.size), func(b []byte) error {
			binary.LittleEndian.PutUint32(b, uint32(step))
			binary.LittleEndian.PutUint32(b[4:], 427)
			copy(b[16+(step%2)*size:], payload)
			return nil
		}); err != nil {
			t.Fatal(err)
		}
		if err := c.Save(p); err != nil {
			t.Fatal(err)
		}
		c.Close()
		saved, err := SavedVideoStep(p, size, 4)
		if err != nil || saved != step {
			t.Fatalf("saved step %d: %v", saved, err)
		}
		loaded, err := LoadVideoCheckpoint(p, size, 4)
		if err != nil {
			t.Fatal(err)
		}
		if loaded.seed != 98765432109876 || loaded.memory.publishedStep(4) != step {
			t.Fatal("lost seed or step")
		}
		err = loaded.memory.view(int(loaded.size), func(b []byte) error {
			offset := 16 + (step%2)*size
			if binary.LittleEndian.Uint32(b[4:]) != 427 || !bytes.Equal(b[offset:offset+size], payload) {
				t.Fatal("lost schedule or latent")
			}
			return nil
		})
		loaded.Close()
		if err != nil {
			t.Fatal(err)
		}
		data, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		if len(data) != 32+size {
			t.Fatalf("extra slot persisted: %d bytes", len(data))
		}
		data[len(data)-1] ^= 127
		if err = os.WriteFile(p, data, 0600); err != nil {
			t.Fatal(err)
		}
		if _, err = LoadVideoCheckpoint(p, size, 4); err == nil {
			t.Fatal("damaged payload accepted")
		}
	}
}

func TestWanRecoveryBudgetAndTerminalHostShortfall(t *testing.T) {
	dir := t.TempDir()
	p := testProfile(t, dir)
	p.ModelID, p.Sampler, p.Scheduler, p.Sigmas = WanRapidI2V, "euler_a", "beta", ""
	p.MaxRAMMiB, p.Steps, p.OffloadToCPU = 128, 4, true
	p.VisionEncoder = filepath.Join(dir, "vision.gguf")
	putModel(t, p.VisionEncoder, modelBytes())
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{RunnerPath: exe, WorkDir: filepath.Join(dir, "work"), ModelsDir: filepath.Join(dir, "models"), OutputDir: filepath.Join(dir, "outputs")}
	engine, err := NewEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()
	ref := filepath.Join(dir, "reference.png")
	if err := os.WriteFile(ref, encodedInpaintPNG(t, image.NewRGBA(image.Rect(0, 0, 64, 64))), 0600); err != nil {
		t.Fatal(err)
	}
	logPath := filepath.Join(dir, "attempts")
	t.Setenv("WILDIMAGE_FAKE_CHILD", "wan-activation-ram")
	t.Setenv("WILDIMAGE_FAKE_ATTEMPTS", logPath)
	r := Request{Video: &VideoOptions{Frames: 65, FPS: 16, AttentionBackend: WanAttentionSageFP8}, Prompt: "literal --prompt ; &",
		Seed: 42, ReferenceImages: []string{ref}, OutputPath: filepath.Join(cfg.OutputDir, "clip.webm")}
	var issue string
	_, err = engine.Run(t.Context(), p, r, func(event Progress) {
		if event.Phase == "ram_memory_limit" {
			issue = event.Message
		}
	})
	if issue == "" || !strings.Contains(issue, "1840 MiB") || !strings.Contains(issue, "916 MiB") || err == nil || !strings.Contains(err.Error(), issue) {
		t.Fatalf("expected measured terminal RAM shortfall, got %q, %v", issue, err)
	}
	attempts := imageAttempts(t, logPath)
	if len(attempts) != 1 {
		t.Fatalf("host shortfall started %d attempts", len(attempts))
	}
	gib, err := strconv.ParseFloat(imageArgument(t, attempts[0], "--max-ram"), 64)
	held := 3*WanLatentBytes(p.Width, p.Height, r.Video.Frames) + 17
	if err != nil || gib*1024 != float64(p.MaxRAMMiB)-float64((held+(1<<20)-1)>>20) {
		t.Fatalf("child cap %g GiB; parent holds %d bytes", gib, held)
	}
	// Only GPU attempts can consume the mappings. Here no step was published,
	// so the CPU attempt must recover the entire profile budget.
	t.Setenv("WILDIMAGE_FAKE_CHILD", "gpu-oom-then-cpu")
	logPath = filepath.Join(dir, "retry-attempts")
	t.Setenv("WILDIMAGE_FAKE_ATTEMPTS", logPath)
	r.Video.AttentionBackend, r.Video.AllowCPUFallback = WanAttentionCuTe, true
	_, _ = engine.Run(t.Context(), p, r, nil)
	attempts = imageAttempts(t, logPath)
	if len(attempts) != 3 || imageArgument(t, attempts[2], "--backend") != "cpu" || imageArgument(t, attempts[2], "--max-ram") != "0.125" ||
		imageArgument(t, attempts[0], "--max-ram") != imageArgument(t, attempts[1], "--max-ram") {
		t.Fatalf("unexpected recovery budgets on GPU/CPU retries: %v", attempts)
	}
}

func TestWanRecoveryPrefersCheckpointAndLeavesRGBRoom(t *testing.T) {
	p := Profile{ModelID: WanRapidI2V, Width: 256, Height: 256, Steps: 4, Sampler: "euler_a", OffloadToCPU: true, MaxRAMMiB: 52}
	r := Request{Video: &VideoOptions{Frames: 65}}
	ref, step, err := prepareWanRecovery(p, r)
	if err != nil {
		t.Fatal(err)
	}
	defer step.release()
	defer ref.release()
	// RGB needs 49 MiB. Three more MiB fit the step (2.125 MiB) but not both caches.
	if ref.size != 0 || step.size == 0 {
		t.Fatalf("reference=%d checkpoint=%d", ref.size, step.size)
	}
	r.VideoCheckpoint = &VideoCheckpoint{memory: step, step: 1, size: step.size, seed: 42}
	p.MaxRAMMiB = 51
	if _, _, err := prepareWanRecovery(p, r); err == nil || r.VideoCheckpoint.Step() != 1 {
		t.Fatal("resume must retain the saved step when the cap is too low")
	}
	p.MaxRAMMiB = 49
	r.VideoCheckpoint = nil
	ref2, step2, err := prepareWanRecovery(p, r)
	defer ref2.release()
	defer step2.release()
	if err != nil || ref2.size != 0 || step2.size != 0 {
		t.Fatalf("optional data crowded out RGB: %v %v %v", ref2.size, step2.size, err)
	}
}
