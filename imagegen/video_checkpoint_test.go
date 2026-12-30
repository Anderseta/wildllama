//go:build windows || linux

package imagegen

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"image"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestLongVideoWriterCoalescesAndPreservesLastGoodFile(t *testing.T) {
	const size = 4096
	m := newWanReference(16 + 2*size)
	if m.view == nil {
		t.Fatal("mapping unavailable")
	}
	defer m.release()
	publish := func(n int) {
		t.Helper()
		if err := m.view(int(m.size), func(data []byte) error {
			copy(data[16+n%2*size:], bytes.Repeat([]byte{byte(n)}, size))
			binary.LittleEndian.PutUint32(data, uint32(n))
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	}
	path := filepath.Join(t.TempDir(), "test.wanstep")
	started, release := make(chan struct{}), make(chan struct{})
	wake, join := m.startVideoWriter(123, 4, func(cp *VideoCheckpoint) {
		if cp.Step() == 1 {
			if err := cp.Save(path); err != nil {
				t.Error(err)
			}
			close(started)
			<-release
			if err := cp.Save(path); err == nil {
				t.Error("accepted stale publication")
			}
			if n, err := SavedVideoStep(path, size, 4); n != 1 || err != nil {
				t.Errorf("lost previous commit: %d, %v", n, err)
			}
			return
		}
		if err := cp.Save(path); err != nil {
			t.Error(err)
		}
	})
	log := &progressLog{video: true, expectedSteps: 8, checkpointReady: wake}
	publish(1)
	log.Write([]byte("[I] wildvideo saved step 1/4 in RAM\n"))
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		close(release)
		join()
		t.Fatal("native notification did not save the first window")
	}
	// While the first save is stalled, queue only a single wakeup. The last
	// publication has no log line, as can happen during a hard child exit.
	publish(2)
	log.Write([]byte("wildvideo saved step 2/4 in RAM\n"))
	publish(3)
	log.Write([]byte("wildvideo saved step 3/4 in RAM\n"))
	publish(4)
	close(release)
	join()
	cp, err := LoadVideoCheckpoint(path, size, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer cp.Close()
	if cp.Step() != 4 || cp.seed != 123 {
		t.Fatal("wrong restored checkpoint")
	}
}

func TestMiniMaxLatestCheckpointWithoutSecondNotice(t *testing.T) {
	const size = 512
	data := make([]byte, 16+2*size)
	path := filepath.Join(t.TempDir(), "slots.wanstep")
	cp := &VideoCheckpoint{step: 1, seed: 77, size: int64(len(data))}
	views := 0
	cp.memory.view = func(n int, read func([]byte) error) error {
		views++
		return read(data[:n])
	}
	binary.LittleEndian.PutUint32(data, 1)
	if err := cp.Save(path); err != nil {
		t.Fatal(err)
	}
	// The first notification was delayed until the second slot was
	// visible. There is no new progress message to wake the writer.
	data[16] = 72
	binary.LittleEndian.PutUint32(data, 2)
	if step, err := cp.SaveLatest(path, 3); err != nil || step != 2 || cp.Step() != 1 {
		t.Fatalf("saved=%d original=%d error=%v", step, cp.Step(), err)
	}
	if saved, err := os.ReadFile(path); err != nil || len(saved) != 32+size || saved[32] != 72 {
		t.Fatalf("wrong slot: %v", err)
	}
	for _, invalid := range []uint32{0, 4} {
		binary.LittleEndian.PutUint32(data, invalid)
		if step, err := cp.SaveLatest(path, 3); err == nil || step != 0 {
			t.Fatalf("invalid publication %d accepted", invalid)
		}
	}
	binary.LittleEndian.PutUint32(data, 3)
	if err := os.WriteFile(path+".partial", []byte("busy"), 0600); err != nil {
		t.Fatal(err)
	}
	views = 0
	if _, err := cp.SaveLatest(path, 3); !errors.Is(err, os.ErrExist) || views != 3 {
		t.Fatalf("unexpected disk retry: views=%d err=%v", views, err)
	}
	if step, err := SavedVideoStepForSeed(path, size, 3, 77); err != nil || step != 2 {
		t.Fatalf("lost the last good copy: step=%d err=%v", step, err)
	}
}

func TestResumeRejectsIncompatibleStepWithoutDroppingCheckpoint(t *testing.T) {
	engine, p, r, log := longVideoEngine(t)
	r.Video.Long.Resume = true
	r.Video.Long.Overlap = 22
	step := r.Video.CheckpointUnits(p.Steps)
	size := r.Video.RecoveryBytes(p.Width, p.Height)
	cp := &VideoCheckpoint{memory: newWanReference(size), size: size, step: step, seed: 42}
	defer cp.Close()
	if cp.memory.view == nil {
		t.Fatal("shared mapping unavailable")
	}
	if err := cp.memory.view(4, func(data []byte) error {
		binary.LittleEndian.PutUint32(data, uint32(step))
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	r.VideoCheckpoint = cp
	t.Setenv("WILDIMAGE_FAKE_CHILD", "invalid-model")
	// A smaller overlap reduces the number of windows without changing
	// the size of either slot. This step still belongs to the original plan.
	r.Video.Long.Overlap = 5
	if _, err := engine.Run(t.Context(), p, r, nil); err == nil {
		t.Fatal("accepted a saved step beyond the last window")
	}
	if cp.Step() != step || cp.memory.publishedStep(step) != step || cp.Seed() != 42 {
		t.Fatalf("lost checkpoint after rejected resume: got step %d, want %d", cp.Step(), step)
	}
	if _, err := os.Stat(log); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("incompatible checkpoint reached the runner: %v", err)
	}
}

func TestLongVideoCheckpointCallbackPanic(t *testing.T) {
	dir := t.TempDir()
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
	p := testProfile(t, dir)
	p.ModelID, p.AudioVAE, p.Sampler, p.Scheduler, p.Sigmas = MiniMaxVideoT2V, p.VAE, "euler", "discrete", ""
	video := &VideoOptions{Frames: 56, FPS: 24, Long: &LongVideoOptions{Enabled: true, Method: "motion", Seconds: 3, Window: 39, Overlap: 22, Resume: true}}
	size := video.RecoveryBytes(p.Width, p.Height)
	cp := &VideoCheckpoint{memory: newWanReference(size), step: 1, size: size, seed: 42}
	defer cp.Close()
	if cp.memory.view == nil {
		t.Fatal("shared mapping unavailable")
	}
	if err := cp.memory.view(4, func(data []byte) error {
		binary.LittleEndian.PutUint32(data, 1)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	t.Setenv("WILDIMAGE_FAKE_CHILD", "invalid-model")
	r := Request{Prompt: "literal --prompt ; &", Video: video, OutputPath: filepath.Join(cfg.OutputDir, "movie.webm"),
		VideoCheckpoint: cp, SaveVideoCheckpoint: func(*VideoCheckpoint) { panic("storage failed") }}
	_, err = engine.Run(t.Context(), p, r, nil)
	if err == nil || !strings.Contains(err.Error(), "video checkpoint callback failed: storage failed") || cp.Step() != 1 || engine.Status().Running {
		t.Fatalf("checkpoint writer did not stop cleanly: step=%d err=%v", cp.Step(), err)
	}
}

func BenchmarkLongVideoDiskCheckpoint(b *testing.B) {
	v := VideoOptions{Long: &LongVideoOptions{Enabled: true, Seconds: 15, Resume: true}}
	size := v.LongLatentBytes(960, 960)
	m := newWanReference(16 + 2*size)
	if m.view == nil {
		b.Fatal("mapping unavailable")
	}
	defer m.release()
	if err := m.view(int(m.size), func(data []byte) error {
		for i := 16; i < len(data); i++ {
			data[i] = byte(i)
		}
		binary.LittleEndian.PutUint32(data, 1)
		return nil
	}); err != nil {
		b.Fatal(err)
	}
	cp := &VideoCheckpoint{memory: m, step: 1, size: m.size, seed: 123}
	path := filepath.Join(b.TempDir(), "bench.wanstep")
	b.SetBytes(size)
	b.ResetTimer()
	for range b.N {
		if err := cp.Save(path); err != nil {
			b.Fatal(err)
		}
	}
}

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
	if err := m.view(4, nil); !errors.Is(err, os.ErrInvalid) {
		t.Fatal("missing mapping consumer", err)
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

func TestWanReferenceCopiesShareLifetime(t *testing.T) {
	m := newWanReference(32)
	if m.view == nil {
		t.Fatal("mapping unavailable")
	}
	alias := m
	m.release()
	// The OS can recycle a handle immediately after close.
	next := newWanReference(32)
	defer next.release()
	if next.view == nil {
		t.Fatal("second mapping unavailable")
	}
	if err := alias.view(4, func([]byte) error {
		t.Fatal("accessed an unrelated mapping")
		return nil
	}); !errors.Is(err, os.ErrClosed) {
		t.Fatalf("expected a closed mapping, got %v", err)
	}
	alias.release()
	if err := next.view(4, func([]byte) error { return nil }); err != nil {
		t.Fatalf("closing a copy affected the new mapping: %v", err)
	}
}

func TestWanCheckpointChangedDuringVerification(t *testing.T) {
	const size = 4096
	data := make([]byte, 16+2*size)
	binary.LittleEndian.PutUint32(data, 1)
	c := &VideoCheckpoint{step: 1, size: int64(len(data))}
	c.memory.view = func(n int, use func([]byte) error) error { return use(data[:n]) }
	path := filepath.Join(t.TempDir(), "video.wanstep")
	if err := c.Save(path); err != nil {
		t.Fatal(err)
	}
	// Mutate the file after the header and size were accepted. Comparing
	// just the prefix would release the only loadable copy.
	c.memory.view = func(n int, use func([]byte) error) error {
		if err := os.Truncate(path, 32+size+1); err != nil {
			t.Fatal(err)
		}
		return use(data[:n])
	}
	if err := c.VerifySaved(path, size, 1); err == nil {
		t.Fatal("accepted a changed checkpoint")
	}
}

func TestWanCheckpointRoundTrip(t *testing.T) {
	for _, step := range []int{1, 2} {
		const size = 65536 + 1024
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
		if err := c.VerifySaved(p, size, 4); err != nil {
			t.Fatal(err)
		}
		c.seed++
		if err := c.VerifySaved(p, size, 4); err == nil {
			t.Fatal("accepted another generation with the same step")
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
	ref, step, err := (RunnerStatus{}).prepareWanRecovery(p, r)
	if err != nil {
		t.Fatal(err)
	}
	defer step.release()
	defer ref.release()
	// RGB needs 49 MiB. Three more MiB fit the step (2.125 MiB) but not both caches.
	if ref.size != 0 || step.size == 0 {
		t.Fatalf("reference=%d checkpoint=%d", ref.size, step.size)
	}
	if err := step.view(4, func(data []byte) error {
		binary.LittleEndian.PutUint32(data, 1)
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	r.VideoCheckpoint = &VideoCheckpoint{memory: step, step: 1, size: step.size, seed: 42}
	p.MaxRAMMiB = 51
	if _, _, err := (RunnerStatus{}).prepareWanRecovery(p, r); err == nil || !strings.Contains(err.Error(), "RAM") || r.VideoCheckpoint.Step() != 1 {
		t.Fatalf("resume must retain the saved step when the cap is too low: %v", err)
	}
	p.MaxRAMMiB = 49
	r.VideoCheckpoint = nil
	ref2, step2, err := (RunnerStatus{}).prepareWanRecovery(p, r)
	defer ref2.release()
	defer step2.release()
	if err != nil || ref2.size != 0 || step2.size != 0 {
		t.Fatalf("optional data crowded out RGB: %v %v %v", ref2.size, step2.size, err)
	}
}

func TestVideoCheckpointEarlyAdmissionAndChunkedRead(t *testing.T) {
	const size = 4<<20 + 17
	path := filepath.Join(t.TempDir(), "video.wanstep")
	data := make([]byte, 16+size*2)
	binary.LittleEndian.PutUint32(data, 1)
	data[len(data)-1] = 77
	c := &VideoCheckpoint{step: 1, size: int64(len(data)), seed: 912}
	c.memory.view = func(n int, use func([]byte) error) error { return use(data[:n]) }
	if err := c.Save(path); err != nil {
		t.Fatal(err)
	}
	// Independently verify that on-disk headers remain compatible with older builds.
	f, h, err := openVideoCheckpoint(path, size, 8)
	if err != nil {
		t.Fatal(err)
	}
	f.Close()
	want := h.Checksum
	h.Checksum = 0
	sum := crc32.NewIEEE()
	if err := binary.Write(sum, binary.LittleEndian, h); err != nil {
		t.Fatal(err)
	}
	sum.Write(data[16+size:])
	if sum.Sum32() != want {
		t.Fatal("checksum format changed")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := LoadVideoCheckpointForJob(ctx, path, size, 8, 1, 912); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	loaded, err := LoadVideoCheckpointForJob(t.Context(), path, size, 8, 1, 912)
	if err != nil {
		t.Fatal(err)
	}
	loaded.Close()
	// Corrupt just the end. A mismatched job must be rejected at the header.
	file, err := os.OpenFile(path, os.O_WRONLY, 0)
	if err != nil {
		t.Fatal(err)
	}
	_, err = file.WriteAt([]byte{1}, 32+size-1)
	file.Close()
	if err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct {
		step int
		seed int64
		msg  string
	}{{2, 912, "seed"}, {1, 42, "seed"}, {1, 912, "corrompido"}} {
		loaded, err := LoadVideoCheckpointForJob(t.Context(), path, size, 8, test.step, test.seed)
		if loaded != nil || err == nil || !strings.Contains(err.Error(), test.msg) {
			t.Fatalf("got %v for %+v", err, test)
		}
	}
}
