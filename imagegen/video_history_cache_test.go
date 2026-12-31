package imagegen

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestHistoryCacheLeaseLifecycle(t *testing.T) {
	if runtime.GOOS != "windows" && runtime.GOOS != "linux" {
		t.Skip("no anonymous video mapping")
	}
	var c VideoHistoryCache
	defer c.Forget("")
	var key [32]byte
	a := c.lease("river", key, 257)
	if a == nil || c.lease("other", key, 257) != nil {
		t.Fatal("overlapping history mappings")
	}
	c.done(a)
	if c.entry != nil || a.memory.size != 0 {
		t.Fatal("incomplete mapping retained")
	}
	a = c.lease("river", key, 257)
	if a == nil {
		t.Fatal("no memory")
	}
	if err := a.memory.view(1, func(b []byte) error { b[0] = 5; return nil }); err != nil {
		t.Fatal(err)
	}
	c.done(a)
	c.Forget("unrelated")
	if c.lease("river", key, 257) != a {
		t.Fatal("missed ready entry")
	}
	c.Forget("river")
	if a.memory.size == 0 || c.lease("other", key, 257) != nil {
		t.Fatal("evicted live mapping")
	}
	c.done(a)
	if c.entry != nil || a.memory.size != 0 {
		t.Fatal("detached mapping not released after child")
	}
}

func TestHistoryCacheReuseAndInvalidation(t *testing.T) {
	if runtime.GOOS != "windows" && runtime.GOOS != "linux" {
		t.Skip("no anonymous video mapping")
	}
	dir := t.TempDir()
	put := func(name, text string) string {
		file := filepath.Join(dir, name)
		if err := os.WriteFile(file, []byte(text), 0600); err != nil {
			t.Fatal(err)
		}
		return file
	}
	put("history.rgb", "abcd")
	put("wildimage-runtime.json", "manifest")
	p := Profile{ModelID: MiniMaxVideoI2V, VAE: put("vae", "vae"), Width: 960, Height: 960, VAETiling: true}
	cfg := Config{RunnerPath: filepath.Join(dir, "sd-cli"), ConditioningCacheMiB: 8}
	v := &VideoOptions{Frames: 90, Long: &LongVideoOptions{Enabled: true, Seconds: 3, Window: 90, Overlap: 56, Method: "motion"}, History: &VideoHistory{ID: "a", Frames: 100, Prefix: 56}}
	r := Request{Video: v}
	status := RunnerStatus{MiniMaxHistoryCache: true, MiniMaxVideoHistory: true, MiniMaxHistoryTrim: true}
	var c VideoHistoryCache
	defer c.Forget("")
	var env []string
	run := func(hit bool) {
		t.Helper()
		cmd := &exec.Cmd{Dir: dir, Env: env}
		done := c.bind(context.Background(), cmd, p, r, cfg, imageGPUResident, status, nil)
		if done == nil {
			t.Fatal("expected a mapping")
		}
		defer done()
		m := c.entry.memory
		if len(cmd.Env) != len(env)+1 || !strings.HasPrefix(cmd.Env[len(env)], "WILDLLAMA_H3_HISTORY_CACHE=") || m.size != 1+int64(p.Width/16*p.Height/16*(2+5*((v.History.Prefix-5)/17))*24*4) {
			t.Fatal("incorrect mapping", m.size)
		}
		err := m.view(1, func(data []byte) error {
			if (data[0] == 5) != hit {
				t.Errorf("expected hit=%t, flag=%v", hit, data[0])
			}
			data[0] = 5
			return nil
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	run(false)
	r.Seed, r.Prompt = 42, "A new shot"
	run(true)
	p.LoRAs = []LoRA{{Path: "missing", Scale: 0}}
	run(true)
	p.LoRAs = append(p.LoRAs, LoRA{Path: put("adapter", "a"), Scale: 0.5})
	run(false)
	p.LoRAs[1].Description, p.LoRAs[1].Preset = "updated note", "preset"
	run(true)
	if p.LoRAs[1].Description == "" || p.LoRAs[1].Preset == "" {
		t.Fatal("cache changed profile notes")
	}
	p.LoRAs[1].Scale = 0.75
	run(false)
	cfg.cudaCC = 120
	run(false)
	env = []string{"WILDIMAGE_H3_FRAME_CONV=0"}
	run(false)
	env = append(env, "WILDIMAGE_CONDITION_NAMESPACE=new-prompt")
	run(true)
	env = append(env, "wildimage_h3_frame_conv=1")
	run(runtime.GOOS != "windows")
	env = append(env, "WILDIMAGE_H3_FRAME_CONV=0")
	run(runtime.GOOS != "windows")
	env = nil
	run(false)
	put("history.rgb", "dcba")
	run(false)
	run(true)
	v.History.Prefix = 22
	run(false)
	p.VAE = put("other.vae", "another")
	run(false)
	p.VAETiling = false
	run(false)
	put("wildimage-runtime.json", "another manifest")
	run(false)
	v.History.ID = "b"
	run(false)
	c.Forget("b")
	run(false)
	bypass := func() {
		t.Helper()
		cmd := &exec.Cmd{Dir: dir}
		if done := c.bind(context.Background(), cmd, p, r, cfg, imageGPUResident, status, nil); done != nil {
			done()
			t.Fatal("unexpected mapping")
		}
	}
	cfg.ConditioningCacheMiB = 0
	bypass()
	cfg.ConditioningCacheMiB = 1
	bypass()
	cfg.ConditioningCacheMiB = 256
	p.MaxRAMMiB = 128
	bypass()
	// Run passes the *child's* remaining budget after subtracting the two
	// recovery slots. Admit a cached edit at the actual RGB8 boundary.
	v.History.Prefix = 56
	v.Long.Window = 141
	v.Long.Resume = true
	p.MaxRAMMiB = 1024
	if err := v.CheckFrameMemory(p, 0); err != nil {
		t.Fatal(err)
	}
	p.MaxRAMMiB -= int((v.RecoveryBytes(p.Width, p.Height) + (1 << 20) - 1) >> 20)
	run(false)
	if int64(p.MaxRAMMiB)<<20 >= (RunnerStatus{}).frameWorkingBytes(*v, p)+c.entry.memory.size+(256<<20) {
		t.Fatal("fixture no longer exercises the previous cache refusal")
	}
	run(true)
	pixels := int64(p.Width * p.Height)
	child := pixels*int64(3*(v.OutputFrames()-51)) +
		v.LongLatentBytes(p.Width, p.Height) + c.entry.memory.size + (256 << 20)
	p.MaxRAMMiB = int((child + (1 << 20) - 1) >> 20)
	run(true)
	status.MiniMaxHistoryTrim = false
	bypass()
	status.MiniMaxHistoryTrim = true
	status.MiniMaxHistoryCache = false
	bypass()
	status.MiniMaxHistoryCache = true
	p.MaxRAMMiB--
	bypass()
	v.Long.Resume = false
	p.MaxRAMMiB = 0
	v.Long.Method = "context"
	bypass()
	v.Long.Method = "motion"
	v.History.Frames = 5
	bypass()
	v.History.Frames = 100
	r.VoiceReference = []byte{1}
	bypass()
	r.VoiceReference = nil
	p.VAEOnCPU = true
	bypass()
	p.VAEOnCPU = false
	r.VideoCheckpoint = &VideoCheckpoint{step: 1}
	bypass()
	r.VideoCheckpoint = nil
	run(true)
	r.Video = nil
	bypass()
}

func TestMiniMaxHistoryMatchesStagedAdapterContent(t *testing.T) {
	if runtime.GOOS != "windows" && runtime.GOOS != "linux" {
		t.Skip("no anonymous video mapping")
	}
	dir := t.TempDir()
	p := testProfile(t, dir)
	p.ModelID = MiniMaxVideoI2V
	p.LoRAs = []LoRA{{Path: filepath.Join(dir, "one.gguf"), Scale: 1}, {Path: "disabled"}, {Path: filepath.Join(dir, "two.gguf"), Scale: 0.25}}
	cfg := Config{RunnerPath: filepath.Join(dir, "sd-cli"), WorkDir: dir, ConditioningCacheMiB: 8}
	putModel(t, filepath.Join(dir, "wildimage-runtime.json"), []byte("manifest"))
	status := RunnerStatus{MiniMaxHistoryCache: true, MiniMaxVideoHistory: true}
	var cache VideoHistoryCache
	defer cache.Forget("")
	run := func(first, second string, hit bool) {
		t.Helper()
		job := t.TempDir()
		r := Request{loraAliases: true, loraDir: filepath.Join(job, "loras"),
			Video: &VideoOptions{Long: &LongVideoOptions{Enabled: true, Method: "motion", Seconds: 3, Window: 90, Overlap: 56},
				History: &VideoHistory{ID: "river", Prefix: 5, Frames: 80}}}
		putModel(t, filepath.Join(job, "history.rgb"), []byte("pixels"))
		putModel(t, filepath.Join(r.loraDir, "lora-0.gguf"), []byte(first))
		putModel(t, filepath.Join(r.loraDir, "lora-1.gguf"), []byte(second))
		var attempt conditioningAttempt
		env, err := attempt.environment(t.Context(), cfg, p, r, "native")
		if err != nil || len(attempt.stagedDigests) != 2 || attempt.stagedDigests[0] != digest([]byte(first)) || attempt.stagedDigests[1] != digest([]byte(second)) {
			t.Fatal("missing staged adapter fingerprints", attempt.stagedDigests, err)
		}
		cmd := &exec.Cmd{Dir: job, Env: env}
		if release := cache.bind(t.Context(), cmd, p, r, cfg, imageGPUResident, status, attempt.stagedDigests[:1]); release != nil {
			release()
			t.Fatal("history accepted an incomplete set of adapter fingerprints")
		}
		release := cache.bind(t.Context(), cmd, p, r, cfg, imageGPUResident, status, attempt.stagedDigests)
		if release == nil {
			t.Fatal("history depended on library paths after staging")
		}
		defer release()
		if err := cache.entry.memory.view(1, func(data []byte) error {
			if (data[0] == 5) != hit {
				t.Errorf("expected hit=%v, flag=%v", hit, data[0])
			}
			data[0] = 5
			return nil
		}); err != nil {
			t.Fatal(err)
		}
	}
	run("red", "blue", false)
	// The library has changed while the job was enqueued. The actual
	// staged bytes, ordering and scales must control reuse.
	putModel(t, p.LoRAs[0].Path, []byte("pink"))
	run("red", "blue", true)
	run("pink", "blue", false)
	run("blue", "pink", false)
	run("blue", "pink", true)
	p.LoRAs[0].Scale = 0.8
	run("blue", "pink", false)
}

func TestMiniMaxHistoryCacheShortDecode(t *testing.T) {
	v := VideoOptions{Long: &LongVideoOptions{Enabled: true, Seconds: 1, Window: 39, Method: "motion"}, History: &VideoHistory{Prefix: 5}}
	p := Profile{ModelID: MiniMaxVideoI2V, Width: 640, Height: 480}
	s := RunnerStatus{MiniMaxVideoHistory: true, MiniMaxHistoryCache: true}
	// For a short continuation, the padded encoder group is larger than
	// all 29 decoded frames. Its RGB read strip is capped at 64 Ki pixels.
	want := int64(640*480*17*12+3*65536) + v.LongLatentBytes(640, 480)
	if got := s.frameWorkingBytes(v, p); got != want {
		t.Fatalf("short history estimate = %d, want %d", got, want)
	}
	s.MiniMaxHistoryCache = false
	if got := s.frameWorkingBytes(v, p); got != (RunnerStatus{}).frameWorkingBytes(v, p) {
		t.Fatalf("legacy estimate changed to %d", got)
	}
}

func TestMiniMaxStreamedHistoryAdmission(t *testing.T) {
	p := testProfile(t, t.TempDir())
	p.Width, p.Height, p.MaxRAMMiB = 320, 256, 32
	p.AudioVAE, p.Sampler, p.Scheduler, p.Sigmas, p.Steps = p.VAE, "euler", "discrete", "", 8
	v := VideoOptions{Frames: 56, FPS: 24, Long: &LongVideoOptions{
		Enabled: true, Method: "motion", Seconds: 3, Window: 141, Overlap: 56, Resume: true,
	}}
	if err := v.WithSource(VideoSource{ID: "test", Frames: 99}, true); err != nil {
		t.Fatal(err)
	}
	r := Request{Video: &v, Prompt: "river"}
	s := RunnerStatus{MiniMaxVideoHistory: true, MiniMaxHistoryCache: true, MiniMaxHistoryTrim: true}
	for _, model := range []string{MiniMaxVideoT2V, MiniMaxTinyT2V} {
		p.ModelID = model
		if err := s.ValidateRequest(p, r); err != nil {
			t.Fatal(model, err)
		}
		total := uint64(320*256*3*77 + v.LongLatentBytes(320, 256) + v.RecoveryBytes(320, 256))
		if s.CheckFrameMemory(v, p, total) != nil || s.CheckFrameMemory(v, p, total-1) == nil {
			t.Fatal("wrong physical boundary including recovery")
		}
		if ValidateRequest(p, r) == nil {
			t.Fatal("unknown runner accepted a streaming-only budget")
		}
		noTrim := s
		noTrim.MiniMaxHistoryTrim = false
		if noTrim.ValidateRequest(p, r) == nil {
			t.Fatal("untrimmed decode was not charged")
		}
		if runtime.GOOS == "windows" || runtime.GOOS == "linux" {
			_, cp, err := s.prepareWanRecovery(p, r)
			if err != nil {
				t.Fatal(err)
			}
			size := cp.size
			cp.release()
			if size != v.RecoveryBytes(320, 256) {
				t.Fatal("missing recovery reserve")
			}
		}
	}
}

func TestHistoryCacheProgress(t *testing.T) {
	var w wanProgress
	w.restart(1)
	w.startH3(VideoOptions{Frames: 90}, RunnerStatus{})
	p, ok := w.observe("wildvideo h3 history reused", 8)
	if !ok || p.VideoPercent != 23 || !strings.Contains(p.Message, "RAM") {
		t.Fatal(p)
	}
	p, ok = w.observe("wildvideo h3 history audio", 8)
	if !ok || p.VideoPercent != 24 || !strings.Contains(p.Message, "áudio") {
		t.Fatal(p)
	}
}
