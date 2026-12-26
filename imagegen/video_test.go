package imagegen

import (
	"bytes"
	"encoding/binary"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestWanVideoPosterPreservesExactMiddlePacket(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("testdata", "wan-five-frames.webm"))
	require.NoError(t, err)
	// Give each same-sized VP8 keyframe a distinct byte and retain its native packet.
	marker := []byte{0x9d, 0x01, 0x2a}
	var offsets []int
	for at := 0; at < len(data); {
		i := bytes.Index(data[at:], marker)
		if i < 0 {
			break
		}
		start := at + i - 3
		offsets = append(offsets, start)
		data[start+12] ^= byte(len(offsets))
		at = start + 13
	}
	require.Len(t, offsets, 5)
	path := filepath.Join(t.TempDir(), "video.webm")
	require.NoError(t, os.WriteFile(path, data, 0600))
	f, err := os.Open(path)
	require.NoError(t, err)
	defer f.Close()
	poster, err := MiddleVideoWebP(f, len(offsets))
	require.NoError(t, err)
	require.Equal(t, "WEBPVP8 ", string(poster[8:16]))
	size := int(binary.LittleEndian.Uint32(poster[16:20]))
	require.Equal(t, data[offsets[2]:offsets[2]+size], poster[20:20+size])
}

func TestMiniMaxLongestClipAndPoster(t *testing.T) {
	const frames = 362
	// One small cluster per frame, each with a VP8 keyframe and an audio packet.
	data := []byte{0x1a, 0x45, 0xdf, 0xa3, 0x80, 0x18, 0x53, 0x80, 0x67, 0xff}
	for i := range frames {
		data = append(data, 0x1f, 0x43, 0xb6, 0x75, 0x97, 0xa3, 0x8e, 0x81, 0, 0, 0x80,
			0, 0, 0, 0x9d, 0x01, 0x2a, 0, 0, 0, byte(i), 0xa3, 0x85, 0x82, 0, 0, 0x80, 0)
	}
	path := filepath.Join(t.TempDir(), "long.webm")
	require.NoError(t, os.WriteFile(path, data, 0600))
	require.NoError(t, checkWebM(path, frames, 0, 0, true))
	f, err := os.Open(path)
	require.NoError(t, err)
	defer f.Close()
	poster, err := MiddleVideoWebP(f, frames)
	require.NoError(t, err)
	require.Equal(t, byte(frames/2), poster[len(poster)-1])
}

func TestVideoFrameMemoryLimits(t *testing.T) {
	wan := Profile{ModelID: WanRapidI2V, Width: 1024, Height: 768}
	long := VideoOptions{Frames: 4093, FPS: 22}
	require.NoError(t, long.ValidateFor(wan))
	require.ErrorContains(t, long.CheckFrameMemory(wan, 32<<30), "Reduza os quadros")
	wan.Width, wan.Height = 4096, 4096
	require.ErrorContains(t, long.ValidateFor(wan), "tensor de ruído")
	// The packed H3 output fits even though a float32 copy of the clip would exceed this cap.
	h3 := Profile{ModelID: MiniMaxVideoI2V, Width: 1024, Height: 768, MaxRAMMiB: 1024}
	clip := VideoOptions{Frames: 362, FPS: 24}
	require.Equal(t, int64(1024*768*362*3), clip.FrameBufferBytes(h3))
	require.NoError(t, clip.CheckFrameMemory(h3, 32<<30))
	h3.MaxRAMMiB = 512
	require.ErrorContains(t, clip.CheckFrameMemory(h3, 32<<30), "perfil permite 512 MiB")
}

func TestWanVideoChecksLatentLimitAtEffectiveDimensions(t *testing.T) {
	p := testProfile(t, t.TempDir())
	p.ModelID, p.MaxRAMMiB = WanRapidT2V, 0
	r := Request{Prompt: "test", Width: 4096, Height: 4096, Video: &VideoOptions{Frames: 4093, FPS: 16}}
	require.ErrorContains(t, ValidateRequest(p, r), "tensor de ruído")
	p.Width, p.Height, r.Width, r.Height = r.Width, r.Height, p.Width, p.Height
	require.NoError(t, ValidateRequest(p, r))
	p.ModelID, p.PreserveReferenceSize, p.VisionEncoder = WanRapidI2V, true, p.DiffusionModel
	p.Width, p.Height = 64, 64
	r.ReferenceImages = []string{filepath.Join(t.TempDir(), "source.png")}
	referenceSizeHeader(t, r.ReferenceImages[0], 4096, 4096)
	require.ErrorContains(t, ValidateRequest(p, r), "tensor de ruído")
}

func TestWanVideoLateFailurePreservesCompletedFile(t *testing.T) {
	dir := t.TempDir()
	exe, err := os.Executable()
	require.NoError(t, err)
	config := Config{RunnerPath: exe, WorkDir: filepath.Join(dir, "work"), ModelsDir: filepath.Join(dir, "models"), OutputDir: filepath.Join(dir, "outputs")}
	engine, err := NewEngine(config)
	require.NoError(t, err)
	defer engine.Close()
	fixture, err := filepath.Abs(filepath.Join("testdata", "wan-five-frames.webm"))
	require.NoError(t, err)
	log := filepath.Join(dir, "attempts.jsonl")
	t.Setenv("WILDIMAGE_FAKE_CHILD", "saved-video-oom")
	t.Setenv("WILDIMAGE_FAKE_WEBM", fixture)
	t.Setenv("WILDIMAGE_FAKE_ATTEMPTS", log)
	p := testProfile(t, dir)
	p.ModelID, p.Sampler, p.Scheduler, p.Sigmas = WanRapidT2V, "euler_a", "beta", ""
	r := Request{Prompt: "literal --prompt ; &", Seed: 42, OutputPath: filepath.Join(config.OutputDir, "clip.webm"), Video: &VideoOptions{Frames: 5, FPS: 16}}
	result, err := engine.Run(t.Context(), p, r, func(event Progress) {
		if event.Phase == "starting" {
			// Reusing the caller's options must not invalidate this attempt.
			r.Video.Frames = 9
		}
	})
	require.Error(t, err)
	require.Equal(t, 9, r.Video.Frames)
	require.Equal(t, r.OutputPath, result.Path, "%v", err)
	require.NoError(t, checkWebM(result.Path, 5, 64, 64, false))
	require.Len(t, imageAttempts(t, log), 1)
	p.Width, p.Height, p.MaxRAMMiB, r.Video.Frames = 480, 832, 512, 221
	require.ErrorContains(t, validateImageInputs(p, r), "tensor RGB")
}

func TestWanVideoNativeProgress(t *testing.T) {
	var last Progress
	log := progressLog{video: true, start: time.Now(), expectedSteps: 7, callback: func(v Progress) { last = v }}
	for _, stage := range []struct{ native, phase string }{
		{"sampling using Euler A method", "preparing"},
		{"IMG2VID", "encoding"},
		{"|### | 2/7 - 3.5s/it", "encoding"},
		{"generate_video 480x832x221", "sampling"},
		{"|#### | 5/7 - 370.00MB/s", "sampling"},
		{"|#### | 3/7 - 1.5s/it", "sampling"},
		{"generating latent video completed, taking 4.2s", "decoding"},
		{"|### | 2/5 - 1.0s/it", "decoding"},
		{"decode_first_stage completed, taking 0.31s", "saving"},
	} {
		log.line(stage.native)
		require.Equal(t, stage.phase, last.Phase, stage.native)
		if strings.HasSuffix(stage.native, "MB/s") {
			require.NotEqual(t, 5, last.Current)
			require.Contains(t, log.tail(), stage.native)
		}
	}
}

const wanCapacityLog = "[W] execution engine cannot make enough memory available on CUDA0: need 25867.16 MB device / 29478.31 MB budget, available 11261.82 MB device / 15027.73 MB budget"

func TestWanVideoMeasuredCapacity(t *testing.T) {
	diagnostic := WanVRAMShortfall(wanCapacityLog)
	for _, amount := range []string{"25,3 GiB", "11,0 GiB", "28,8 GiB", "14,7 GiB"} {
		require.Contains(t, diagnostic, amount)
	}
	log := progressLog{video: true}
	for _, chunk := range []string{"unrelated\x1b[32mline\r\n", wanCapacityLog + "\x1b", "[Kbar\r", "\n" + strings.Repeat("trailing line\n", 20)} {
		_, err := log.Write([]byte(chunk))
		require.NoError(t, err)
	}
	require.Equal(t, diagnostic, log.wan.vramShortfall)
	require.NotContains(t, log.tail(), "CUDA0")
	log.wan.restart(1)
	require.Empty(t, log.wan.vramShortfall)
	require.Empty(t, WanVRAMShortfall("SageAttention FP8: unsupported tensor layout"))
	budgetOnly := WanVRAMShortfall(strings.Replace(wanCapacityLog, "11261.82 MB device", "unknown device", 1))
	require.NotContains(t, budgetOnly, "livres")
	require.Contains(t, budgetOnly, "14,7 GiB")
	deviceOnly := WanVRAMShortfall(strings.Replace(wanCapacityLog, "15027.73 MB budget", "unlimited budget", 1))
	require.Contains(t, deviceOnly, "11,0 GiB")
	require.NotContains(t, deviceOnly, "orçamento")
}

func TestNativeLogDelimitersAcrossWrites(t *testing.T) {
	for _, chunkSize := range []int{1, 2, 3, 17, 1000} {
		log := progressLog{video: true}
		data := []byte("alpha\x1b[31m\r\nbravo\x1b[Kcharlie\rdelta\necho\x1b[")
		for len(data) > 0 {
			n := min(len(data), chunkSize)
			_, err := log.Write(data[:n])
			require.NoError(t, err)
			data = data[n:]
		}
		log.flush()
		require.Equal(t, []string{"alpha\x1b[31m", "bravo", "charlie", "delta", "echo\x1b["}, log.lines)
	}
}

func TestWanVideoCPUFallbackRequiresOptIn(t *testing.T) {
	dir := t.TempDir()
	exe, err := os.Executable()
	require.NoError(t, err)
	config := Config{RunnerPath: exe, WorkDir: filepath.Join(dir, "work"), ModelsDir: filepath.Join(dir, "models"), OutputDir: filepath.Join(dir, "outputs")}
	engine, err := NewEngine(config)
	require.NoError(t, err)
	defer engine.Close()
	p := testProfile(t, dir)
	p.ModelID, p.Sampler, p.Scheduler, p.Sigmas = WanRapidT2V, "euler_a", "beta", ""
	t.Setenv("WILDIMAGE_FAKE_CHILD", "gpu-oom-then-cpu")
	t.Setenv("WILDLLAMA_WAN_ATTENTION", "inherited-value-must-be-ignored")
	for _, tc := range []struct {
		name      string
		attention string
		allow     bool
		backends  []string
	}{
		{"default", "", false, []string{"cuda0", "cuda0"}},
		{"strict", WanAttentionSageFP8, true, []string{"cuda0", "cuda0"}},
		{"measured", WanAttentionSageFP8, true, []string{"cuda0", "cuda0"}},
		{"opt-in", "", true, []string{"cuda0", "cuda0", "cpu"}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			log := filepath.Join(dir, tc.name+".jsonl")
			t.Setenv("WILDIMAGE_FAKE_ATTEMPTS", log)
			r := Request{Prompt: "literal --prompt ; &", OutputPath: filepath.Join(config.OutputDir, tc.name+".webm"), Video: &VideoOptions{Frames: 5, FPS: 16, AllowCPUFallback: tc.allow}}
			r.Video.AttentionBackend = tc.attention
			t.Setenv("WILDIMAGE_FAKE_EXPECT_WAN_ATTENTION", r.Video.AttentionBackend)
			if tc.name == "measured" {
				t.Setenv("WILDIMAGE_FAKE_WAN_CAPACITY", "1")
			}
			var memoryIssue string
			_, err := engine.Run(t.Context(), p, r, func(event Progress) {
				if event.Phase == "gpu_memory_limit" {
					memoryIssue = event.Message
				}
			})
			if tc.name == "measured" {
				require.Equal(t, WanVRAMShortfall(wanCapacityLog), memoryIssue)
				require.ErrorContains(t, err, memoryIssue)
				require.ErrorContains(t, err, "exit status 75")
			} else if tc.attention == WanAttentionSageFP8 {
				require.ErrorContains(t, err, "SageAttention")
			}
			if !tc.allow {
				require.ErrorContains(t, err, "VRAM")
			}
			attempts := imageAttempts(t, log)
			require.Len(t, attempts, len(tc.backends))
			for i, args := range attempts {
				require.Equal(t, tc.backends[i], imageArgument(t, args, "--backend"))
			}
		})
	}
}

func TestWanVideoPreservesExplicitSageAttentionOnRejection(t *testing.T) {
	dir := t.TempDir()
	exe, err := os.Executable()
	require.NoError(t, err)
	config := Config{RunnerPath: exe, WorkDir: filepath.Join(dir, "work"), ModelsDir: filepath.Join(dir, "models"), OutputDir: filepath.Join(dir, "outputs")}
	engine, err := NewEngine(config)
	require.NoError(t, err)
	defer engine.Close()
	p := testProfile(t, dir)
	p.ModelID, p.Sampler, p.Scheduler, p.Sigmas = WanRapidT2V, "euler_a", "beta", ""
	attemptFile := filepath.Join(dir, "attempts.jsonl")
	t.Setenv("WILDIMAGE_FAKE_CHILD", "wan-attention-unsupported")
	t.Setenv("WILDIMAGE_FAKE_ATTEMPTS", attemptFile)
	t.Setenv("WILDIMAGE_FAKE_EXPECT_WAN_ATTENTION", WanAttentionSageFP8)
	video := &VideoOptions{Frames: 5, FPS: 16, AttentionBackend: WanAttentionSageFP8}
	r := Request{Prompt: "literal --prompt ; &", Seed: 1234, OutputPath: filepath.Join(config.OutputDir, "clip.webm"), Video: video}
	_, err = engine.Run(t.Context(), p, r, nil)
	require.ErrorContains(t, err, "SageAttention FP8: unsupported tensor layout")
	attempts := imageAttempts(t, attemptFile)
	require.Len(t, attempts, 1)
	require.Equal(t, "cuda0", imageArgument(t, attempts[0], "--backend"))
}

func TestWanVideoAttentionTracksExecution(t *testing.T) {
	var w wanProgress
	w.observe("selected sage_fp8", 4)
	require.Empty(t, w.attentionUsed)
	_, publish := w.observe("wildvideo attention sage_fp8", 4)
	require.False(t, publish)
	require.Equal(t, WanAttentionSageFP8, w.attentionUsed)
	w.restart(1)
	require.Empty(t, w.attentionUsed)
	w.observe("wildvideo attention cute", 4)
	require.Equal(t, WanAttentionCuTe, w.attentionUsed)
}

func TestWanVideoProgressAcrossSegmentsAndRetry(t *testing.T) {
	var w wanProgress
	w.restart(1)
	events := []string{"img2vid", "get_clip_vision_output completed", "wildvideo tile 1/4",
		"wildvideo chunk 2/4", "wildvideo stage text", "generate_video 480x832x221",
		"wildvideo segment 0/42", "wildvideo segment 21/42", "|### | 1/4 - 6.5s/it",
		"wildvideo segment 0/42", "wildvideo segment 20/42"}
	last := 0
	for _, event := range events {
		p, ok := w.observe(event, 4)
		require.True(t, ok, event)
		require.GreaterOrEqual(t, p.VideoPercent, last, event)
		last = p.VideoPercent
	}
	_, ok := w.observe("|##### | 256/256 - 12.0mb/s", 4)
	require.False(t, ok)
	restored, ok := w.observe("wan restored 64.00 mib of weights from ram", 4)
	require.True(t, ok)
	require.True(t, restored.VideoHostWeights)
	require.Equal(t, "sampling", restored.Phase)
	require.Greater(t, last, 45)
	w.restart(1)
	p, ok := w.observe("img2vid", 4)
	require.True(t, ok)
	require.Equal(t, 2, p.VideoAttempt)
	require.Equal(t, last, p.VideoPercent)
	for _, event := range []string{"wildvideo reference reused", "generate_video 480x832x221", "wildvideo segment 122/122", "|### | 1/4 - 259.66s/it", "wildvideo segment 1/122"} {
		p, ok = w.observe(event, 4)
		require.True(t, ok, event)
		require.Equal(t, last, p.VideoPercent, event)
	}
	p, ok = w.observe("wildvideo segment 122/122", 4)
	require.True(t, ok)
	require.Equal(t, 58, p.VideoPercent)
}

func TestWanVideoModesAndArguments(t *testing.T) {
	p := Profile{ModelID: WanRapidI2V, Sampler: "euler_a", Scheduler: "beta", DiffusionModel: "wan.gguf", TextEncoder: "umt5.gguf", VisionEncoder: "clip.safetensors", VAE: "vae.safetensors", StageComponents: true, OffloadToCPU: true, VAETiling: true}
	r := Request{Video: &VideoOptions{Frames: 33, FPS: 16}, ReferenceImages: []string{"first.png"}}
	require.NoError(t, validateVideoMode(p, r))
	args := buildArguments(p, r, "dir", "film.webm", 42)
	for _, pair := range [][]string{{"-M", "vid_gen"}, {"--init-img", "first.png"}, {"--clip_vision", p.VisionEncoder}, {"--t5xxl", p.TextEncoder}, {"--stage-components", "on"}, {"--auto-fit", "on"}, {"--video-frames", "33"}, {"--fps", "16"}, {"--sampling-method", "euler_a"}, {"--scheduler", "beta"}} {
		require.Contains(t, strings.Join(args, "\x00")+"\x00", pair[0]+"\x00"+pair[1]+"\x00")
	}
	require.NotContains(t, args, "--llm")
	p.ModelID = WanRapidT2V
	require.Error(t, validateVideoMode(p, r))
	r.ReferenceImages = nil
	require.NoError(t, validateVideoMode(p, r))
	args = buildArguments(p, r, "dir", "film.webm", 42)
	require.NotContains(t, args, "--clip_vision")
	require.NotContains(t, args, "--init-img")
	r.Video.Frames = 32
	require.Error(t, validateVideoMode(p, r))
	r.Video.Frames = 4093
	require.NoError(t, validateVideoMode(p, r))
	require.Equal(t, "4093", imageArgument(t, buildArguments(p, r, "dir", "film.webm", 42), "--video-frames"))
	r.Video.Frames += 4
	require.Error(t, validateVideoMode(p, r))
}

func TestWanRestoresOnlyPublishedSamplerSteps(t *testing.T) {
	var w wanProgress
	w.restart(1)
	_, emitted := w.observe("wildvideo saved step 1/4 in ram", 4)
	require.False(t, emitted)
	require.Equal(t, 1, w.savedStep)
	w.restart(1)
	p, ok := w.observe("wildvideo resumed step 1/4", 4)
	require.True(t, ok)
	require.Equal(t, 1, p.Current)
	require.Equal(t, 44, p.VideoPercent)
	p, ok = w.observe("wildvideo segment 61/122", 4)
	require.True(t, ok)
	require.Equal(t, 51, p.VideoPercent)
	require.Contains(t, p.Message, "passo 2/4")
	_, _ = w.observe("wildvideo saved step 3/12 in ram", 4)
	require.Equal(t, 1, w.savedStep)
}

func TestWanVideoRejectsInvalidFrameBeforePublication(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("testdata", "wan-five-frames.webm"))
	require.NoError(t, err)
	// Damage a non-middle frame while preserving the EBML sizes and count.
	offset := bytes.LastIndex(data, []byte{0x9d, 0x01, 0x2a}) - 3
	require.Positive(t, offset)
	for _, test := range []struct {
		name string
		at   int
		mask byte
	}{
		{"laced block", -1, 2},
		{"invisible block", -1, 8},
		{"hidden VP8 frame", 0, 16},
		{"reserved VP8 version", 0, 8},
		{"broken keyframe", 3, 1},
		{"frame size disagrees with track", 6, 1},
		{"truncated first partition", 2, 128},
	} {
		t.Run(test.name, func(t *testing.T) {
			bad := bytes.Clone(data)
			bad[offset+test.at] ^= test.mask
			dir := t.TempDir()
			partial, target := filepath.Join(dir, "part.webm"), filepath.Join(dir, "video.webm")
			require.NoError(t, os.WriteFile(partial, bad, 0600))
			require.Error(t, publishWebM(partial, target, 5, 64, 64, false))
			require.NoFileExists(t, target)
		})
	}
}

func TestWanVideoRejectsMissingTokenPartition(t *testing.T) {
	// A VP8 header followed by only the first partition has no token data.
	frame := []byte{0x30, 0, 0, 0x9d, 1, 0x2a, 64, 0, 64, 0, 0}
	require.Error(t, checkVideoKeyframe(bytes.NewReader(frame), int64(len(frame)), 64, 64))
}

func TestWanVideoOnlyPublishesCompleteOutput(t *testing.T) {
	data, err := os.ReadFile(filepath.Join("testdata", "wan-five-frames.webm"))
	require.NoError(t, err)
	dir := t.TempDir()
	part, target := filepath.Join(dir, "part.webm"), filepath.Join(dir, "video.webm")
	require.NoError(t, os.WriteFile(part, data[:len(data)/2], 0600))
	require.Error(t, publishWebM(part, target, 5, 64, 64, false))
	require.NoFileExists(t, target)
	require.NoError(t, os.WriteFile(part, data, 0600))
	require.Error(t, publishWebM(part, target, 9, 64, 64, false))
	require.ErrorContains(t, publishWebM(part, target, 5, 128, 64, false), "expected 128x64")
	require.NoError(t, publishWebM(part, target, 5, 64, 64, false))
	require.FileExists(t, target)
	require.NoError(t, os.WriteFile(target, []byte("other completed job"), 0600))
	require.NoError(t, os.WriteFile(part, data, 0600))
	require.Error(t, publishWebM(part, target, 5, 64, 64, false))
	preserved, err := os.ReadFile(target)
	require.NoError(t, err)
	require.Equal(t, "other completed job", string(preserved))
}

func TestMiniMaxVideoNativeProfileAndAudio(t *testing.T) {
	p := testProfile(t, t.TempDir())
	p.ModelID, p.Sampler, p.Scheduler, p.Sigmas = MiniMaxVideoI2V, "euler", "discrete", ""
	p.AudioVAE = p.VAE
	p.Steps = 8
	r := Request{Video: &VideoOptions{Frames: 56, FPS: 24, AttentionBackend: "auto"}, ReferenceImages: []string{"first.png"}}
	require.NoError(t, validateVideoMode(p, r))
	args := buildArguments(p, r, "dir", "film.webm", 17)
	for _, pair := range [][2]string{{"--llm", p.TextEncoder}, {"--audio-vae", p.AudioVAE}, {"--flow-shift", "12"}, {"--init-img", "first.png"}, {"--video-frames", "56"}, {"--fps", "24"}, {"--sampling-method", "euler"}, {"--scheduler", "discrete"}} {
		require.Equal(t, pair[1], imageArgument(t, args, pair[0]))
	}
	require.NotContains(t, args, "--clip_vision")
	require.NotContains(t, args, "--t5xxl")
	p.ModelID = MiniMaxVideoT2V
	require.Error(t, validateVideoMode(p, r))
	r.ReferenceImages = nil
	require.NoError(t, validateVideoMode(p, r))
	r.Video.Frames = 362
	require.NoError(t, validateVideoMode(p, r))
	require.Equal(t, "362", imageArgument(t, buildArguments(p, r, "dir", "film.webm", 17), "--video-frames"))
	for _, bad := range []VideoOptions{{Frames: 33, FPS: 24}, {Frames: 379, FPS: 24}, {Frames: 56, FPS: 16}, {Frames: 56, FPS: 24, AttentionBackend: WanAttentionSageFP8}} {
		r.Video = &bad
		require.Error(t, validateVideoMode(p, r))
	}
	require.ErrorContains(t, checkWebM(filepath.Join("testdata", "wan-five-frames.webm"), 5, 64, 64, true), "audio")
	// Minimal EBML segment containing two video blocks interleaved with audio.
	data := []byte{0x1a, 0x45, 0xdf, 0xa3, 0x80, 0x18, 0x53, 0x80, 0x67, 0xff, 0x1f, 0x43, 0xb6, 0x75, 0x9c}
	for _, track := range []byte{0x81, 0x82, 0x81, 0x82} {
		data = append(data, 0xa3, 0x85, track, 0, 0, 0x80, 42)
	}
	path := filepath.Join(t.TempDir(), "audio-video.webm")
	require.NoError(t, os.WriteFile(path, data, 0600))
	require.NoError(t, checkWebM(path, 2, 0, 0, true))
}

func TestMiniMaxVideoVoiceReference(t *testing.T) {
	p := Profile{ModelID: MiniMaxVideoI2V}
	wav := make([]byte, 44+64000)
	copy(wav, "RIFF....WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x00\x7d\x00\x00\x00\xfa\x00\x00\x02\x00\x10\x00data")
	binary.LittleEndian.PutUint32(wav[4:], uint32(len(wav)-8))
	binary.LittleEndian.PutUint32(wav[40:], uint32(len(wav)-44))
	r := Request{Video: &VideoOptions{Frames: 56, FPS: 24}, ReferenceImages: []string{"prepared.png"}, VoiceReference: wav}
	require.NoError(t, validateVideoMode(p, r))
	for _, bad := range [][]byte{{}, wav[:43], wav[:len(wav)-1], append(wav, 0, 0), make([]byte, 640045)} {
		require.Error(t, validateVoiceReference(bad))
	}
	for _, mode := range []imageMemoryMode{imageGPUResident, imageRAMCPU} {
		args := buildArgumentsForMode(p, r, "dir", "out.webm", 17, mode)
		require.Equal(t, "prepared.png", imageArgument(t, args, "--ref-image"))
		require.Equal(t, filepath.Join("dir", "voice.wav"), imageArgument(t, args, "--ref-audio"))
		require.NotContains(t, args, "--init-img")
	}
	prompt := miniMaxVoicePrompt("From <image1> say \"Olá!\"", true)
	require.Contains(t, prompt, "<Picture 1> as the exact opening frame")
	require.Contains(t, prompt, "<Audio 1>: reference")
	require.True(t, strings.HasSuffix(prompt, "From <Picture 1> say \"Olá!\""))
	r.ReferenceImages = nil
	p.ModelID = MiniMaxVideoT2V
	require.NoError(t, validateVideoMode(p, r))
	args := buildArguments(p, r, "dir", "out.webm", 17)
	require.Contains(t, args, "--ref-audio")
	require.NotContains(t, args, "--ref-image")
	require.NotContains(t, miniMaxVoicePrompt("hello", false), "<Picture")
	require.Error(t, validateVideoMode(Profile{ModelID: WanRapidT2V}, r))
	r.Video = nil
	require.Error(t, validateVideoMode(Profile{}, r))
}

func TestMiniMaxVideoAttentionModes(t *testing.T) {
	for _, id := range []string{MiniMaxVideoI2V, MiniMaxVideoT2V, MiniMaxTinyI2V, MiniMaxTinyT2V} {
		p := Profile{ModelID: id}
		for _, choice := range []string{"", "auto", MiniMaxAttentionFlash, MiniMaxAttentionSage, MiniMaxAttentionFlash4, MiniMaxAttentionCuDNN} {
			v := VideoOptions{Frames: 56, FPS: 24, AttentionBackend: choice, AllowCPUFallback: true}
			require.NoError(t, v.ValidateFor(p))
			if choice == "" || choice == "auto" {
				require.Equal(t, MiniMaxAttentionFlash, v.AttentionPreferenceFor(p))
			} else {
				require.Equal(t, choice, v.AttentionPreferenceFor(p))
			}
			for _, mode := range []imageMemoryMode{imageGPUResident, imageRAMGPU, imageRAMCPU} {
				args := buildArgumentsForMode(p, Request{Video: &v}, "job", "out", 17, mode)
				require.Equal(t, "on", imageArgument(t, args, "--flash-attn"))
				require.Equal(t, choice == MiniMaxAttentionSage && mode != imageRAMCPU, slices.Contains(args, "--sage-attn"))
			}
			require.Equal(t, choice == MiniMaxAttentionSage, v.CPUFallbackError() != nil)
		}
	}
	for _, choice := range []string{MiniMaxAttentionFlash, MiniMaxAttentionSage, MiniMaxAttentionFlash4, MiniMaxAttentionCuDNN} {
		require.Error(t, (VideoOptions{Frames: 33, FPS: 16, AttentionBackend: choice}).ValidateFor(Profile{ModelID: WanRapidI2V}))
	}
}

func TestMiniMaxVideoAttentionDispatch(t *testing.T) {
	var w wanProgress
	for _, tc := range []struct{ line, want string }{
		{"wildvideo attention flash4 dense fp16 h3 rows=2560 keys=5091", "flash4"},
		{"wildvideo attention flash4 dense fp16 h3 rows=13 keys=5091", "flash4"},
		{"wildvideo attention fallback flash (unavailable H3 plan)", "mixed"},
		{"wildvideo attention flash dense fp16 h3 rows=384 keys=5091", "mixed"},
	} {
		_, ok := w.observe("12% "+tc.line, 8)
		require.False(t, ok)
		require.Equal(t, tc.want, w.attentionUsed)
	}
	w.restart(2)
	require.Empty(t, w.attentionUsed)
	w.observe("wildvideo attention cudnn dense fp16 h3 rows=9216 keys=34733", 8)
	require.Equal(t, MiniMaxAttentionCuDNN, w.attentionUsed)
	w.restart(3)
	w.observe("wildvideo attention sage h3", 8)
	require.Equal(t, MiniMaxAttentionSage, w.attentionUsed)
	w.restart(4)
	w.observe("wildvideo attention flash dense fp16 h3 rows=2048 keys=2048", 8)
	require.Equal(t, MiniMaxAttentionFlash, w.attentionUsed)
}

func TestMiniMaxVideoAttentionAvailability(t *testing.T) {
	legacy := RunnerStatus{}
	for _, choice := range []string{"", "auto", "flash", "sage"} {
		require.NoError(t, (VideoOptions{AttentionBackend: choice}).ValidateMiniMaxAttention(legacy))
	}
	for _, choice := range []string{"flash4", "cudnn", "cute", "invalid"} {
		require.Error(t, (VideoOptions{AttentionBackend: choice}).ValidateMiniMaxAttention(legacy))
	}
	fa := RunnerStatus{MiniMaxVideoFlash4: true}
	require.Error(t, (VideoOptions{AttentionBackend: "cudnn"}).ValidateMiniMaxAttention(fa))
	require.NoError(t, (VideoOptions{AttentionBackend: "flash4"}).ValidateMiniMaxAttention(fa))
}
