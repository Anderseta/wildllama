package imagegen

import (
	"context"
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestMiniMaxHistoryProgress(t *testing.T) {
	var w wanProgress
	w.restart(1)
	w.startH3(VideoOptions{Frames: 90}, RunnerStatus{})
	p, ok := w.observe("wildvideo h3 input 1/4", 8)
	if !ok || p.VideoPercent != 4 || !strings.Contains(p.Message, "1/4") {
		t.Fatal(p)
	}
	p, ok = w.observe("wildvideo tile 6/12", 8)
	if !ok || p.VideoPercent != 6 || !strings.Contains(p.Message, "7/12") {
		t.Fatal(p)
	}
	if _, ok := w.observe("wildvideo h3 input 3/5", 8); ok {
		t.Fatal("invalid history")
	}
	p, ok = w.observe("wildvideo h3 input 4/4", 8)
	if !ok || p.VideoPercent != 19 || strings.Contains(p.Message, "área") {
		t.Fatal(p)
	}
	p, ok = w.observe("wildvideo h3 history audio", 8)
	if !ok || p.VideoPercent != 24 || !strings.Contains(p.Message, "áudio") {
		t.Fatal(p)
	}
	p, ok = w.observe("wildvideo stage text", 8)
	if !ok || p.VideoPercent != 25 || w.h3Block != 0 {
		t.Fatal(p)
	}
}

func TestMiniMaxTrimmedHistoryDecodeProgress(t *testing.T) {
	v := VideoOptions{Frames: 141, Long: &LongVideoOptions{Enabled: true, Seconds: 3, Window: 141, Overlap: 56, Method: "motion"},
		History: &VideoHistory{Frames: 141, Prefix: 56}}
	var w wanProgress
	for _, trim := range []bool{true, false} {
		w.restart(1)
		w.startH3(v, RunnerStatus{MiniMaxVideoHistory: true, MiniMaxHistoryTrim: trim})
		p, ok := w.observe("decoding audio latent completed", 8)
		require.True(t, ok)
		if trim {
			require.Contains(t, p.Message, "1/5")
		} else {
			require.Contains(t, p.Message, "1/8")
		}
	}
}

func TestMiniMaxNormalTemporalProgress(t *testing.T) {
	var w wanProgress
	w.restart(1)
	w.startH3(VideoOptions{Frames: 141}, RunnerStatus{})
	require.Equal(t, 8, w.h3Blocks)
	p, ok := w.observe("generating latent video completed", 8)
	require.True(t, ok)
	require.Contains(t, p.Message, "áudio")
	w.observe("decoding audio latent completed", 8)
	for i := 1; i <= 8; i++ {
		before := w.high
		p, ok = w.observe("wildvideo h3 block "+strconv.Itoa(i)+"/8", 8)
		require.True(t, ok)
		require.Contains(t, p.Message, "bloco temporal "+strconv.Itoa(i)+"/8")
		require.NotContains(t, p.Message, "área")
		require.GreaterOrEqual(t, p.VideoPercent, before)
		p, ok = w.observe("wildvideo tile 0/36", 8)
		require.True(t, ok)
		require.Contains(t, p.Message, "área 1/36")
		p, ok = w.observe("wildvideo tile 36/36", 8)
		require.True(t, ok)
		require.LessOrEqual(t, p.VideoPercent, 87+11*i/8)
	}
	w.restart(1)
	w.startH3(VideoOptions{Frames: 5}, RunnerStatus{})
	require.Equal(t, 1, w.h3Blocks)
	w.restart(1)
	require.Zero(t, w.h3Blocks)
}

func TestMiniMaxContinuationReference(t *testing.T) {
	long := &LongVideoOptions{Enabled: true, Method: "motion", Seconds: 3, Window: 39, Overlap: 22}
	v := &VideoOptions{Long: long, WindowPrompts: []string{"From <image1>", "Turn\nslowly", "Back to <image1>"}}
	r := Request{Prompt: "Person in <image1>", ReferenceImages: []string{"still.png"}, Video: v}
	for _, method := range []string{"motion", "context"} {
		long.Method = method
		for _, voiced := range []bool{true, false} {
			long.KeepReference = !voiced // Voice forces the shared picture path.
			r.VoiceReference = nil
			if voiced {
				r.VoiceReference = []byte("voice")
			}
			main, text, err := r.miniMaxVideoPrompts()
			require.NoError(t, err)
			require.Contains(t, main, "subject identity")
			require.Contains(t, main, "Person in <Picture 1>")
			require.NotContains(t, main, "exact opening frame")
			require.NotContains(t, main, "improvise")
			require.Equal(t, voiced, strings.Contains(main, "<Audio 1>"))
			require.Equal(t, "From <Picture 1>\x00Turn\nslowly\x00Back to <Picture 1>", text)
			require.Equal(t, "Back to <image1>", v.WindowPrompts[2])
			require.Equal(t, "Person in <image1>", r.Prompt)
		}
	}
	r.VoiceReference = []byte("voice")
	r.ReferenceImages = nil
	r.Prompt = "A speaker"
	v.WindowPrompts = []string{"First", "Second", "Third"}
	main, text, err := r.miniMaxVideoPrompts()
	require.NoError(t, err)
	require.NotContains(t, main, "<Picture")
	require.Contains(t, main, "<Audio 1>")
	require.Equal(t, "First\x00Second\x00Third", text)
	long.Enabled = false
	r.ReferenceImages = []string{"still.png"}
	main, text, err = r.miniMaxVideoPrompts()
	require.NoError(t, err)
	require.Equal(t, miniMaxVoicePrompt(r.Prompt, true), main)
	require.Empty(t, text)
}

func TestMiniMaxSharedTimelineMarkers(t *testing.T) {
	for _, prompts := range [][]string{
		{"Sem marcador"},
		{"Ação\nlenta", "<image2>", "Fim"},
		{"<image1><image1> após", "<image01>", "Fim"},
		{"Início", "Olhe <image1>", "Fim <image1>"},
	} {
		v := VideoOptions{WindowPrompts: prompts}
		original := strings.Join(prompts, "\x00")
		want := strings.ReplaceAll(original, miniMaxImageTag, miniMaxPictureTag)
		size, err := v.pictureTimelineSize()
		require.NoError(t, err)
		require.Equal(t, len(want), size.bytes)
		require.Equal(t, strings.Count(original, miniMaxImageTag), size.markers)
		actual, err := v.miniMaxTimeline(true)
		require.NoError(t, err)
		require.Equal(t, want, actual)
		require.Equal(t, original, strings.Join(prompts, "\x00"))
	}
}

func TestMiniMaxStoryLineEndings(t *testing.T) {
	const raw = "Ação <image1>\r\n  Virar devagar  \nFim\r\n"
	v := &VideoOptions{Frames: 56, FPS: 24, Story: raw, Long: &LongVideoOptions{
		Enabled: true, Method: "motion", WindowCount: 3, Window: 39, Overlap: 22,
	}}
	r := Request{Prompt: "Cena", Video: v, ReferenceImages: []string{"still.png"}}
	for _, model := range []string{MiniMaxVideoI2V, MiniMaxTinyI2V} {
		p := Profile{ModelID: model, Width: 320, Height: 256}
		for _, shared := range []bool{false, true} {
			v.Long.KeepReference = shared
			require.NoError(t, validateVideoMode(p, r))
			_, text, err := r.miniMaxVideoPrompts()
			require.NoError(t, err)
			want := "Ação <image1>\n  Virar devagar  \nFim"
			if shared {
				want = "Ação <Picture 1>\n  Virar devagar  \nFim"
			}
			require.Equal(t, want, text)
			require.Equal(t, raw, v.Story)
		}
	}

	// In the array format, even a final CRLF is part of the prompt.
	v.Story = ""
	v.WindowPrompts = []string{"Ação\r\n", "Virar\r\ndevagar", "Fim\n"}
	_, text, err := r.miniMaxVideoPrompts()
	require.NoError(t, err)
	require.Equal(t, "Ação\r\n\x00Virar\r\ndevagar\x00Fim\n", text)
}

func TestMiniMaxStoryAdmission(t *testing.T) {
	p := Profile{ModelID: MiniMaxTinyI2V, Width: 320, Height: 256}
	v := &VideoOptions{Frames: 56, FPS: 24, Long: &LongVideoOptions{
		Enabled: true, Method: "context", WindowCount: 3, Window: 39, Overlap: 22, KeepReference: true,
	}}
	r := Request{Prompt: "Cena", Video: v, ReferenceImages: []string{"still.png"}}
	for _, story := range []string{"\r\n", "a\r\n\r\n", "a\n \r\nb", "a\rb", "a\nb\r", "a\r\nb\x00", "a\r\nb\nc\nd\r\n"} {
		v.Story = story
		require.Error(t, validateVideoMode(p, r), "%q", story)
	}
	v.Long.WindowCount = 33
	v.Story = strings.Repeat("ação\r\n", 32)
	require.NoError(t, validateVideoMode(p, r))
	v.Story += "fim"
	require.ErrorContains(t, validateVideoMode(p, r), "32")

	// Count the canonical LF and expanded marker in the runner's byte limit.
	v.Story = strings.Repeat("a", miniMaxStoryBytes-len("\n<Picture 1>")) + "\r\n<image1>"
	require.NoError(t, validateVideoMode(p, r))
	_, text, err := r.miniMaxVideoPrompts()
	require.NoError(t, err)
	require.Len(t, text, miniMaxStoryBytes)
	v.Story += "b"
	require.NoError(t, v.ValidateFor(p))
	require.ErrorContains(t, validateVideoMode(p, r), "16 KiB")
	v.Story = strings.Repeat("a", miniMaxStoryBytes) + "\n"
	require.ErrorContains(t, v.ValidateFor(p), "16 KiB")
}

func TestMiniMaxWindowReferenceLimits(t *testing.T) {
	v := &VideoOptions{Long: &LongVideoOptions{Enabled: true, KeepReference: true}}
	r := Request{ReferenceImages: []string{"still.png"}, Video: v}
	v.WindowPrompts = []string{strings.Repeat("a", (256<<10)-len("<Picture 1>")), "<image1>"}
	_, text, err := r.miniMaxVideoPrompts()
	require.NoError(t, err)
	require.Len(t, text, (256<<10)+1)
	v.WindowPrompts[0] += "a"
	_, _, err = r.miniMaxVideoPrompts()
	require.Error(t, err)
	v.WindowPrompts = nil
	v.Story = strings.Repeat("a", 16384-len("<image1>")) + "<image1>"
	_, _, err = r.miniMaxVideoPrompts()
	require.Error(t, err)
}

func TestMiniMaxWindowPictureAdmission(t *testing.T) {
	p := Profile{ModelID: MiniMaxTinyI2V, Width: 320, Height: 256}
	v := &VideoOptions{Frames: 56, FPS: 24, Long: &LongVideoOptions{
		Enabled: true, Method: "motion", WindowCount: 3, Window: 39, Overlap: 22, KeepReference: true,
	}}
	r := Request{Prompt: "<image1> <image2>", Video: v, ReferenceImages: []string{"still.png"}}
	const scene = "日\n<image1><image1> <image2> <image01>"
	const expected = "日\n<Picture 1><Picture 1> <image2> <image01>"
	padding := strings.Repeat("a", (256<<10)-2*len(expected))
	v.WindowPrompts = []string{scene, padding, scene}
	require.NoError(t, validateVideoMode(p, r))
	main, timeline, err := r.miniMaxVideoPrompts()
	require.NoError(t, err)
	require.True(t, strings.HasSuffix(main, "<Picture 1> <image2>"))
	require.Equal(t, expected+"\x00"+padding+"\x00"+expected, timeline)
	require.Equal(t, scene, v.WindowPrompts[0])

	// The original script still fits. Only the runner's picture markers
	// push it over the byte limit, which must fail before enqueue.
	v.WindowPrompts[1] += "a"
	require.NoError(t, v.ValidateFor(p))
	require.ErrorContains(t, validateVideoMode(p, r), "256 KiB na janela 3")
	v.Long.KeepReference = false
	require.NoError(t, validateVideoMode(p, r))
	_, timeline, err = r.miniMaxVideoPrompts()
	require.NoError(t, err)
	require.Equal(t, strings.Join(v.WindowPrompts, "\x00"), timeline)
	v.WindowPrompts[1] = strings.Repeat("a", miniMaxWindowPromptBytes)
	require.ErrorContains(t, validateVideoMode(p, r), "256 KiB na janela 2")

	v.Long.KeepReference = true
	v.WindowPrompts = nil
	v.Story = strings.Repeat("x", (16<<10)-len("<image1>")) + "<image1>"
	require.ErrorContains(t, validateVideoMode(p, r), "16 KiB")
}

func TestMiniMaxImportedHistoryOpening(t *testing.T) {
	p := Profile{ModelID: MiniMaxVideoT2V, Width: 64, Height: 64}
	v := &VideoOptions{Frames: 56, FPS: 24, Long: &LongVideoOptions{
		Enabled: true, Method: "motion", Seconds: 1, Window: 141, Overlap: 56, Resume: true,
	}}
	r := Request{Video: v}
	// At this small resolution the 64 audio channels span many packed
	// planes. Each clip needs two new groups of 17, then 10 frames trimmed.
	for _, tc := range []struct {
		prefix            int
		spec              string
		time, audioPlanes int64
	}{
		{5, "29,39,22,1,5", 12, 22},
		{22, "46,56,39,1,22", 17, 22},
		{39, "63,73,56,1,39", 22, 23},
		{56, "80,90,56,1,56", 27, 23},
	} {
		require.NoError(t, v.WithSource(VideoSource{ID: "previous", Frames: tc.prefix}, false))
		require.NoError(t, validateVideoMode(p, r))
		require.Equal(t, tc.spec, v.WindowsSpec())
		require.Equal(t, 24, v.PublishedFrames())
		require.Equal(t, 1, v.CheckpointUnits(8))
		state := 4 * 4 * tc.time * (24 + tc.audioPlanes) * 4
		require.Equal(t, state, v.LongLatentBytes(64, 64))
		require.Equal(t, 16+2*state, v.RecoveryBytes(64, 64))
	}
	p.ModelID = MiniMaxVideoI2V
	r.ReferenceImages = []string{"still.png"}
	require.ErrorContains(t, validateVideoMode(p, r), "primeiro quadro")
	v.Long.KeepReference = true
	require.NoError(t, validateVideoMode(p, r))
}

func TestMiniMaxLongVideoWindowCount(t *testing.T) {
	p := Profile{ModelID: MiniMaxVideoI2V, Width: 768, Height: 1024, Sampler: "euler"}
	v := VideoOptions{Frames: 141, FPS: 24, Long: &LongVideoOptions{Enabled: true, WindowCount: 3, Window: 158, Overlap: 22, Method: "motion", Resume: true}}
	v.WindowPrompts = []string{"one", "two", "three"}
	require.NoError(t, v.ValidateFor(p))
	require.Equal(t, "430,158,22,1", v.WindowsSpec())
	require.Equal(t, 430, v.NativeFrames())
	require.Equal(t, 430, v.PublishedFrames())
	require.Equal(t, 3, v.CheckpointUnits(8))
	v.Long.Seconds = 18
	require.Error(t, v.ValidateFor(p))
	v.Long.WindowCount = 0
	require.Equal(t, 4, v.Windows())
	require.Error(t, v.ValidateFor(p)) // four windows, three prompts
	v.WindowPrompts = nil
	v.Long.Seconds = 0
	for _, n := range []int{-1, 0, 1, 53, 1 << 30} {
		v.Long.WindowCount = n
		require.Error(t, v.ValidateFor(p))
	}
	v.Long.WindowCount = 3
	require.NoError(t, v.WithSource(VideoSource{ID: "previous", Frames: 300}, true))
	require.NoError(t, v.ValidateFor(p))
	require.Equal(t, "430,158,22,1,22", v.WindowsSpec())
	require.Equal(t, 708, v.PublishedFrames())
	v.History.Include = false
	require.Equal(t, 408, v.PublishedFrames())
	v.Long.WindowCount = 1
	require.NoError(t, v.ValidateFor(p))
	require.Equal(t, 136, v.PublishedFrames())
	v.Long.Window = 39
	require.Error(t, v.ValidateFor(p)) // 17 new frames is less than a second
}

func TestMiniMaxLongVideoTimeline(t *testing.T) {
	p := Profile{ModelID: MiniMaxVideoI2V, Width: 768, Height: 1024, Sampler: "euler"}
	v := VideoOptions{Frames: 141, FPS: 24, Long: &LongVideoOptions{Seconds: 60, Window: 141, Overlap: 22, Method: "context", KeepReference: true, Resume: true}}
	r := Request{Video: &v, ReferenceImages: []string{"first.png"}}
	require.NoError(t, v.ValidateFor(p))
	require.Equal(t, 141, v.OutputFrames())
	require.Equal(t, "first.png", imageArgument(t, buildArguments(p, r, "dir", "clip.webm", 7), "--init-img"))
	v.Long.Enabled = true
	v.Story = "day\nnight"
	require.NoError(t, v.ValidateFor(p))
	require.Equal(t, "1440,141,22,0", v.WindowsSpec())
	require.Equal(t, 1450, v.NativeFrames())
	require.Equal(t, 1440, v.OutputFrames())
	require.Equal(t, 12, v.Windows())
	require.Equal(t, 8, v.CheckpointUnits(8))
	require.Equal(t, "1450", imageArgument(t, buildArguments(p, r, "dir", "clip.webm", 7), "--video-frames"))
	require.Equal(t, "first.png", imageArgument(t, buildArguments(p, r, "dir", "clip.webm", 7), "--ref-image"))
	require.Equal(t, int64(1440*768*1024*3), v.FrameBufferBytes(p))
	require.Error(t, v.CheckFrameMemory(p, 3<<30))
	require.NoError(t, v.CheckFrameMemory(p, 4<<30))
	v.Long.Method = "motion"
	require.Equal(t, 12, v.CheckpointUnits(8))
	require.Error(t, v.ValidateFor(Profile{ModelID: WanRapidI2V}))
	v.Long.Seconds = 300
	require.Error(t, v.ValidateFor(p))
	v.Long.Resume = false
	require.NoError(t, v.ValidateFor(p))
	v.Long.Overlap = 141
	require.Error(t, v.ValidateFor(p))
	v.Long.Overlap = 22
	v.Long.Seconds = 3
	require.Error(t, v.ValidateFor(p))
	v.Long.Seconds = 60
	v.Story = "one\n\nthree"
	require.Error(t, v.ValidateFor(p))
}

func TestMiniMaxWindowPrompts(t *testing.T) {
	p := Profile{ModelID: MiniMaxVideoI2V, Width: 320, Height: 256, Sampler: "euler"}
	v := VideoOptions{Frames: 141, FPS: 24, Long: &LongVideoOptions{Enabled: true, Seconds: 3, Window: 39, Overlap: 22, Method: "context"}}
	require.NoError(t, v.ValidateFor(p))
	for _, prompts := range [][]string{{}, {"a", "b"}, {"a", "b", "c", "d"}, {"a", "\n ", "b"}, {"a", "b\x00c", "d"}, {strings.Repeat("a", 256<<10), "b", "c"}} {
		v.WindowPrompts = prompts
		require.Error(t, v.ValidateFor(p))
	}
	v.WindowPrompts = []string{"first\nscene", "next", "first\nscene"}
	require.NoError(t, v.ValidateFor(p))
	v.Story = "legacy"
	require.Error(t, v.ValidateFor(p))
	v.Story = ""
	v.Long.Enabled = false
	require.Error(t, v.ValidateFor(p))
	v.Long.Enabled, v.Long.Seconds, v.Long.Method = true, 300, "motion"
	require.Equal(t, 423, v.Windows())
	v.WindowPrompts = strings.Fields(strings.Repeat("view ", 423))
	require.NoError(t, v.ValidateFor(p))
}

func TestMiniMaxWindowProgress(t *testing.T) {
	for _, test := range []struct {
		line string
		want int
	}{
		{"wildvideo h3 window 3/12 step 2/8 motion 0", 14},
		{"wildvideo h3 window 3/12 step 2/8 motion 1", 17},
	} {
		var w wanProgress
		p, ok := w.observe("[I] "+test.line+" --- log", 8)
		require.True(t, ok)
		require.Equal(t, test.want, p.Current)
		require.Equal(t, 96, p.Total)
		require.Contains(t, p.Message, "Janela 3/12")
		_, ok = w.observe("|==| 8/8", 8)
		require.False(t, ok)
	}
}

func TestMiniMaxWindowDecodeProgress(t *testing.T) {
	var w wanProgress
	w.restart(1)
	w.h3Blocks = 85
	w.motion = true
	p, ok := w.observe("wildvideo resumed step 2/12", 8)
	require.True(t, ok)
	require.Contains(t, p.Message, "2/12 janelas")
	p, ok = w.observe("generating latent video completed", 8)
	require.True(t, ok)
	require.Contains(t, p.Message, "áudio")
	w.observe("decoding audio latent completed", 8)
	for i := 1; i <= 85; i++ {
		w.observe("wildvideo tile 0/2", 8)
		p, ok = w.observe("|==| 2/2", 8)
		require.True(t, ok)
		if i == 1 {
			require.Less(t, p.VideoPercent, 89)
		}
	}
	require.Contains(t, p.Message, "85/85")
	require.Equal(t, 98, p.VideoPercent)
}

func TestMiniMaxLongExplicitBlocksAndRetries(t *testing.T) {
	var w wanProgress
	w.restart(1)
	w.h3Blocks = 85
	w.observe("generating latent video completed", 8)
	w.observe("decoding audio latent completed", 8)
	for _, block := range []string{"wildvideo h3 block 1/85", "wildvideo tile 0/1", "wildvideo tile 0/4", "wildvideo tile 2/4"} {
		p, ok := w.observe(block, 8)
		require.True(t, ok)
		require.Contains(t, p.Message, "bloco temporal 1/85")
		require.Less(t, p.VideoPercent, 89)
	}
	p, ok := w.observe("|=======| 4/4 [i] wildvideo h3 block 2/85", 8)
	require.True(t, ok)
	require.Contains(t, p.Message, "bloco temporal 2/85")
}

func TestMiniMaxLongRecoveryOnAllowedCPU(t *testing.T) {
	if runtime.GOOS != "windows" && runtime.GOOS != "linux" {
		t.Skip("shared video mappings")
	}
	p := Profile{ModelID: MiniMaxVideoT2V, Width: 320, Height: 256, Sampler: "euler", MaxRAMMiB: 64}
	v := VideoOptions{Frames: 141, FPS: 24, Long: &LongVideoOptions{Enabled: true, Seconds: 3, Window: 39, Overlap: 22, Method: "context", Resume: true}}
	r := Request{Video: &v, CPUOnly: true, VoiceReference: []byte("validated sample")}
	require.Error(t, v.CPUFallbackError())
	v.AllowCPUFallback = true
	require.NoError(t, v.CPUFallbackError())
	_, cp, err := (RunnerStatus{}).prepareWanRecovery(p, r)
	require.NoError(t, err)
	defer cp.release()
	require.Equal(t, int64(16+2*20*16*22*26*4), cp.size)
	v.AttentionBackend = MiniMaxAttentionSage
	require.Error(t, v.CPUFallbackError())
	p.MaxRAMMiB = 18
	require.Error(t, v.CheckFrameMemory(p, 0))
	v.Long.Resume = false
	require.Zero(t, v.RecoveryBytes(320, 256))
	require.NoError(t, v.CheckFrameMemory(p, 0))
}

func longVideoEngine(t *testing.T) (*Engine, Profile, Request, string) {
	t.Helper()
	dir := t.TempDir()
	exe, err := os.Executable()
	require.NoError(t, err)
	cfg := Config{RunnerPath: exe, WorkDir: filepath.Join(dir, "work"), ModelsDir: filepath.Join(dir, "models"), OutputDir: filepath.Join(dir, "outputs")}
	engine, err := NewEngine(cfg)
	require.NoError(t, err)
	t.Cleanup(func() { engine.Close() })
	p := testProfile(t, dir)
	p.ModelID, p.Sampler, p.Scheduler, p.Sigmas = MiniMaxVideoT2V, "euler", "discrete", ""
	p.AudioVAE, p.MaxRAMMiB, p.Steps = p.VAE, 64, 8
	video := &VideoOptions{Frames: 56, FPS: 24, Long: &LongVideoOptions{Enabled: true, Method: "motion", Seconds: 3, Window: 39, Overlap: 5}}
	r := Request{Video: video, Prompt: "literal --prompt ; &", OutputPath: filepath.Join(cfg.OutputDir, "clip.webm")}
	log := filepath.Join(dir, "attempts.jsonl")
	t.Setenv("WILDIMAGE_FAKE_ATTEMPTS", log)
	return engine, p, r, log
}

func TestMiniMaxCancellationAtStartAvoidsChild(t *testing.T) {
	engine, p, r, log := longVideoEngine(t)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	result, err := engine.Run(ctx, p, r, func(report Progress) {
		if report.Phase == "starting" {
			cancel()
		}
	})
	require.ErrorIs(t, err, context.Canceled)
	require.Positive(t, result.DurationSeconds)
	require.Empty(t, result.Path)
	require.NoFileExists(t, log)
}

func TestMiniMaxLongResumeOnCPU(t *testing.T) {
	if runtime.GOOS != "windows" && runtime.GOOS != "linux" {
		t.Skip("shared video mappings")
	}
	engine, p, r, log := longVideoEngine(t)
	r.CPUOnly, r.Video.Long.Resume = true, true
	m := newWanReference(r.Video.RecoveryBytes(p.Width, p.Height))
	require.NotNil(t, m.view)
	defer m.release()
	require.NoError(t, m.view(4, func(b []byte) error {
		binary.LittleEndian.PutUint32(b, 1)
		return nil
	}))
	r.VideoCheckpoint = &VideoCheckpoint{memory: m, size: m.size, step: 1, seed: 42}
	t.Setenv("WILDIMAGE_FAKE_CHILD", "ram-budget")
	_, err := engine.Run(t.Context(), p, r, nil)
	require.Error(t, err)
	require.NoFileExists(t, log)
	r.Video.AllowCPUFallback = true
	// A later child failure must leave the original recovery mapping intact.
	interrupted, err := engine.Run(t.Context(), p, r, nil)
	require.ErrorContains(t, err, "managed RAM budget exhausted")
	require.Positive(t, interrupted.DurationSeconds)
	attempts := imageAttempts(t, log)
	require.Len(t, attempts, 1)
	require.Equal(t, "cpu", imageArgument(t, attempts[0], "--backend"))
	require.Equal(t, "42", imageArgument(t, attempts[0], "--seed"))
	require.Equal(t, 1, r.VideoCheckpoint.Step())
}

func TestMiniMaxContinuationLateFailurePreservesCompletedFile(t *testing.T) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("ffmpeg")
	}
	engine, p, r, log := longVideoEngine(t)
	r.Video.Long.Seconds = 1
	require.NoError(t, r.Video.WithSource(VideoSource{ID: "source", Frames: 29}, true))
	// Use the same 29-frame fixture for the source and the generated window.
	r.HistoryFile = filepath.Join(t.TempDir(), "source.webm")
	require.NoError(t, mediaConvert(t.Context(), nil,
		"-f", "lavfi", "-i", "testsrc2=size=64x64:rate=24:duration=2", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo:d=2",
		"-frames:v", "29", "-c:v", "libvpx", "-threads:v", "1", "-g", "1", "-c:a", "libopus", r.HistoryFile))
	t.Setenv("WILDIMAGE_FAKE_CHILD", "saved-video-oom")
	t.Setenv("WILDIMAGE_FAKE_WEBM", r.HistoryFile)
	result, err := engine.Run(t.Context(), p, r, nil)
	require.Error(t, err)
	require.Len(t, imageAttempts(t, log), 1)
	require.Equal(t, r.OutputPath, result.Path, "%v", err)
	require.NoError(t, checkWebM(result.Path, 53, 64, 64, true))

	// A complete window still needs a mux. Cancellation before that step
	// must never expose the untrimmed window as a finished continuation.
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	r.OutputPath = filepath.Join(filepath.Dir(r.OutputPath), "cancelled.webm")
	result, err = engine.Run(ctx, p, r, func(event Progress) {
		if event.Phase == "saving" {
			cancel()
		}
	})
	require.ErrorIs(t, err, context.Canceled)
	require.Empty(t, result.Path)
	require.NoFileExists(t, r.OutputPath)
	require.Len(t, imageAttempts(t, log), 2)
}

func TestMiniMaxLongPreparationAndDecodeETA(t *testing.T) {
	var w wanProgress
	w.restart(1)
	w.h3Blocks = 10
	w.observe("wildvideo stage text", 8)
	for _, invalid := range []string{"0/4", "3/2", "1/501"} {
		_, ok := w.observe("wildvideo h3 prompt "+invalid, 8)
		require.False(t, ok)
	}
	p, ok := w.observe("| 22/50 [i] wildvideo h3 prompt 3/4 --- video.cpp", 8)
	require.True(t, ok)
	require.Contains(t, p.Message, "trecho 3/4")
	require.Equal(t, 2, p.Current)
	require.Equal(t, 27, p.VideoPercent)
	w.observe("wildvideo h3 window 1/4 step 1/8 motion 1", 8)
	_, ok = w.observe("wildvideo h3 prompt 1/4", 8)
	require.False(t, ok)
	w.restart(1)
	w.h3Blocks = 10
	p, ok = w.observe("wildvideo h3 resume decode", 8)
	require.True(t, ok)
	require.Contains(t, p.Message, "retomando")
	require.Equal(t, 86, p.VideoPercent)
	_, ok = w.observe("generate_video 960x960x141", 8)
	require.False(t, ok)
	p, ok = w.observe("wildvideo resumed step 8/8", 8)
	require.True(t, ok)
	require.Equal(t, 8, p.Current)
	require.Equal(t, "decoding", p.Phase)
	require.Equal(t, "resume", w.stage)
	require.Equal(t, 8, w.stepsDone)
	require.True(t, w.samplingSince.IsZero())
	require.Equal(t, 86, p.VideoPercent)
	motion := wanProgress{attempt: 1, h3Blocks: 10, motion: true}
	motion.observe("wildvideo h3 resume decode", 8)
	reused, ok := motion.observe("wildvideo resumed step 5/5", 8)
	require.True(t, ok)
	require.Equal(t, "decoding", reused.Phase)
	require.Equal(t, 5, motion.resumedStep)
	require.Zero(t, motion.stepsDone)
	require.True(t, motion.samplingSince.IsZero())
	w.observe("generating latent video completed", 8)
	w.observe("decoding audio latent completed", 8)
	w.observe("wildvideo h3 block 1/10", 8)
	w.observe("wildvideo h3 block 2/10", 8)
	require.False(t, w.decodeSince.IsZero())
	w.decodeSince = time.Now().Add(-6 * time.Second)
	p, ok = w.observe("wildvideo h3 block 4/10", 8)
	require.True(t, ok)
	require.InDelta(t, 21, p.VideoETASeconds, 2)
	p, ok = w.observe("wildvideo h3 block 1/10", 8)
	require.True(t, ok)
	require.Zero(t, p.VideoETASeconds)
	require.True(t, w.decodeSince.IsZero())
}
