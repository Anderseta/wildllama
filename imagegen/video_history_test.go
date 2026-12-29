package imagegen

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestHistoryDimensions(t *testing.T) {
	for _, c := range [][4]int{{1920, 1080, 1280, 704}, {354, 258, 352, 256}, {1024, 768, 1024, 768}, {2560, 1440, 1024, 576}, {720, 1280, 704, 1280}} {
		s, err := sourceDimensions(c[0], c[1])
		if err != nil || s.Width != c[2] || s.Height != c[3] {
			t.Fatalf("%v: %+v %v", c, s, err)
		}
		if c[0]%32 == 0 && c[1]%32 == 0 && (s.CropWidth != c[0] || s.CropHeight != c[1]) {
			t.Fatal("cropped aligned input")
		}
	}
}

func TestImportIntraVideo(t *testing.T) {
	for _, name := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(name); err != nil {
			t.Skip(name)
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	for _, tc := range []struct {
		name               string
		gop, fps           int
		audio, passthrough bool
	}{
		{"already-compatible", 1, 24, true, true},
		{"without-audio", 1, 24, false, true},
		{"irregular-timestamps", 1, 24, true, false},
		{"inter-frames", 12, 24, true, false},
		{"different-rate", 1, 25, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			in, out := filepath.Join(dir, "input.mkv"), filepath.Join(dir, "ready.webm")
			args := []string{"-f", "lavfi", "-i", fmt.Sprintf("testsrc2=size=320x256:rate=%d:duration=1.125", tc.fps)}
			if tc.audio {
				args = append(args, "-f", "lavfi", "-i", "sine=frequency=330:sample_rate=32000:duration=1.125", "-ac", "2", "-c:a", "pcm_s16le")
			}
			args = append(args, "-c:v", "libvpx", "-threads", "2", "-pix_fmt", "yuv420p", "-g", strconv.Itoa(tc.gop), "-f", "matroska", in)
			if err := mediaConvert(ctx, nil, args...); err != nil {
				t.Fatal(err)
			}
			if tc.name == "irregular-timestamps" {
				// Shift a single interior packet. The nominal rate, total
				// duration and keyframes still resemble native output.
				shifted := filepath.Join(dir, "irregular.mkv")
				if err := mediaConvert(ctx, nil, "-i", in, "-c", "copy", "-bsf:v", "setts=pts=PTS+20*eq(N\\,5):dts=DTS+20*eq(N\\,5)", shifted); err != nil {
					t.Fatal(err)
				}
				in = shifted
			}
			_, _, direct, err := probeSource(ctx, in)
			if err != nil || direct != tc.passthrough {
				t.Fatalf("direct=%v, error=%v", direct, err)
			}
			last := 0
			src, err := PrepareVideoSource(ctx, in, out, func(i int) {
				if i <= last || i > 99 {
					t.Fatalf("invalid progress %d after %d", i, last)
				}
				last = i
			})
			if err != nil || last == 0 || src.Audio != tc.audio {
				t.Fatalf("metadata %v, error %v, progress %d", src, err, last)
			}
			pcm, err := videoCommand(ctx, "ffmpeg", "-v", "error", "-i", out, "-map", "0:a:0", "-ac", "2", "-ar", "48000", "-f", "s16le", "-").Output()
			if err != nil || len(pcm) != src.Frames*2000*4 {
				t.Fatalf("decoded audio %d bytes, %v", len(pcm), err)
			}
			if !tc.passthrough {
				return
			}
			if src.Frames != 27 {
				t.Fatalf("frame count=%d", src.Frames)
			}
			signature := func(path string) string {
				v, err := videoCommand(ctx, "ffmpeg", "-v", "error", "-i", path, "-map", "0:v:0", "-c:v", "copy", "-f", "hash", "-hash", "sha256", "-").Output()
				if err != nil || len(v) == 0 {
					t.Fatal(err)
				}
				return string(v)
			}
			if _, err := PrepareVideoSource(ctx, in, out, nil); err == nil {
				t.Fatal("unexpected overwrite of a prepared clip")
			}
			if signature(in) != signature(out) {
				t.Fatal("compatible VP8 packets were re-encoded")
			}

		})
	}
}

func TestPrepareVideoSourcePublishesOnlyCompleteClips(t *testing.T) {
	for _, name := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(name); err != nil {
			t.Skip(name)
		}
	}
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	dir := t.TempDir()
	in, out := filepath.Join(dir, "input.mkv"), filepath.Join(dir, "ready.webm")
	makeClip := func(frames int) {
		t.Helper()
		if err := mediaConvert(ctx, nil, "-y", "-f", "lavfi", "-i", "testsrc2=size=96x64:rate=24",
			"-frames:v", strconv.Itoa(frames), "-c:v", "libvpx", "-g", "1", "-threads:v", "1", in); err != nil {
			t.Fatal(err)
		}
	}
	makeClip(3)
	if _, err := PrepareVideoSource(ctx, in, out, nil); err == nil {
		t.Fatal("accepted fewer than five frames")
	}
	if entries, err := os.ReadDir(dir); err != nil || len(entries) != 1 {
		t.Fatalf("failed preparation left artifacts: %v, %v", entries, err)
	}
	makeClip(6)
	if _, err := PrepareVideoSource(ctx, in, out, func(int) { panic("progress failed") }); err == nil || !strings.Contains(err.Error(), "progress failed") {
		t.Fatalf("expected progress callback error, got %v", err)
	}
	attempt, stop := context.WithCancel(ctx)
	defer stop()
	if _, err := PrepareVideoSource(attempt, in, out, func(int) { stop() }); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected cancelled preparation, got %v", err)
	}
	if entries, err := os.ReadDir(dir); err != nil || len(entries) != 1 {
		t.Fatalf("cancelled preparation left artifacts: %v, %v", entries, err)
	}
	if _, err := PrepareVideoSource(ctx, in, out, nil); err != nil {
		t.Fatalf("could not retry preparation: %v", err)
	}
	if err := checkWebM(out, 6, 96, 64, true); err != nil {
		t.Fatal(err)
	}
	conflict := filepath.Join(dir, "other.webm")
	claimed := false
	_, err := PrepareVideoSource(ctx, in, conflict, func(int) {
		if !claimed {
			claimed = true
			if err := os.WriteFile(conflict, []byte("claimed"), 0600); err != nil {
				t.Error(err)
			}
		}
	})
	if !errors.Is(err, os.ErrExist) {
		t.Fatalf("expected concurrent publication conflict, got %v", err)
	}
	if data, err := os.ReadFile(conflict); err != nil || string(data) != "claimed" {
		t.Fatalf("concurrent output changed: %q, %v", data, err)
	}
}

func TestAlignPreparedAudio(t *testing.T) {
	for _, name := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(name); err != nil {
			t.Skip(name)
		}
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	for _, audio := range []bool{true, false} {
		dir := t.TempDir()
		in := filepath.Join(dir, "five.mkv")
		args := []string{"-f", "lavfi", "-i", "testsrc2=size=96x64:rate=24:duration=0.2"}
		if audio {
			// The container lasts a full second, the picture only 5 frames.
			args = append(args, "-f", "lavfi", "-i", "sine=frequency=375:sample_rate=48000:duration=1", "-c:a", "pcm_s16le")
		}
		if err := mediaConvert(ctx, nil, append(args, "-c:v", "libvpx", "-g", "12", "-threads:v", "1", in)...); err != nil {
			t.Fatal(err)
		}
		src, _, _, err := probeSource(ctx, in)
		if err != nil {
			t.Fatal(err)
		}
		var first []byte
		for i, estimate := range []float64{5.0 / 24, 0, 3.0 / 24, 1} {
			out := filepath.Join(dir, fmt.Sprintf("out-%d.webm", i))
			s, err := convertSource(ctx, in, out, src, estimate, false, func(int) {})
			if err != nil || s.Frames != 5 {
				t.Fatalf("audio=%v estimate=%v result=%+v: %v", audio, estimate, s, err)
			}
			pcm, err := videoCommand(ctx, "ffmpeg", "-v", "error", "-i", out, "-map", "0:a:0", "-f", "s16le", "-").Output()
			if err != nil || len(pcm) != 5*2000*4 || bytes.Equal(pcm, make([]byte, len(pcm))) == audio {
				t.Fatalf("audio=%v estimate=%v samples=%d error=%v", audio, estimate, len(pcm)/4, err)
			}
			result, err := videoCommand(ctx, "ffmpeg", "-v", "error", "-i", out, "-map", "0:v:0", "-map", "0:a:0", "-c", "copy", "-f", "streamhash", "-hash", "sha256", "-").Output()
			if err != nil || len(result) == 0 || (first != nil && !bytes.Equal(result, first)) {
				t.Fatalf("packet mismatch on audio=%v estimate=%v: %v %s != %s", audio, estimate, err, result, first)
			}
			first = result
			_, _, direct, err := probeSource(ctx, out)
			if err != nil || !direct {
				t.Fatalf("invalid 24 fps output timeline: direct=%v %v", direct, err)
			}
		}
		if files, err := os.ReadDir(dir); err != nil || len(files) != 5 {
			t.Fatalf("unexpected artifacts %v: %v", files, err)
		}
	}
}

func TestResumeHasHistory(t *testing.T) {
	status := RunnerStatus{MiniMaxHistoryResume: true, MiniMaxVideoHistory: true}
	r := Request{Video: &VideoOptions{History: &VideoHistory{Prefix: 22}, Long: &LongVideoOptions{Enabled: true, Resume: true, Method: "motion"}}}
	if r.resumeHasHistory(status) {
		t.Fatal("first pass needs raw history")
	}
	r.VideoCheckpoint = &VideoCheckpoint{step: 1}
	if !r.resumeHasHistory(status) {
		t.Fatal("the first window already contains the original history")
	}
	if r.resumeHasHistory(RunnerStatus{MiniMaxVideoHistory: true}) {
		t.Fatal("old runner still needs raw files")
	}
	r.Video.Long.Resume = false
	if r.resumeHasHistory(status) {
		t.Fatal("resume disabled")
	}
	r.Video.Long.Resume = true
	r.Video.Long.Method = "context"
	if r.resumeHasHistory(status) {
		t.Fatal("wrong strategy")
	}
}

func TestHistoryDecodePrefix(t *testing.T) {
	v := VideoOptions{Long: &LongVideoOptions{Enabled: true, Method: "motion"}}
	capable := RunnerStatus{MiniMaxHistoryTrim: true, MiniMaxVideoHistory: true}
	if v.omittedHistory(capable) != 0 {
		t.Fatal("empty history")
	}
	for _, n := range []int{5, 22, 39, 56} {
		v.History = &VideoHistory{Prefix: n}
		if v.omittedHistory(capable) != n-5 || v.omittedHistory(RunnerStatus{MiniMaxVideoHistory: true}) != 0 {
			t.Fatalf("prefix=%d", n)
		}
	}
	v.Long.Method = "context"
	if v.omittedHistory(capable) != 0 {
		t.Fatal("requires motion history")
	}
}

func TestVideoContinuation(t *testing.T) {
	for _, name := range []string{"ffmpeg", "ffprobe"} {
		if _, err := exec.LookPath(name); err != nil {
			t.Skip(name)
		}
	}
	for _, audio := range []bool{true, false} {
		t.Run(fmt.Sprint(audio), func(t *testing.T) {
			ctx := context.Background()
			dir := t.TempDir()
			in := filepath.Join(dir, "in.mp4")
			src := filepath.Join(dir, "prepared.webm")
			gen := filepath.Join(dir, "new.webm")
			args := []string{"-f", "lavfi", "-i", "testsrc2=size=354x258:rate=30:duration=3"}
			if audio {
				args = append(args, "-f", "lavfi", "-i", "sine=frequency=355:duration=3", "-c:a", "aac")
			}
			if err := mediaConvert(ctx, nil, append(args, "-c:v", "mpeg4", in)...); err != nil {
				t.Fatal(err)
			}
			s, err := PrepareVideoSource(ctx, in, src, func(int) {})
			if err != nil {
				t.Fatal(err)
			}
			if s.Frames != 72 || s.Audio != audio {
				t.Fatal(s)
			}
			s.ID = "source"
			v := VideoOptions{Frames: 56, FPS: 24, Long: &LongVideoOptions{Enabled: true, Method: "motion", Seconds: 2, Window: 90, Overlap: 22}}
			if err := v.WithSource(s, audio); err != nil {
				t.Fatal(err)
			}
			if v.Windows() != 1 || v.OutputFrames() != 70 || v.PublishedFrames() != map[bool]int{true: 120, false: 48}[audio] {
				t.Fatal(v)
			}
			if err := prepareHistory(ctx, dir, src, v.History, s.Width, s.Height); err != nil {
				t.Fatal(err)
			}
			// Compare to the original decoded tail. Seeking by milliseconds
			// must never insert an extra frame or drop the last picture.
			rgb, err := os.ReadFile(filepath.Join(dir, "history.rgb"))
			if err != nil {
				t.Fatal(err)
			}
			reference, err := videoCommand(ctx, "ffmpeg", "-v", "error", "-i", src, "-map", "0:v:0", "-vf", "trim=start_frame=50", "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-threads", "1", "-f", "rawvideo", "-").Output()
			if err != nil || !bytes.Equal(rgb, reference) {
				t.Fatalf("continuation frame tail changed, got %d bytes vs %d, %v", len(rgb), len(reference), err)
			}
			pcm, err := os.ReadFile(filepath.Join(dir, "history.pcm"))
			if err != nil {
				t.Fatal(err)
			}
			loud := false
			for _, b := range pcm {
				if b != 0 {
					loud = true
					break
				}
			}
			if loud != audio {
				t.Fatalf("got audio=%v", loud)
			}
			if err := mediaConvert(ctx, nil, "-f", "lavfi", "-i", "testsrc2=size=352x256:rate=24", "-f", "lavfi", "-i", "sine=frequency=400:sample_rate=32000:duration=3", "-frames:v", "70", "-c:v", "libvpx", "-threads", "2", "-g", "1", "-c:a", "pcm_s16le", "-ac", "2", "-f", "matroska", gen); err != nil {
				t.Fatal(err)
			}
			path, err := finishHistory(ctx, src, gen, v, s.Width, s.Height, 0)
			if err != nil {
				t.Fatal(err)
			}
			pcmOut, err := videoCommand(ctx, "ffmpeg", "-v", "error", "-i", path, "-map", "0:a:0", "-f", "s16le", "-ar", "48000", "-ac", "2", "-").Output()
			if err != nil || len(pcmOut) != v.PublishedFrames()*2000*4 {
				t.Fatalf("audio duration %d bytes vs %d, %v", len(pcmOut), v.PublishedFrames()*2000*4, err)
			}
			if err := checkWebM(path, v.PublishedFrames(), s.Width, s.Height, true); err != nil {
				t.Fatal(err)
			}
			// Mirror a runner that kept the original PCM lead-in but
			// omitted a complete VAE group from its temporary VP8 track.
			hash := func(path string) string {
				b, e := videoCommand(ctx, "ffmpeg", "-v", "error", "-i", path, "-map", "0:v", "-map", "0:a", "-f", "streamhash", "-hash", "sha256", "-").Output()
				if e != nil || len(b) == 0 {
					t.Fatal(e)
				}
				return string(b)
			}
			expected := hash(path)
			if err := os.Remove(path); err != nil {
				t.Fatal(err)
			}
			trimmed := filepath.Join(dir, "shorter.webm")
			if err := mediaConvert(ctx, nil, "-i", gen, "-map", "0", "-c", "copy", "-bsf:v", "noise=drop=lt(n\\,17)", "-f", "matroska", trimmed); err != nil {
				t.Fatal(err)
			}
			path, err = finishHistory(ctx, src, trimmed, v, s.Width, s.Height, 17)
			if err != nil {
				t.Fatal(err)
			}
			if hash(path) != expected {
				t.Fatal("omitting the decoded history changed the picture or the audio")
			}
			_, seconds, _, err := probeSource(ctx, path)
			if err != nil || seconds < float64(v.PublishedFrames())/24-0.02 || seconds > float64(v.PublishedFrames())/24+0.05 {
				t.Fatalf("duration %v %v", seconds, err)
			}
		})
	}
}
