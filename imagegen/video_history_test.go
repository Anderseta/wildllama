package imagegen

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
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
			path, err := finishHistory(ctx, src, gen, v, s.Width, s.Height)
			if err != nil {
				t.Fatal(err)
			}
			if err := checkWebM(path, v.PublishedFrames(), s.Width, s.Height, true); err != nil {
				t.Fatal(err)
			}
			_, seconds, err := probeSource(ctx, path)
			if err != nil || seconds < float64(v.PublishedFrames())/24-0.02 || seconds > float64(v.PublishedFrames())/24+0.05 {
				t.Fatalf("duration %v %v", seconds, err)
			}
		})
	}
}
