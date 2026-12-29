package imagegen

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestMiniMaxHistorySpaceFollowsRunner(t *testing.T) {
	p := Profile{Width: 1024, Height: 768}
	r := Request{Video: &VideoOptions{History: &VideoHistory{Prefix: 56}, Long: &LongVideoOptions{Enabled: true, Method: "motion", Resume: true}}}
	full := RunnerStatus{MiniMaxVideoHistory: true, MiniMaxHistoryResume: true}
	required := int64(56*1024*768*3 + 93*800*8)
	if got := full.historyScratchBytes(p, r); got != required {
		t.Fatalf("initial scratch %d", got)
	}
	r.VideoCheckpoint = &VideoCheckpoint{step: 1}
	if got := full.historyScratchBytes(p, r); got != 0 {
		t.Fatalf("reserved %d for a committed tail", got)
	}
	if got := (RunnerStatus{MiniMaxVideoHistory: true}).historyScratchBytes(p, r); got != required {
		t.Fatalf("old runner lost its scratch budget: %d", got)
	}
	if _, err := r.captureHistorySource(full); err != nil {
		t.Fatal("unused original required on resume", err)
	}
	r.Video.History.Include = true
	if _, err := r.captureHistorySource(full); err == nil {
		t.Fatal("missing original accepted for mux")
	}
	r.Video.Long.Resume = false
	if got := full.historyScratchBytes(p, r); got != required {
		t.Fatalf("uncommitted tail scratch %d", got)
	}
}

func TestMiniMaxDetectsSourceReplacementBeforeMux(t *testing.T) {
	dir := t.TempDir()
	input := filepath.Join(dir, "reference.webm")
	raw := []byte("synthetic")
	if err := os.WriteFile(input, raw, 0600); err != nil {
		t.Fatal(err)
	}
	r := Request{HistoryFile: input, Video: &VideoOptions{History: &VideoHistory{Include: true}}}
	s, err := r.captureHistorySource(RunnerStatus{})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.check(); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(input, input+".saved"); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(input, raw, 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(input, s.info.ModTime(), s.info.ModTime()); err != nil {
		t.Fatal(err)
	}
	if s.check() == nil {
		t.Fatal("accepted a replacement with the original size and timestamp")
	}
	for _, name := range []string{"history.rgb", "history.pcm", "voice.wav", "timeline.txt"} {
		if err := os.WriteFile(filepath.Join(dir, name), raw, 0600); err != nil {
			t.Fatal(err)
		}
	}
	releaseHistoryScratch(dir)
	for _, name := range []string{"history.rgb", "history.pcm"} {
		if _, err := os.Stat(filepath.Join(dir, name)); !os.IsNotExist(err) {
			t.Fatalf("scratch retained: %s", name)
		}
	}
	for _, name := range []string{"voice.wav", "timeline.txt", "reference.webm"} {
		if _, err := os.Stat(filepath.Join(dir, name)); err != nil {
			t.Fatal(err)
		}
	}
}

func TestMiniMaxLateResumeTiming(t *testing.T) {
	var w wanProgress
	w.restart(1)
	w.motion = true
	if _, ok := w.observe("wildvideo resumed step 99/100", 8); !ok {
		t.Fatal("lost resume")
	}
	p, ok := w.observe("wildvideo h3 window 100/100 step 1/8 motion 1", 8)
	if !ok || p.VideoETASeconds != 0 || p.Current != 792 || p.Total != 800 {
		t.Fatal(p)
	}
	w.samplingSince = time.Now().Add(-10 * time.Second)
	p, ok = w.observe("wildvideo h3 window 100/100 step 2/8 motion 1", 8)
	if !ok || p.VideoETASeconds <= 0 || !strings.Contains(p.Message, "passo 2/8") {
		t.Fatal(p)
	}
	q, ok := w.observe("wildvideo segment 1/8", 8)
	if !ok || q.Message != p.Message {
		t.Fatal("segment lost window label")
	}
	w.restart(1)
	if w.windowLabel != "" || w.resumedStep != 0 {
		t.Fatal("state survived restart")
	}
}
