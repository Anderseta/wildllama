package imagegen

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// Exercise the full mailbox as well as cropped, non-aligned tails. Every
// channel must still accumulate in native order, including at byte boundaries.
func TestMiniMaxProjectionMatchesScalar(t *testing.T) {
	for _, dims := range [][3]int{{1, 1, 1}, {1, 5, 3}, {9, 7, 11}, {31, 21, 13}, {48, 36, 12}, {47, 38, 12}} {
		w, h, f := dims[0], dims[1], dims[2]
		n := w * h * f
		buf := make([]byte, projectionHeader+24*4*n)
		for j, x := range []int{2, w, h, f, 3, 5, 8, 255} {
			binary.LittleEndian.PutUint32(buf[j*4:], uint32(x))
		}
		put := func(pos int, v float32) { binary.LittleEndian.PutUint32(buf[pos:], math.Float32bits(v)) }
		get := func(pos int) float32 { return math.Float32frombits(binary.LittleEndian.Uint32(buf[pos:])) }
		for j := range 75 {
			put(64+4*j, float32(j*137%251-125)/432)
		}
		for j := range n * 24 {
			put(projectionHeader+4*j, float32(j*261%257-128)/117)
		}
		for _, end := range []int{260, 261, 376, 379} {
			binary.LittleEndian.PutUint32(buf[32:], uint32(end))
			strip := projectVideoStrip(buf)
			if strip == nil {
				t.Fatalf("invalid strip for %v", dims)
			}
			for i, got := range strip.RGB {
				var sum float32
				for c := range 24 {
					sum += get(projectionHeader+4*(c*n+i/3)) * get(64+4*(3*c+i%3))
				}
				if want := projectionByte(sum + get(352+4*(i%3))); got != want {
					t.Fatalf("%v end=%d byte=%d got %d want %d", dims, end, i, got, want)
				}
			}
		}
	}
}

func TestMiniMaxProjectionThresholdsAndStride(t *testing.T) {
	const n = 16385
	raw := make([]byte, projectionHeader+n*24*4+1)
	data := raw[1:]
	put := func(offset int, x float32) { binary.LittleEndian.PutUint32(data[offset:], math.Float32bits(x)) }
	put(64, 1)
	put(68, -1)
	put(72, 0.5)
	put(356, 0.125)
	edge := []float32{0, -1, 1, float32(math.NaN()), float32(math.Inf(1)), float32(math.Inf(-1)), math.SmallestNonzeroFloat32}
	for i := range n {
		x := float32(i%256)*2/255 - 1
		switch i % 3 {
		case 1:
			x = math.Nextafter32(x, 1)
		case 2:
			x = math.Nextafter32(x, -1)
		}
		if i < len(edge) {
			x = edge[i]
		}
		put(projectionHeader+4*i, x)
	}
	dst := bytes.Repeat([]byte{71}, 3*n+4)
	if used := projectVideoBlocks(dst[:3*n], data[:len(data)-1], n); used != 0 {
		t.Fatal("accepted unsafe stride")
	}
	used := projectVideoBlocks(dst[:3*n], data, n)
	if used != 0 && used != n-1 {
		t.Fatalf("partial vector %d", used)
	}
	for i := range used {
		x := math.Float32frombits(binary.LittleEndian.Uint32(data[projectionHeader+i*4:]))
		want := [3]byte{projectionByte(x), projectionByte(-x + 0.125), projectionByte(x * 0.5)}
		if got := [3]byte(dst[3*i:]); got != want {
			t.Fatalf("pixel %d %v got %v want %v", i, x, got, want)
		}
	}
	for _, v := range dst[3*used:] {
		if v != 71 {
			t.Fatal("overwrote tail")
		}
	}
}

func TestMiniMaxProgressSplitEraseBoundary(t *testing.T) {
	for _, n := range []int{1, 1023, 1024, 1025, 1026, 65536} {
		p := progressLog{video: true, expectedSteps: 8}
		for _, part := range []string{"  ", strings.Repeat("X", n), "\x1b", "[", "K", " wildvideo h3 window 3/5 step 2/8 motion 1", "\r"} {
			_, _ = p.Write([]byte(part))
		}
		if len(p.lines) != 2 || p.lines[0] != strings.Repeat("X", min(n, 1024)) || p.wan.window != 3 || cap(p.pending) > 2048 {
			t.Fatalf("length %d: lines=%d window=%d cap=%d", n, len(p.lines), p.wan.window, cap(p.pending))
		}
	}
}

func TestProgressCounterBoundaries(t *testing.T) {
	for _, tc := range []struct {
		line           string
		current, total int
	}{
		{"12/58", 12, 58}, {"| 1/9 10MB/s", 1, 9}, {"path/to/file: 0/8", 0, 8},
		{"x 777777777/999999999", 777777777, 999999999}, {"1000000000/123", 0, 0},
		{"123/1000000000 and 6/8", 6, 8}, {"1/x", 0, 0}, {"1/0 1/3", 1, 0},
	} {
		n, m := progressCounter(tc.line)
		if n != tc.current || m != tc.total {
			t.Errorf("%q: %d/%d", tc.line, n, m)
		}
	}
}

func TestMiniMaxProgressKeepsTerminalEventsAfterLongDiagnostic(t *testing.T) {
	for _, chunk := range []int{7, 8192, 1 << 20} {
		p := progressLog{video: true, expectedSteps: 8}
		p.wan.restart(1)
		p.wan.startH3(VideoOptions{Frames: 90}, RunnerStatus{})
		data := []byte(strings.Repeat("x", 65536+2050) + "wildvideo h3 window 5/7 step 6/8 motion 1\n" + "wildvideo h3 window 2/7 step 3/8 motion 1\x1b[K" + "wildvideo saved step 2/7\r")
		for len(data) > 0 {
			size := min(len(data), chunk)
			_, _ = p.Write(data[:size])
			data = data[size:]
		}
		p.flush()
		if p.wan.window != 2 || p.wan.windowStep != 3 || p.wan.savedStep != 2 {
			t.Fatalf("chunk %d: lost progress %+v", chunk, p.wan)
		}
		if len(p.lines) != 3 || len(p.lines[0]) != 1024 {
			t.Errorf("chunk %d: oversized line split into %d diagnostics", chunk, len(p.lines))
		}
	}
}

func TestMiniMaxRepeatedProgressReadsWorkingSetOnce(t *testing.T) {
	count, samples := 0, 0
	p := progressLog{video: true, expectedSteps: 8, callback: func(Progress) { count++ }, peakWorkingSet: func() uint64 { samples++; return 40 }}
	p.wan.restart(1)
	p.wan.startH3(VideoOptions{Frames: 90}, RunnerStatus{})
	_, _ = p.Write(bytes.Repeat([]byte("wildvideo h3 window 2/5 step 3/8 motion 1\n"), 24))
	_, _ = p.Write([]byte("wildvideo h3 window 2/5 step 4/8 motion 1\n"))
	if count != 2 || samples != 2 {
		t.Fatalf("%d progress events, %d memory queries", count, samples)
	}
}

func BenchmarkMiniMaxWindowProgress(b *testing.B) {
	data := bytes.Repeat([]byte("[I] wildvideo h3 window 7/11 step 2/8 motion 1 --- video.cpp:501\r"+"wildvideo segment 3/10\r"+"wildvideo segment 4/10\r"), 64)
	b.ReportAllocs()
	for b.Loop() {
		p := progressLog{video: true, expectedSteps: 8, callback: func(Progress) {}}
		p.wan.restart(1)
		p.wan.startH3(VideoOptions{Frames: 90}, RunnerStatus{})
		for pos := 0; pos < len(data); pos += 37 {
			_, _ = p.Write(data[pos:min(pos+37, len(data))])
		}
		if p.wan.window != 7 {
			b.Fatal("window lost")
		}
	}
}

func BenchmarkMiniMaxFragmentedDiagnostic(b *testing.B) {
	data := bytes.Repeat([]byte("x"), 16384)
	b.ReportAllocs()
	for b.Loop() {
		p := progressLog{video: true, expectedSteps: 8}
		for pos := 0; pos < len(data); pos += 64 {
			_, _ = p.Write(data[pos : pos+64])
		}
		p.flush()
	}
}

func TestMiniMaxRejectsBrokenWindowCounters(t *testing.T) {
	var w wanProgress
	w.restart(1)
	for _, bad := range []string{"x/y step 1/8 motion 1", "1/2 step -1/8 motion 1", "3/2 step 1/8 motion 1", "1/2 step 9/8 motion 0", "1/2 step 1/8 motion 10", "0/0 step 1/8 motion 0", "1/555 step 1/8 motion 1", "1/2 step 1/6 motion 1", "1/2 step 1/8 motion +1"} {
		if _, ok := w.observe("wildvideo h3 window "+bad, 8); ok || w.window > 0 {
			t.Fatalf("accepted %q", bad)
		}
	}
	if _, ok := w.observe("|   2/3 [I] wildvideo h3 window 1/4 step 5/8 motion 1 --- video.cpp:1", 8); !ok || w.window != 1 || w.windowStep != 5 || !w.motion {
		t.Fatal("native window lost")
	}
}

func TestMiniMaxRetryUsesCommittedHistory(t *testing.T) {
	r := Request{Video: &VideoOptions{History: &VideoHistory{Prefix: 22}, Long: &LongVideoOptions{Enabled: true, Resume: true, Method: "motion", WindowCount: 3, Window: 90, Overlap: 22}}}
	status := RunnerStatus{MiniMaxHistoryResume: true, MiniMaxVideoHistory: true}
	data := make([]byte, 16)
	slot := wanReference{view: func(n int, use func([]byte) error) error { return use(data[:n]) }}
	for _, step := range []uint32{0, 1, 2, 3, 99} {
		binary.LittleEndian.PutUint32(data, step)
		plan := r.miniMaxResume(status, slot, 8)
		if plan.reuseHistory != (step > 0 && step <= 3) || plan.decodeOnly != (step == 3) {
			t.Fatalf("step %d: %+v", step, plan)
		}
		if r.miniMaxResume(RunnerStatus{MiniMaxVideoHistory: true}, slot, 8) != (miniMaxResumePlan{}) {
			t.Fatal("older runner requires RGB and PCM")
		}
	}
	r.Video.History = nil
	r.Video.Long.Method = "context"
	for _, step := range []uint32{0, 3, 7, 8, 9} {
		binary.LittleEndian.PutUint32(data, step)
		if plan := r.miniMaxResume(status, slot, 8); plan.reuseHistory || plan.decodeOnly != (step == 8) {
			t.Fatalf("context step %d: %+v", step, plan)
		}
	}
	binary.LittleEndian.PutUint32(data, 8)
	r.Video.Long.Resume = false
	if r.miniMaxResume(status, slot, 8).decodeOnly {
		t.Fatal("disabled recovery must prepare the encoder")
	}
}

func TestMiniMaxLoRAWithRelativeLink(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "adapter.safetensors")
	if err := os.WriteFile(path, []byte("fixture"), 0600); err != nil {
		t.Fatal(err)
	}
	alias := filepath.Join(dir, "link.safetensors")
	if err := os.Symlink(filepath.Base(path), alias); err != nil {
		t.Skip(err)
	}
	job := filepath.Join(dir, "job")
	if _, err := prepareLoRAs(t.Context(), []LoRA{{Path: alias, Scale: 1}}, job); err != nil {
		t.Fatal(err)
	}
	if err := os.Remove(alias); err != nil {
		t.Fatal(err)
	}
	contents, err := os.ReadFile(filepath.Join(job, "loras", "lora-0.safetensors"))
	if err != nil || string(contents) != "fixture" {
		t.Fatalf("missing staged adapter: %v", err)
	}
}
