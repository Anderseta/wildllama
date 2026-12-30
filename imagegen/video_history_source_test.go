package imagegen

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"path/filepath"
	"strings"
	"testing"
)

func TestHistoryProbeTracks(t *testing.T) {
	var probe mediaProbe
	if err := json.Unmarshal([]byte(`{
		"format":{"format_name":"matroska,webm","duration":"90","start_time":"0"},
		"streams":[
			{"codec_type":"video","width":512,"height":512,"disposition":{"attached_pic":1}},
			{"codec_type":"audio","duration":"90"},
			{"codec_type":"video","width":352,"height":256,"duration":"N/A",
			 "start_time":"0","tags":{"DURATION":"00:01:02.125000000"}}
		]
	}`), &probe); err != nil {
		t.Fatal(err)
	}
	check := func(want float64) {
		t.Helper()
		src, seconds, direct, err := probe.inspectSource(t.Context(), "")
		if err != nil || direct || !src.Audio || src.Width != 352 || src.Height != 256 || math.Abs(seconds-want) > 1e-8 {
			t.Fatalf("wanted %g seconds, got %g, direct=%v source=%+v err=%v", want, seconds, direct, src, err)
		}
	}
	check(62.125)
	for _, invalid := range []string{"NaN", "+Inf", "N/A"} {
		probe.Format.Duration = invalid
		check(62.125) // The track still has a valid end timestamp.
	}
	probe.Format.Duration = "90"
	probe.Format.Start = "1.000"
	probe.Streams[2].Start = "1.250"
	check(61.125) // Matroska records the end timestamp.
	probe.Streams[2].Duration = "3.000"
	check(3.25) // A stream duration excludes the leading audio.
	probe.Streams[2].Duration = ""
	for _, tag := range []string{"", "N/A", "00:02:00.000", "00:00:00.000"} {
		probe.Streams[2].Tags.Duration = tag
		check(90)
	}
	probe.Streams = probe.Streams[:2]
	if _, _, _, err := probe.inspectSource(t.Context(), ""); err == nil {
		t.Fatal("cover art was treated as a movie")
	}
}

func TestHistoryProbeCopyBoundaries(t *testing.T) {
	var probe mediaProbe
	if err := json.Unmarshal([]byte(`{
		"format":{"format_name":"matroska,webm","start_time":"-0.010"},
		"streams":[
			{"codec_type":"video","codec_name":"vp8","width":64,"height":64,
			 "start_time":"0","duration":"0.220","pix_fmt":"yuv420p","sample_aspect_ratio":"1:1",
			 "avg_frame_rate":"24/1","time_base":"1/1000"},
			{"codec_type":"audio"}
		]
	}`), &probe); err != nil {
		t.Fatal(err)
	}
	// Five frames become six when the 10 ms lead-in is included. Reject
	// packet copy before trying to open the (deliberately absent) file.
	_, seconds, direct, err := probe.inspectSource(t.Context(), "")
	if err != nil || direct || math.Round(seconds*24) != 6 {
		t.Fatalf("duration=%g direct=%v err=%v", seconds, direct, err)
	}
	probe.Streams[0].Duration = "0.208"
	for _, missing := range []string{"", "N/A", "NaN", "+Inf"} {
		probe.Streams[0].Start = missing
		if _, _, direct, err := probe.inspectSource(t.Context(), ""); err != nil || direct {
			t.Fatalf("video start %q: direct=%v err=%v", missing, direct, err)
		}
	}
}

func TestHistoryProbeLeadIn(t *testing.T) {
	var probe mediaProbe
	if err := json.Unmarshal([]byte(`{
		"format":{"format_name":"matroska,webm","start_time":"-0.125"},
		"streams":[
			{"codec_type":"video","codec_name":"vp8","width":64,"height":64,
			 "start_time":"0","duration":"1","pix_fmt":"yuv420p","sample_aspect_ratio":"1:1",
			 "avg_frame_rate":"24/1","time_base":"1/1000"},
			{"codec_type":"audio"}
		]
	}`), &probe); err != nil {
		t.Fatal(err)
	}
	// A three-frame lead-in requires fps conversion even when the rest
	// of the metadata would qualify the track for the packet scan.
	_, seconds, direct, err := probe.inspectSource(t.Context(), "")
	if err != nil || direct || seconds != 1.125 {
		t.Fatalf("duration=%g direct=%v err=%v", seconds, direct, err)
	}
}

func TestHistoryConcatList(t *testing.T) {
	list, err := historyConcatList("inputs/João's clip.webm", "work/job/generated.webm")
	if err != nil {
		t.Fatal(err)
	}
	root, err := filepath.Abs(".")
	if err != nil {
		t.Fatal(err)
	}
	base := strings.ReplaceAll(filepath.ToSlash(root), "'", "'\\''")
	want := "ffconcat version 1.0\nfile '" + base + "/inputs/João'\\''s clip.webm'\nfile '" + base + "/work/job/generated.webm'\n"
	if string(list) != want {
		t.Fatalf("concat list %q, want %q", list, want)
	}
	for _, bad := range []string{"", "input\nextra", "input\rextra", "input\x00extra"} {
		if _, err := historyConcatList(bad, "generated.webm"); err == nil {
			t.Fatalf("accepted invalid concat entry %q", bad)
		}
	}
}

func TestHistoryPreparationCancelled(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	t.Setenv("PATH", "")
	if _, err := PrepareVideoSource(ctx, "", "", nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected cancellation before tool lookup, got %v", err)
	}
}
