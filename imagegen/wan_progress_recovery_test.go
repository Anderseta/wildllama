package imagegen

import (
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestMiniMaxFullRestoreWithoutPreflight(t *testing.T) {
	for _, tc := range []struct{ method, checkpoint string }{
		{"motion", "3/3"},
		{"context", "8/8"},
	} {
		t.Run(tc.method, func(t *testing.T) {
			var w wanProgress
			w.restart(1)
			w.startH3(VideoOptions{Long: &LongVideoOptions{
				Enabled: true, Method: tc.method, WindowCount: 3, Window: 39, Overlap: 22,
			}}, RunnerStatus{})
			w.observe("generate_video 320x256x73", 8)
			p, ok := w.observe("wildvideo resumed step "+tc.checkpoint, 8)
			require.True(t, ok)
			require.Equal(t, "decoding", p.Phase)
			require.Equal(t, 86, p.VideoPercent)
			require.True(t, w.samplingSince.IsZero())
			_, ok = w.observe("wildvideo segment 1/4", 8)
			require.False(t, ok)
			p, ok = w.observe("wildvideo h3 block 1/4", 8)
			require.True(t, ok)
			require.Contains(t, p.Message, "bloco temporal 1/4")
		})
	}
}

func TestMiniMaxDecodeWithDelayedAudioNotices(t *testing.T) {
	var w wanProgress
	w.restart(1)
	w.startH3(VideoOptions{Frames: 73}, RunnerStatus{})
	ignore := func(line string) {
		t.Helper()
		before := w
		_, ok := w.observe(line, 8)
		require.False(t, ok, line)
		require.Equal(t, before, w, line)
	}
	ignore("wildvideo h3 block 1/4")
	w.observe("generate_video 320x256x73", 8)
	ignore("wildvideo h3 block 2/5")
	p, ok := w.observe("wildvideo h3 block 2/4", 8)
	require.True(t, ok)
	require.Equal(t, "decoding", p.Phase)
	require.Zero(t, p.VideoETASeconds)
	w.decodeSince = time.Now().Add(-6 * time.Second)
	ignore("generating latent video completed")
	ignore("decoding audio latent completed")
	p, ok = w.observe("wildvideo h3 block 3/4", 8)
	require.True(t, ok)
	require.InDelta(t, 12, p.VideoETASeconds, 2)
	w.observe("decode_first_stage completed", 8)
	ignore("wildvideo h3 block 4/4")
	ignore("generating latent video completed")
	ignore("decoding audio latent completed")
}

func TestMiniMaxImplicitDecodeMissingFirstTile(t *testing.T) {
	for _, tc := range []struct{ handoff, first string }{
		{"generating latent video completed", "wildvideo tile 2/4"},
		{"decoding audio latent completed", "|==  | 2/4"},
	} {
		t.Run(tc.handoff, func(t *testing.T) {
			var w wanProgress
			w.restart(1)
			w.startH3(VideoOptions{Frames: 39}, RunnerStatus{})
			w.observe(tc.handoff, 8)
			p, ok := w.observe(tc.first, 8)
			require.True(t, ok)
			require.Equal(t, "decoding", p.Phase)
			require.Contains(t, p.Message, "bloco temporal 1/2 · área 3/4")
			require.Equal(t, 89, p.VideoPercent)
			w.observe("|====| 4/4", 8)
			p, ok = w.observe("wildvideo tile 0/4", 8)
			require.True(t, ok)
			require.Contains(t, p.Message, "bloco temporal 2/2 · área 1/4")
			p, ok = w.observe("|====| 4/4", 8)
			require.True(t, ok)
			require.Equal(t, 98, p.VideoPercent)
		})
	}
}

func TestMiniMaxSamplingIgnoresReplayedProgress(t *testing.T) {
	var w wanProgress
	w.restart(1)
	w.startH3(VideoOptions{Frames: 39}, RunnerStatus{})
	w.observe("generate_video 320x256x39", 8)
	w.observe("|==  | 2/8", 8)
	w.samplingSince = time.Now().Add(-10 * time.Second)
	w.observe("wildvideo segment 1/4", 8)
	before := w
	for _, line := range []string{
		"|==  | 2/8", "|=   | 1/8", "generate_video 320x256x39",
		"wildvideo h3 resume decode", "wildvideo resumed step 8/8",
		"wildvideo h3 input 1/2", "wildvideo h3 history reused",
		"wildvideo stage text", "wildvideo stage negative", "conditioning disk cache hit",
	} {
		_, ok := w.observe(line, 8)
		require.False(t, ok, line)
		require.Equal(t, before, w, line)
	}
	p, ok := w.observe("wildvideo segment 2/4", 8)
	require.True(t, ok)
	require.Equal(t, 2, p.Current)
	require.Positive(t, p.VideoETASeconds)
	w.restart(1)
	w.startH3(VideoOptions{Frames: 39}, RunnerStatus{})
	p, ok = w.observe("wildvideo stage text", 8)
	require.True(t, ok)
	require.Equal(t, "encoding", p.Phase)
	require.Equal(t, 2, p.VideoAttempt)
}
