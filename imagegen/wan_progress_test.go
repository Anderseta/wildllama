package imagegen

import (
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

func TestMiniMaxChainedGridProgress(t *testing.T) {
	var w wanProgress
	w.restart(1)
	w.startH3(VideoOptions{Frames: 39}, RunnerStatus{})
	for _, line := range []string{"decoding audio latent completed", "wildvideo h3 block 1/2", "wildvideo tile 0/4", "|=== | 3/4", "wildvideo tile 3/4", "wildvideo h3 block 2/2"} {
		_, ok := w.observe(line, 8)
		require.True(t, ok, line)
	}
	// next_group emits the new block before pretty_progress finishes the old one.
	_, ok := w.observe("|====| 4/4", 8)
	require.False(t, ok)
	p, ok := w.observe("wildvideo tile 0/4", 8)
	require.True(t, ok)
	require.Equal(t, 92, p.VideoPercent)
	require.Contains(t, p.Message, "bloco temporal 2/2 · área 1/4")
	partial, ok := w.observe("wildvideo tile 3/4", 8)
	require.True(t, ok)
	p, ok = w.observe("|====| 4/4", 8)
	require.True(t, ok)
	require.Equal(t, partial.Message, p.Message)
	require.Less(t, partial.VideoPercent, p.VideoPercent)
	require.Equal(t, 98, p.VideoPercent)
}

func TestMiniMaxMidDecodeRetryETA(t *testing.T) {
	var w wanProgress
	w.restart(1)
	w.startH3(VideoOptions{Frames: 175}, RunnerStatus{})
	for _, line := range []string{"decoding audio latent completed", "wildvideo h3 block 2/10", "wildvideo h3 block 6/10", "wildvideo tile 3/4"} {
		_, ok := w.observe(line, 8)
		require.True(t, ok)
	}
	w.decodeSince = time.Now().Add(-time.Minute)
	p, ok := w.observe("wildvideo h3 block 6/10", 8)
	require.True(t, ok)
	require.Zero(t, p.VideoETASeconds)
	require.False(t, w.decodeSince.IsZero())
	w.decodeSince = time.Now().Add(-6 * time.Second)
	p, ok = w.observe("wildvideo h3 block 8/10", 8)
	require.True(t, ok)
	require.InDelta(t, 9, p.VideoETASeconds, 2)
}

func TestMiniMaxIgnoresDamagedNativeCounters(t *testing.T) {
	var w wanProgress
	w.restart(1)
	w.startH3(VideoOptions{Frames: 90}, RunnerStatus{})
	w.observe("decoding audio latent completed", 8)
	w.observe("wildvideo h3 block 1/5", 8)
	before := w
	for _, line := range []string{
		"wildvideo saved step -6/8 in ram",
		"wildvideo resumed step ?/8 --- file 4/8",
		"wildvideo h3 block 5/5x",
		"| 5/5 [i] wildvideo tile 1/0 --- 4/4",
		"wildvideo chunk 1/+3",
	} {
		_, ok := w.observe(line, 8)
		require.False(t, ok, line)
		require.Equal(t, before, w, line)
	}
}

func TestMiniMaxTimelineProgressAfterMissingEvents(t *testing.T) {
	for _, tc := range []struct {
		method, resume, wrongUnits, stale, first, next string
	}{
		{"motion", "1/3", "2/8", "1/3 step 8/8 motion 1", "2/3 step 7/8 motion 1", "3/3 step 1/8 motion 1"},
		{"context", "4/8", "2/3", "3/3 step 4/8 motion 0", "3/3 step 5/8 motion 0", "2/3 step 6/8 motion 0"},
	} {
		t.Run(tc.method, func(t *testing.T) {
			video := VideoOptions{Long: &LongVideoOptions{Enabled: true, WindowCount: 3, Window: 39, Overlap: 22, Method: tc.method}}
			var w wanProgress
			w.restart(1)
			w.startH3(video, RunnerStatus{})
			ignore := func(line string) {
				t.Helper()
				before := w
				_, ok := w.observe(line, 8)
				require.False(t, ok, line)
				require.Equal(t, before, w, line)
			}
			w.observe("generate_video 960x960x73", 8)
			ignore("|===| 8/8")
			ignore("wildvideo saved step " + tc.wrongUnits)
			ignore("wildvideo resumed step " + tc.wrongUnits)
			_, ok := w.observe("wildvideo resumed step "+tc.resume, 8)
			require.True(t, ok)
			ignore("wildvideo h3 window " + tc.stale)

			// Both streams lost some notices after the checkpoint. Only
			// work after the first observed window has a known duration.
			p, ok := w.observe("wildvideo h3 window "+tc.first, 8)
			require.True(t, ok)
			require.Equal(t, 14, p.Current)
			require.Equal(t, 24, p.Total)
			w.samplingSince = time.Now().Add(-10 * time.Second)
			p, ok = w.observe("wildvideo segment 1/2", 8)
			require.True(t, ok)
			require.Zero(t, p.VideoETASeconds)
			ignore("wildvideo h3 window " + tc.first)
			ignore("wildvideo resumed step " + tc.resume)
			ignore("wildvideo h3 resume decode")
			ignore("wildvideo h3 window 3/4 step 8/8 motion 1")
			if tc.method == "motion" {
				ignore("wildvideo h3 window 3/3 step 8/8 motion 0")
			} else {
				ignore("wildvideo h3 window 3/3 step 8/8 motion 1")
			}
			ignore("generate_video 960x960x73")
			ignore("wildvideo h3 input 1/3")
			ignore("wildvideo h3 history reused")
			ignore("wildvideo h3 history audio")
			p, ok = w.observe("wildvideo h3 window "+tc.next, 8)
			require.True(t, ok)
			require.Equal(t, 16, p.Current)
			require.InDelta(t, 66, p.VideoETASeconds, 2)
			ignore("wildvideo h3 window " + tc.first)

			w.restart(1)
			w.startH3(video, RunnerStatus{})
			retry, ok := w.observe("wildvideo h3 window "+tc.first, 8)
			require.True(t, ok)
			require.Equal(t, p.VideoPercent, retry.VideoPercent)
			require.Zero(t, retry.VideoETASeconds)
			w.observe("generating latent video completed", 8)
			ignore("wildvideo h3 window " + tc.next)
			ignore("wildvideo h3 input 2/3")
			ignore("wildvideo h3 history reused")
		})
	}
}
