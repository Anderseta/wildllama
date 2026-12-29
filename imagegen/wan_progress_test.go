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
