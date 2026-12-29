package imagegen

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestVideoPosterIndexOnPublication(t *testing.T) {
	dir := t.TempDir()
	partial, target := filepath.Join(dir, "staged"), filepath.Join(dir, "video.webm")
	data := historyPacketHeaders(13)
	const frames = 65
	// Distinguish each synthetic packet by its position in the timeline.
	for i := range frames {
		data[25+(i/5)*107+17+(i%5)*18+17] = byte(i)
	}
	require.NoError(t, os.WriteFile(partial, data, 0600))
	require.NoError(t, publishWebM(partial, target, frames, 64, 64, true))
	f, err := os.Open(target)
	require.NoError(t, err)
	defer f.Close()
	info, err := f.Stat()
	require.NoError(t, err)
	if stamp, ok := conditioningFileStamp(f, info); ok {
		packet, hit := posterPacket(stamp, frames)
		require.True(t, hit)
		_, hit = posterPacket(stamp, frames+1)
		require.False(t, hit)
		preview, err := packet.webp(t.Context(), f, info.Size())
		require.NoError(t, err)
		require.Equal(t, byte(frames/2), preview[len(preview)-1])
		actual, err := MiddleVideoWebP(f, frames)
		require.NoError(t, err)
		require.Equal(t, preview, actual)
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		_, err = MiddleVideoWebPContext(ctx, f, frames)
		require.ErrorIs(t, err, context.Canceled)
	}
	// A valid middle frame must not short-circuit validation of the tail.
	data[len(data)-7] = 0
	require.NoError(t, os.WriteFile(partial, data, 0600))
	bad := target + ".bad"
	require.ErrorContains(t, publishWebM(partial, bad, frames, 64, 64, true), "frame 65")
	_, err = os.Stat(bad)
	require.True(t, errors.Is(err, os.ErrNotExist))
}

func TestMiniMaxPosterPacketBounds(t *testing.T) {
	for _, p := range []videoPacket{{0, 10}, {-5, 12}, {1, 9}, {2, 63}, {1, 33 << 20}, {1 << 62, 12}} {
		if p.fits(64) {
			t.Fatalf("accepted invalid packet: %+v", p)
		}
	}
	require.True(t, videoPacket{offset: 54, size: 10}.fits(64))
}
