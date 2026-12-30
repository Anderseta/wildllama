package imagegen

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestMiniMaxPosterSizeReadsOnlyVP8Header(t *testing.T) {
	p := videoPacket{offset: 1, size: (16 << 20) + 1}
	header := []byte{0, 0x30, 0, 0, 0x9d, 1, 0x2a, 64, 0, 64, 0}
	reader := &packetReadCounter{Reader: bytes.NewReader(header)}
	size, err := p.webpSize(reader, p.offset+p.size)
	require.NoError(t, err)
	require.Equal(t, 20+p.size+1, size)
	require.Equal(t, videoKeyframeHeaderBytes, reader.read)
	require.Equal(t, 1, reader.calls)
	header[1] |= 1
	_, err = p.webpSize(reader, p.offset+p.size)
	require.ErrorContains(t, err, "VP8 keyframe")
	_, err = p.webpSize(reader, p.offset+p.size-1)
	require.ErrorContains(t, err, "frame size")
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	_, err = MiddleVideoWebPSizeContext(ctx, nil, 5)
	require.ErrorIs(t, err, context.Canceled)
}

func TestVideoPosterRejectsChangeDuringExtraction(t *testing.T) {
	const frames = 5
	f, err := os.Create(filepath.Join(t.TempDir(), "clip.webm"))
	require.NoError(t, err)
	defer f.Close()
	_, err = f.Write(videoTestHeaders(2, "A_PCM/INT/LIT", frames))
	require.NoError(t, err)
	before, err := f.Stat()
	require.NoError(t, err)
	stamp, reliable := conditioningFileStamp(f, before)

	err = readVideoPoster(t.Context(), f, frames, func(packet videoPacket, length int64) error {
		_, err := packet.webp(t.Context(), f, length)
		require.NoError(t, err)
		// A valid middle frame must not mask a concurrent edit to the tail.
		return f.Truncate(length - 1)
	})
	require.ErrorContains(t, err, "video changed")
	if reliable {
		_, hit := posterPacket(stamp, frames)
		require.False(t, hit)
	}
}
