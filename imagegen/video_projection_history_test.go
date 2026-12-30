package imagegen

import (
	"encoding/binary"
	"os/exec"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestMiniMaxProjectionImportedHistory(t *testing.T) {
	const width, height = 16, 16
	data := make([]byte, projectionHeader+width*height*21*24*4)
	p := &VideoProjection{memory: wanReference{view: func(_ int, use func([]byte) error) error {
		return use(data)
	}}}
	publish := func(window, start, end, frames int) *ProjectionStrip {
		projectionFixture(data, width, height, frames)
		binary.LittleEndian.PutUint32(data[16:], uint32(window))
		binary.LittleEndian.PutUint32(data[28:], uint32(start))
		binary.LittleEndian.PutUint32(data[32:], uint32(end))
		return p.Next(false)
	}

	// 56 imported frames plus 72 new frames are aligned to 141. The worker
	// samples only the final 85 frames, so 11 of 13 previews are useful.
	p.pass(&exec.Cmd{}, &VideoHistory{Prefix: 56, Frames: 300})
	strip := publish(1, 0, 128, 13)
	require.NotNil(t, strip)
	require.Equal(t, 56, strip.Start)
	require.Equal(t, 128, strip.End)
	require.Equal(t, 11, strip.Frames)
	require.Len(t, strip.RGB, 11*width*height*3)
	require.Equal(t, strip, publish(1, 56, 128, 13))
	require.Nil(t, publish(1, 0, 56, 13))

	next := publish(2, 141, 213, 13)
	require.NotNil(t, next)
	require.Equal(t, 141, next.Start)
	require.Equal(t, 11, next.Frames)

	p.pass(&exec.Cmd{}, nil)
	plain := publish(1, 0, 128, 21)
	require.NotNil(t, plain)
	require.Zero(t, plain.Start)
	require.Equal(t, 19, plain.Frames)
}
