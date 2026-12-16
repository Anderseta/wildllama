package imagegen

import (
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/require"
)

func projectionFixture(data []byte, w, h, n int) {
	for i, value := range []uint32{2, uint32(w), uint32(h), uint32(n), 3, 5, 8, 260, 380} {
		binary.LittleEndian.PutUint32(data[i*4:], value)
	}
	put := func(offset int, v float32) { binary.LittleEndian.PutUint32(data[offset:], math.Float32bits(v)) }
	put(64, 1)
	put(64+4*(23*3+2), 1)
	put(352+4, 0.5)
	put(projectionHeader, 2)
	put(projectionHeader+4, -1)
	put(projectionHeader+4*(w*h*n*23+1), 1)
}

func TestLiveVideoProjectionMailbox(t *testing.T) {
	p := NewVideoProjection()
	if p == nil {
		t.Skip("anonymous mapping unavailable")
	}
	defer p.Close()
	require.Nil(t, p.Next())
	require.NoError(t, p.memory.view(projectionBytes, func(data []byte) error {
		require.Equal(t, uint32(1), binary.LittleEndian.Uint32(data))
		projectionFixture(data, 1, 1, 2)
		return nil
	}))
	strip := p.Next()
	require.NotNil(t, strip)
	require.Equal(t, []byte{255, 191, 127, 0, 191, 255}, strip.RGB)
	require.Equal(t, 3, strip.Window)
	require.Nil(t, p.Next())
	require.NoError(t, p.memory.view(projectionBytes, func(data []byte) error {
		require.Equal(t, uint32(1), binary.LittleEndian.Uint32(data))
		binary.LittleEndian.PutUint32(data, 2)
		binary.LittleEndian.PutUint32(data[4:], 0xffffffff)
		return nil
	}))
	require.Nil(t, p.Next())
	p.Close()
	require.Nil(t, p.Next())
	require.Equal(t, []byte{255, 191, 127, 0, 191, 255}, strip.RGB)
}

func TestLiveProjectionRejectsOversizedOrTruncatedSamples(t *testing.T) {
	data := make([]byte, projectionBytes)
	projectionFixture(data, 48, 36, 12)
	require.NotNil(t, projectVideoStrip(data))
	require.Nil(t, projectVideoStrip(data[:projectionHeader+1]))
	binary.LittleEndian.PutUint32(data[12:], 24)
	require.Nil(t, projectVideoStrip(data))
}

func BenchmarkLiveProjection(b *testing.B) {
	data := make([]byte, projectionBytes)
	projectionFixture(data, 48, 36, 12)
	b.ReportAllocs()
	b.ResetTimer()
	for b.Loop() {
		if projectVideoStrip(data) == nil {
			b.Fatal("missing strip")
		}
	}
}
