package imagegen

import (
	"encoding/binary"
	"math"
	"os"
	"os/exec"
	"testing"

	"github.com/stretchr/testify/require"
)

func projectVideoStrip(data []byte) *ProjectionStrip {
	return projectVideoStripWithHistory(data, 0)
}

func projectionFixture(data []byte, w, h, n int) {
	for i, value := range []uint32{2, uint32(w), uint32(h), uint32(n), 3, 5, 8, 255, 379} {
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

func TestVideoProjectionViewLifetime(t *testing.T) {
	var maps, unmaps, closes int
	m := wanReference{size: projectionBytes, close: func() {
		require.Equal(t, 1, unmaps)
		closes++
	}}
	m = m.withViews(true, func(n int) ([]byte, error) {
		maps++
		require.Equal(t, projectionBytes, n)
		if maps == 1 {
			return nil, os.ErrInvalid
		}
		return make([]byte, n), nil
	}, func(data []byte) error {
		require.Len(t, data, projectionBytes)
		unmaps++
		return nil
	})
	p := &VideoProjection{memory: m}
	p.resetAttempt()
	require.Zero(t, maps)
	require.Nil(t, p.Next(true)) // A failed map can be retried.
	require.Nil(t, p.Next(false))
	for range 10 {
		require.Nil(t, p.Next(false))
	}
	p.resetAttempt()
	require.NoError(t, m.view(4, func(data []byte) error {
		require.Zero(t, binary.LittleEndian.Uint32(data))
		require.Equal(t, 4, cap(data))
		return nil
	}))
	require.Nil(t, p.Next(false))
	require.Equal(t, 2, maps)
	require.Zero(t, unmaps)
	p.Close()
	m.release()
	require.Equal(t, 1, unmaps)
	require.Equal(t, 1, closes)
}

func TestVideoProjectionConcurrentReaders(t *testing.T) {
	data := make([]byte, projectionHeader+24*4*2)
	projectionFixture(data, 1, 1, 2)
	p := &VideoProjection{memory: wanReference{view: func(_ int, use func([]byte) error) error {
		return use(data)
	}}}
	start := make(chan struct{})
	results := make(chan *ProjectionStrip, 8)
	for range cap(results) {
		go func() {
			<-start
			results <- p.Next(false)
		}()
	}
	close(start)
	received := 0
	for range cap(results) {
		if <-results != nil {
			received++
		}
	}
	require.Equal(t, 1, received)
	require.Equal(t, uint32(1), binary.LittleEndian.Uint32(data))
}

func TestLiveVideoProjectionMailbox(t *testing.T) {
	p := NewVideoProjection()
	if p == nil {
		t.Skip("anonymous mapping unavailable")
	}
	defer p.Close()
	require.Nil(t, p.Next(false))
	require.NoError(t, p.memory.view(projectionBytes, func(data []byte) error {
		require.Equal(t, uint32(1), binary.LittleEndian.Uint32(data))
		projectionFixture(data, 1, 1, 2)
		return nil
	}))
	strip := p.Next(false)
	require.NotNil(t, strip)
	require.Equal(t, []byte{255, 191, 127, 0, 191, 255}, strip.RGB)
	require.Equal(t, 3, strip.Window)
	require.Nil(t, p.Next(false))
	require.NoError(t, p.memory.view(projectionBytes, func(data []byte) error {
		require.Equal(t, uint32(1), binary.LittleEndian.Uint32(data))
		binary.LittleEndian.PutUint32(data, 2)
		binary.LittleEndian.PutUint32(data[4:], 0xffffffff)
		return nil
	}))
	require.Nil(t, p.Next(false))
	p.Close()
	require.Nil(t, p.Next(false))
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

func TestLiveProjectionIncludesImportedPrefixInFrameLimit(t *testing.T) {
	v := VideoOptions{Frames: 56, FPS: 24, Long: &LongVideoOptions{Enabled: true, Seconds: 300, Window: 73, Overlap: 56, Method: "motion"}}
	require.NoError(t, v.WithSource(VideoSource{ID: "clip", Frames: 100}, false))
	require.NoError(t, v.ValidateFor(Profile{ModelID: MiniMaxVideoT2V, Width: 64, Height: 64}))
	data := make([]byte, projectionBytes)
	projectionFixture(data, 1, 1, 2)
	binary.LittleEndian.PutUint32(data[16:], uint32(v.Windows()))
	binary.LittleEndian.PutUint32(data[28:], uint32(v.NativeFrames()-17))
	binary.LittleEndian.PutUint32(data[32:], uint32(v.OutputFrames()))
	strip := projectVideoStrip(data)
	require.NotNil(t, strip)
	require.Equal(t, 7256, strip.End)
	binary.LittleEndian.PutUint32(data[32:], 7257)
	require.Nil(t, projectVideoStrip(data))
}

func TestLiveProjectionReopenAndRetry(t *testing.T) {
	p := NewVideoProjection()
	if p == nil {
		t.Skip("anonymous mapping unavailable")
	}
	defer p.Close()
	publish := func() {
		require.NoError(t, p.memory.view(projectionBytes, func(data []byte) error {
			require.Equal(t, uint32(1), binary.LittleEndian.Uint32(data))
			projectionFixture(data, 1, 1, 2)
			return nil
		}))
	}
	require.Nil(t, p.Next(true))
	publish()
	require.Nil(t, p.Next(true), "reopening must skip a stale publication")
	publish()
	require.NotNil(t, p.Next(false))
	publish()
	p.resetAttempt()
	require.NoError(t, p.memory.view(4, func(data []byte) error {
		require.Zero(t, binary.LittleEndian.Uint32(data))
		return nil
	}))
	require.Nil(t, p.Next(false))
	publish()
	require.NotNil(t, p.Next(false))
}

func TestLiveProjectionCloseDuringHandoff(t *testing.T) {
	p := NewVideoProjection()
	if p == nil {
		t.Skip("anonymous mapping unavailable")
	}
	done := make(chan struct{})
	go func() {
		defer close(done)
		p.pass(&exec.Cmd{}, nil)
	}()
	p.Close()
	<-done
	cmd := &exec.Cmd{}
	p.pass(cmd, nil)
	require.Empty(t, cmd.Env)
	require.Empty(t, cmd.ExtraFiles)
}

func TestLiveProjectionPlanarRGBWithTrimmedTail(t *testing.T) {
	// 48 requested frames align to 56 in the native worker. The last
	// motion window contains only 9 new frames and 8 frames of padding.
	const n = 13 * 11 * 3
	data := make([]byte, projectionHeader+24*n*4)
	projectionFixture(data, 13, 11, 3)
	binary.LittleEndian.PutUint32(data[28:], 39)
	binary.LittleEndian.PutUint32(data[32:], 48)
	for off := 64; off < len(data); off += 4 {
		binary.LittleEndian.PutUint32(data[off:], math.Float32bits(float32((off%97)-48)/96))
	}
	strip := projectVideoStrip(data)
	require.NotNil(t, strip)
	require.Equal(t, 2, strip.Frames)
	// Scalar reference uses the original, untrimmed spacing for every channel.
	f := func(off int) float32 { return math.Float32frombits(binary.LittleEndian.Uint32(data[off:])) }
	want := make([]byte, 13*11*2*3)
	for i := range want {
		var sum float32
		for c := range 24 {
			sum += f(projectionHeader+4*(c*n+i/3)) * f(64+4*(3*c+i%3))
		}
		want[i] = projectionByte(sum + f(352+4*(i%3)))
	}
	require.Equal(t, want, strip.RGB)
	// Just one useful frame left. A single odd plane must not read past
	// the end or use a truncated input stride.
	binary.LittleEndian.PutUint32(data[32:], 40)
	last := projectVideoStrip(data)
	require.NotNil(t, last)
	require.Equal(t, 1, last.Frames)
	require.Equal(t, want[:13*11*3], last.RGB)
}

func TestLiveProjectionLastVectorAndTail(t *testing.T) {
	// An unpaired four-pixel vector, with zero to three scalar pixels.
	for stride := 68; stride <= 71; stride++ {
		data := make([]byte, projectionHeader+24*stride*4)
		put := func(pos int, x float32) { binary.LittleEndian.PutUint32(data[pos:], math.Float32bits(x)) }
		put(64+4*23*3, 1)
		for i := range stride {
			put(projectionHeader+4*(23*stride+i), float32(i-34)/36)
		}
		var dst [3 * 72]byte
		for i := range dst {
			dst[i] = 123
		}
		used := projectVideoBlocks(dst[:3*stride], data, stride)
		if used == 0 {
			t.Skip("portable projection")
		}
		require.Equal(t, 68, used)
		for i := range used {
			require.Equal(t, [3]byte{projectionByte(float32(i-34) / 36), 127, 127}, [3]byte(dst[i*3:]))
		}
		for _, b := range dst[3*used:] {
			require.Equal(t, byte(123), b)
		}
	}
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
