package imagegen

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

// Only the container and headers matter to the scanner. All payloads
// are empty padding and no codec or media runtime is invoked.
func videoTestElement(id []byte, parts ...[]byte) []byte {
	data := bytes.Join(parts, nil)
	size := len(data)
	if size < 127 {
		id = append(id, byte(0x80|size))
	} else {
		id = append(id, byte(0x20|size>>16), byte(size>>8), byte(size))
	}
	return append(id, data...)
}

func videoTestHeaders(audioKind byte, codec string, frames int) []byte {
	video := videoTestElement([]byte{0xae},
		[]byte{0xd7, 0x81, 1, 0x83, 0x81, 1, 0xe0, 0x86, 0xb0, 0x81, 64, 0xba, 0x81, 64},
		videoTestElement([]byte{0x86}, []byte("V_VP8")))
	var audio, sound []byte
	if codec != "" {
		audio = videoTestElement([]byte{0xae},
			[]byte{0xd7, 0x81, 2, 0x83, 0x81, audioKind},
			videoTestElement([]byte{0x86}, []byte(codec)))
		sound = videoTestElement([]byte{0xa3}, []byte{0x82, 0, 0, 0x80}, make([]byte, 5332))
	}
	header := []byte{0x1a, 0x45, 0xdf, 0xa3, 0x80, 0x18, 0x53, 0x80, 0x67, 0xff}
	header = append(header, videoTestElement([]byte{0x16, 0x54, 0xae, 0x6b}, video, audio)...)
	packet := videoTestElement([]byte{0xa3}, []byte{0x81, 0, 0, 0x80, 0x30, 0, 0, 0x9d, 1, 0x2a, 64, 0, 64, 0}, make([]byte, 8192))
	cluster := videoTestElement([]byte{0x1f, 0x43, 0xb6, 0x75}, bytes.Repeat(append(packet, sound...), frames))
	return append(header, cluster...)
}

type packetReadCounter struct {
	*bytes.Reader
	read  int
	calls int
}

func (r *packetReadCounter) ReadAt(p []byte, off int64) (int, error) {
	n, err := r.Reader.ReadAt(p, off)
	r.calls++
	r.read += n
	return n, err
}

func TestSilentVideoPacketReadAhead(t *testing.T) {
	const frames = 48
	raw := videoTestHeaders(0, "", frames)
	rd := &packetReadCounter{Reader: bytes.NewReader(raw)}
	n, err := inspectVideoPackets(t.Context(), rd, int64(len(raw)), frames, 64, 64, false, nil, nil, false)
	require.NoError(t, err)
	require.Equal(t, frames, n)
	require.LessOrEqual(t, rd.calls, frames)
	require.LessOrEqual(t, rd.read, 4096+64*(frames-1))
	raw[bytes.LastIndex(raw, []byte{0x9d, 1, 0x2a})] = 0
	_, err = inspectVideoPackets(t.Context(), rd, int64(len(raw)), frames, 64, 64, false, nil, nil, false)
	require.ErrorContains(t, err, "frame 48")
}

func BenchmarkSilentVideoPacketScan(b *testing.B) {
	const frames = 128
	raw := videoTestHeaders(0, "", frames)
	rd := &packetReadCounter{Reader: bytes.NewReader(raw)}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := inspectVideoPackets(b.Context(), rd, int64(len(raw)), frames, 64, 64, false, nil, nil, false); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(rd.read)/float64(b.N), "read-B/op")
}

// Include the file open and both snapshots. A fresh check on every pass
// forces the scanner to read each packet header from the real file handle.
func BenchmarkValidateVideoPackets(b *testing.B) {
	for _, tc := range []struct{ name, audio string }{
		{"Wan", ""}, {"MiniMax", "A_PCM/INT/LIT"},
	} {
		b.Run(tc.name, func(b *testing.B) {
			out := webMOutput{path: filepath.Join(b.TempDir(), "generated.webm"), frames: 128, width: 64, height: 64, audio: tc.audio != ""}
			if err := os.WriteFile(out.path, videoTestHeaders(2, tc.audio, out.frames), 0600); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			for b.Loop() {
				var check webMCheck
				if err := check.validate(b.Context(), out); err != nil || check.packet.size == 0 {
					b.Fatalf("packet validation: %v, packet %+v", err, check.packet)
				}
			}
		})
	}
}

func TestValidateVideoPacketOffsets(t *testing.T) {
	for _, codec := range []string{"", "A_PCM/INT/LIT"} {
		out := webMOutput{path: filepath.Join(t.TempDir(), "frames.webm"), frames: 32, width: 64, height: 64, audio: codec != ""}
		raw := videoTestHeaders(2, codec, out.frames)
		require.NoError(t, os.WriteFile(out.path, raw, 0600))
		var check webMCheck
		require.NoError(t, check.validate(t.Context(), out))
		var expected videoPacket
		_, err := inspectVideoPackets(t.Context(), bytes.NewReader(raw), int64(len(raw)), out.frames, 64, 64, out.audio,
			func(off, size int64) error { expected = videoPacket{off, size}; return nil }, nil, false)
		require.NoError(t, err)
		require.Positive(t, expected.size)
		require.Equal(t, expected, check.packet)
		raw[bytes.LastIndex(raw, []byte{0x9d, 1, 0x2a})] = 0
		require.NoError(t, os.WriteFile(out.path, raw, 0600))
		require.ErrorContains(t, new(webMCheck).validate(t.Context(), out), "frame 32")
	}
}

func TestMiniMaxNativePacketReadAhead(t *testing.T) {
	const frames = 48
	raw := videoTestHeaders(2, "A_PCM/INT/LIT", frames)
	rd := &packetReadCounter{Reader: bytes.NewReader(raw)}
	n, err := inspectVideoPackets(t.Context(), rd, int64(len(raw)), frames, 64, 64, true, nil, nil, false)
	require.NoError(t, err)
	require.Equal(t, frames, n)
	require.LessOrEqual(t, rd.calls, frames*2)
	require.LessOrEqual(t, rd.read, 4096+64*(frames*2-1))
	t.Logf("headers: %d bytes, %d reads for %d packets", rd.read, rd.calls, 2*frames)
	// Corruption in the very last picture must still be caught.
	raw[bytes.LastIndex(raw, []byte{0x9d, 1, 0x2a})] = 0
	_, err = inspectVideoPackets(t.Context(), rd, int64(len(raw)), frames, 64, 64, true, nil, nil, false)
	require.ErrorContains(t, err, "frame 48")
}

func TestVideoTrackTwoMustCarrySound(t *testing.T) {
	for _, tc := range []struct {
		kind  byte
		codec string
		valid bool
	}{
		{2, "A_OPUS", true}, {17, "S_TEXT/UTF8", false}, {17, "A_OPUS", false}, {2, "V_VP8", false},
	} {
		raw := videoTestHeaders(tc.kind, tc.codec, 1)
		_, err := inspectVideoPackets(t.Context(), bytes.NewReader(raw), int64(len(raw)), 1, 64, 64, true, nil, nil, false)
		if tc.valid {
			require.NoError(t, err)
		} else {
			require.ErrorContains(t, err, "audio")
		}
	}
}

func TestVideoDetailsSkipLargeClusters(t *testing.T) {
	raw := videoTestHeaders(2, "A_PCM/INT/LIT", 24)
	tag := videoTestElement([]byte{0x67, 0xc8}, videoTestElement([]byte{0x45, 0xa3}, []byte("COMMENT")), videoTestElement([]byte{0x44, 0x87}, []byte("stored")))
	raw = append(raw, videoTestElement([]byte{0x12, 0x54, 0xc3, 0x67}, videoTestElement([]byte{0x73, 0x73}, tag))...)
	var value []byte
	r := &packetReadCounter{Reader: bytes.NewReader(raw)}
	_, err := inspectVideoPackets(t.Context(), r, int64(len(raw)), 24, 0, 0, false, nil, &value, false)
	require.NoError(t, err)
	require.Equal(t, "stored", string(value))
	require.Equal(t, 2, r.calls)
}

func TestVideoSnapshotRejectsReplacedSource(t *testing.T) {
	path := filepath.Join(t.TempDir(), "input")
	require.NoError(t, os.WriteFile(path, []byte("first"), 0600))
	first, err := snapshotVideoSource(path)
	require.NoError(t, err)
	require.NoError(t, first.check())
	require.NoError(t, os.Rename(path, path+".old"))
	require.NoError(t, os.WriteFile(path, []byte("other"), 0600))
	stamp := first.info.ModTime()
	require.NoError(t, os.Chtimes(path, stamp, stamp))
	require.Error(t, first.check())
}

func TestVideoCommentLookupSkipsOtherStrings(t *testing.T) {
	element := videoTestElement
	tag := func(name string, value []byte) []byte {
		// The string is deliberately before the name.
		return element([]byte{0x67, 0xc8}, element([]byte{0x44, 0x87}, value), element([]byte{0x45, 0xa3}, []byte(name)))
	}
	tags := element([]byte{0x12, 0x54, 0xc3, 0x67}, element([]byte{0x73, 0x73},
		tag("OTHER", make([]byte, 1<<20)), tag("COMMENT", []byte("saved"))))
	raw := append(videoTestHeaders(2, "A_PCM/INT/LIT", 12), tags...)
	var value []byte
	rd := &packetReadCounter{Reader: bytes.NewReader(raw)}
	_, err := inspectVideoPackets(t.Context(), rd, int64(len(raw)), 12, 0, 0, false, nil, &value, false)
	require.NoError(t, err)
	require.Equal(t, "saved", string(value))
	require.Less(t, rd.read, 10<<10)
	t.Logf("tag lookup: %d bytes, %d reads", rd.read, rd.calls)
	// Finding the metadata does not stand in for validating the stream.
	_, err = inspectVideoPackets(t.Context(), bytes.NewReader(raw), int64(len(raw)), 13, 64, 64, true, nil, &value, false)
	require.ErrorContains(t, err, "expected 13")
}

func TestVideoHistoryChangeStamp(t *testing.T) {
	path := filepath.Join(t.TempDir(), "reference")
	require.NoError(t, os.WriteFile(path, []byte("first"), 0600))
	src, err := snapshotVideoSource(path)
	require.NoError(t, err)
	require.NoError(t, src.check())
	// Simulate the same inode, size and mtime after another write, without
	// depending on the filesystem's timestamp granularity.
	changed := src
	changed.stamp = "different-change-time"
	require.ErrorContains(t, changed.check(), "alterado")
	src.stamp = ""
	require.NoError(t, src.check())
}

func TestMiniMaxSourceProgress(t *testing.T) {
	s := VideoSource{Frames: 48}
	require.Nil(t, sourceProgress(&s, 2, true, nil))
	var percent int
	notify := func(p int) { percent = p }
	direct := sourceProgress(&s, 2, true, notify)
	direct("frame=3")
	direct("out_time_us=1000000")
	require.Equal(t, 50, percent)
	require.Equal(t, 48, s.Frames)
	count := sourceProgress(&s, 0, false, nil)
	count("frame=  24")
	count("frame=N/A")
	count("frame=-1")
	require.Equal(t, 24, s.Frames)
	sourceProgress(&s, 2, false, notify)("frame=49")
	require.Equal(t, 99, percent)
	require.Equal(t, 49, s.Frames)
}

func TestVideoMetadataCaptureBounds(t *testing.T) {
	output := videoDiagnostics{limit: 4}
	for _, part := range []string{"ab", "cd"} {
		n, err := output.Write([]byte(part))
		require.NoError(t, err)
		require.Equal(t, len(part), n)
	}
	require.False(t, output.truncated)
	for range 3 {
		n, err := output.Write([]byte("extra"))
		require.NoError(t, err)
		require.Equal(t, 5, n)
	}
	require.True(t, output.truncated)
	require.Equal(t, "abcd", output.msg.String())
}
