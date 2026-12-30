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
	audio := videoTestElement([]byte{0xae},
		[]byte{0xd7, 0x81, 2, 0x83, 0x81, audioKind},
		videoTestElement([]byte{0x86}, []byte(codec)))
	header := []byte{0x1a, 0x45, 0xdf, 0xa3, 0x80, 0x18, 0x53, 0x80, 0x67, 0xff}
	header = append(header, videoTestElement([]byte{0x16, 0x54, 0xae, 0x6b}, video, audio)...)
	packet := videoTestElement([]byte{0xa3}, []byte{0x81, 0, 0, 0x80, 0x30, 0, 0, 0x9d, 1, 0x2a, 64, 0, 64, 0}, make([]byte, 8192))
	sound := videoTestElement([]byte{0xa3}, []byte{0x82, 0, 0, 0x80}, make([]byte, 5332))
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

func TestMiniMaxNativePacketReadAhead(t *testing.T) {
	const frames = 48
	raw := videoTestHeaders(2, "A_PCM/INT/LIT", frames)
	rd := &packetReadCounter{Reader: bytes.NewReader(raw)}
	n, err := inspectVideoPackets(t.Context(), rd, int64(len(raw)), frames, 64, 64, true, nil, nil, false)
	require.NoError(t, err)
	require.Equal(t, frames, n)
	require.LessOrEqual(t, rd.calls, frames*2)
	require.LessOrEqual(t, rd.read, 4096+256*(frames*2-1))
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
