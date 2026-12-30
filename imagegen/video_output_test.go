package imagegen

import (
	"bytes"
	"context"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/stretchr/testify/require"
)

func publishWebM(partial, target string, frames, width, height int, audio bool) error {
	var check webMCheck
	return check.publish(webMOutput{partial, frames, width, height, audio, 0}, target)
}

func TestMiniMaxRecoveryOutputHandoff(t *testing.T) {
	dir := t.TempDir()
	out := webMOutput{filepath.Join(dir, "generated.webm"), 12, 64, 64, true, 12}
	target := filepath.Join(dir, "final.webm")
	raw := videoTestHeaders(2, "A_PCM/INT/LIT", out.frames)
	require.NoError(t, os.WriteFile(out.path, raw, 0600))
	var check webMCheck
	defer check.release()
	require.NoError(t, check.probe(t.Context(), out))
	require.Positive(t, check.packet.size)
	if runtime.GOOS == "windows" {
		require.NotNil(t, check.pin)
		writer, err := os.OpenFile(out.path, os.O_WRONLY, 0)
		if err == nil {
			writer.Close()
			t.Fatal("another writer acquired the output during the handoff")
		}
	}
	require.NoError(t, check.publish(out, target))
	require.Nil(t, check.pin)
	actual, err := os.ReadFile(target)
	require.NoError(t, err)
	require.Equal(t, raw, actual)
}

func TestMiniMaxRecoveryRevalidatesOutput(t *testing.T) {
	dir := t.TempDir()
	out := webMOutput{filepath.Join(dir, "generated.webm"), 8, 64, 64, true, 8}
	target := filepath.Join(dir, "published.webm")
	raw := videoTestHeaders(2, "A_PCM/INT/LIT", out.frames)
	require.NoError(t, os.WriteFile(out.path, raw, 0600))
	var check webMCheck
	defer check.release()
	for _, change := range []func(*webMOutput){
		func(o *webMOutput) { o.width *= 2 },
		func(o *webMOutput) { o.height *= 2 },
		func(o *webMOutput) { o.frames-- },
	} {
		require.NoError(t, check.probe(t.Context(), out))
		next := out
		change(&next)
		require.Error(t, check.publish(next, target))
		require.Nil(t, check.pin)
		require.NoFileExists(t, target)
	}

	// Even if both names have the same size and timestamp, validation of
	// the native file cannot stand in for checking the final joined clip.
	require.NoError(t, check.probe(t.Context(), out))
	joined := out
	joined.path = filepath.Join(dir, "joined.webm")
	raw[bytes.LastIndex(raw, []byte{0x9d, 1, 0x2a})] = 0
	require.NoError(t, os.WriteFile(joined.path, raw, 0600))
	stamp := check.snapshot.info.ModTime()
	require.NoError(t, os.Chtimes(joined.path, stamp, stamp))
	require.ErrorContains(t, check.publish(joined, target), "frame 8")
	require.Nil(t, check.pin)
	require.NoFileExists(t, target)

	require.NoError(t, check.probe(t.Context(), out))
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	require.ErrorIs(t, check.validate(ctx, out), context.Canceled)
	require.Nil(t, check.pin)
	require.NoError(t, os.Remove(out.path))
	require.Error(t, check.probe(t.Context(), joined))
	require.NoError(t, os.Remove(joined.path))
}

func TestMiniMaxRecoveryRechecksRequiredAudio(t *testing.T) {
	out := webMOutput{filepath.Join(t.TempDir(), "partial"), 5, 64, 64, false, 0}
	data := videoTestHeaders(17, "S_TEXT/UTF8", out.frames)
	require.NoError(t, os.WriteFile(out.path, data, 0600))
	var check webMCheck
	defer check.release()
	require.NoError(t, check.probe(t.Context(), out))
	out.audio = true
	require.ErrorContains(t, check.validate(t.Context(), out), "audio")
	require.Nil(t, check.pin)
}

func TestMiniMaxAudioPacketBoundaries(t *testing.T) {
	// Only the compact EBML fields and a few placeholder sample bytes.
	for _, tc := range []struct {
		codec    string
		channels byte
		payload  int
		valid    bool
	}{
		{"A_PCM/INT/LIT", 2, 4, true},
		{"A_PCM/INT/LIT", 2, 2, false},
		{"A_PCM/INT/LIT", 1, 2, true},
		{"A_PCM/INT/LIT", 1, 3, false},
		{"A_OPUS", 2, 3, true},
	} {
		element := videoTestElement
		track := element([]byte{0xae},
			element([]byte{0xe1}, []byte{0x62, 0x64, 0x81, 16, 0x9f, 0x81, tc.channels}),
			[]byte{0xd7, 0x81, 2, 0x83, 0x81, 2}, element([]byte{0x86}, []byte(tc.codec)))
		video := element([]byte{0xae}, []byte{0xd7, 0x81, 1, 0x83, 0x81, 1}, element([]byte{0x86}, []byte("V_VP8")))
		tracks := element([]byte{0x16, 0x54, 0xae, 0x6b}, video, track)
		cluster := element([]byte{0x1f, 0x43, 0xb6, 0x75}, element([]byte{0xa3}, []byte{0x82, 0, 0, 0x80}, make([]byte, tc.payload)))
		raw := append([]byte{0x1a, 0x45, 0xdf, 0xa3, 0x80}, element([]byte{0x18, 0x53, 0x80, 0x67}, tracks, cluster)...)
		_, err := inspectVideoPackets(t.Context(), bytes.NewReader(raw), int64(len(raw)), 0, 0, 0, true, nil, nil, false)
		if tc.valid {
			require.NoError(t, err)
		} else {
			require.ErrorContains(t, err, "PCM audio sample")
		}
	}
}
