package imagegen

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestMiniMaxHistoryAudioInputs(t *testing.T) {
	for _, tc := range []struct {
		name          string
		keep          int
		silent        bool
		inputs        []string
		begin, source string
	}{
		{"original", 123, false, []string{"-vn", "-i", "old", "-vn", "-i", "new"}, "[2:a]", "[1:a]aresample=48000,apad"},
		{"silent", 123, true, []string{"-vn", "-i", "new"}, "[1:a]", "anullsrc=r=48000:cl=stereo"},
		{"only-new", 0, false, nil, "[0:a]", ""},
		{"only-new-silent", 0, true, nil, "[0:a]", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			args := appendHistorySound(nil, "old", "new", tc.keep, 22, 70, tc.silent)
			require.Equal(t, append(tc.inputs, "-filter_complex_threads", "2", "-filter_complex"), args[:len(args)-1])
			graph := args[len(args)-1]
			require.Contains(t, graph, tc.begin+"aresample=48000,apad,atrim=")
			if tc.keep != 0 {
				require.Contains(t, graph, "start_sample=42560:end_sample=140000")
				require.Contains(t, graph, "[new];"+tc.source)
				require.Contains(t, graph, "atrim=end_sample=246000,asetpts=N/SR/TB[old];[old][new]acrossfade=ns=1440[sound]")
			} else {
				require.Contains(t, graph, "start_sample=44000:end_sample=140000,asetpts=N/SR/TB[sound]")
				require.NotContains(t, graph, "acrossfade")
			}
		})
	}
}

func TestMiniMaxHistoryAudioFirstPackets(t *testing.T) {
	// A source can use audio on track 1. Only the import scan may accept
	// this order, and all five track 2 pictures must still pass inspection.
	e := videoTestElement
	audio := e([]byte{0xae}, []byte{0xd7, 0x81, 1, 0x83, 0x81, 2}, e([]byte{0x86}, []byte("A_OPUS")))
	video := e([]byte{0xae}, []byte{0xd7, 0x81, 2, 0x83, 0x81, 1, 0xe0, 0x86, 0xb0, 0x81, 64, 0xba, 0x81, 64}, e([]byte{0x86}, []byte("V_VP8")))
	tracks := e([]byte{0x16, 0x54, 0xae, 0x6b}, audio, video)
	blocks := e([]byte{0xa3}, []byte{0x81, 0, 0, 0x80, 42})
	for _, ms := range []byte{0, 42, 83, 125, 167} {
		blocks = append(blocks, e([]byte{0xa3}, []byte{0x82, 0, ms, 0x80, 0x30, 0, 0, 0x9d, 1, 0x2a, 64, 0, 64, 0, 0, 0})...)
	}
	cluster := e([]byte{0x1f, 0x43, 0xb6, 0x75}, []byte{0xe7, 0x81, 0}, blocks)
	raw := append([]byte{0x1a, 0x45, 0xdf, 0xa3, 0x80}, e([]byte{0x18, 0x53, 0x80, 0x67}, tracks, cluster)...)
	scan := func(importing bool) error {
		_, err := inspectVideoPackets(t.Context(), bytes.NewReader(raw), int64(len(raw)), 5, 64, 64, true, nil, nil, importing)
		return err
	}
	require.NoError(t, scan(true))
	require.ErrorContains(t, scan(false), "VP8 video track on WebM track 1")
	last := bytes.LastIndex(raw, []byte{0x82, 0, 167, 0x80})
	require.Positive(t, last)
	raw[last+2]++
	require.ErrorContains(t, scan(true), "timestamp conversion")
	raw[last+2]--
	raw[last+4] |= 1
	require.ErrorContains(t, scan(true), "video frame 5")
}

// Only EBML headers and byte counters. No video or audio codec is used.
func TestMiniMaxNativePCMExtent(t *testing.T) {
	element := videoTestElement
	v := VideoOptions{Frames: 24}
	out := v.nativeVideoOutput("", 64, 64, 17, true)
	require.Equal(t, 7, out.frames)
	require.Equal(t, 24, out.pcmFrames)
	for _, rate := range [][]byte{
		binary.BigEndian.AppendUint32(nil, math.Float32bits(32000)),
		binary.BigEndian.AppendUint64(nil, math.Float64bits(32000)),
	} {
		for _, channels := range []byte{1, 2} {
			audio := element([]byte{0xae},
				element([]byte{0xe1}, element([]byte{0xb5}, rate), []byte{0x62, 0x64, 0x81, 16, 0x9f, 0x81, channels}),
				[]byte{0xd7, 0x81, 2, 0x83, 0x81, 2}, element([]byte{0x86}, []byte("A_PCM/INT/LIT")))
			video := element([]byte{0xae}, []byte{0xd7, 0x81, 1, 0x83, 0x81, 1, 0xe0, 0x86, 0xb0, 0x81, 64, 0xba, 0x81, 64}, element([]byte{0x86}, []byte("V_VP8")))
			tracks := element([]byte{0x16, 0x54, 0xae, 0x6b}, video, audio)
			picture := element([]byte{0xa3}, []byte{0x81, 0, 0, 0x80, 0x30, 0, 0, 0x9d, 1, 0x2a, 64, 0, 64, 0, 0, 0})
			for _, samples := range []int{2, 9333, 31199, 31200, 32000} {
				sound := func(n int) []byte {
					return element([]byte{0xa3}, []byte{0x82, 0, 0, 0x80}, make([]byte, n*2*int(channels)))
				}
				cluster := element([]byte{0x1f, 0x43, 0xb6, 0x75}, sound(1), bytes.Repeat(picture, out.frames), sound(samples-1))
				raw := append([]byte{0x1a, 0x45, 0xdf, 0xa3, 0x80}, element([]byte{0x18, 0x53, 0x80, 0x67}, tracks, cluster)...)
				_, err := inspectWebMStream(t.Context(), bytes.NewReader(raw), int64(len(raw)), out, nil, nil, false)
				if samples < 31200 {
					require.ErrorContains(t, err, "incomplete MiniMax PCM audio track")
				} else {
					require.NoError(t, err)
				}
				// Generic checks of supplied material permit shorter sound.
				_, err = inspectVideoPackets(t.Context(), bytes.NewReader(raw), int64(len(raw)), out.frames, 64, 64, true, nil, nil, false)
				require.NoError(t, err)
			}
		}
	}
}
