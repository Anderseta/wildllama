package imagegen

import (
	"github.com/stretchr/testify/require"
	"testing"
)

func TestMiniMaxLongVideoTimeline(t *testing.T) {
	p := Profile{ModelID: MiniMaxVideoI2V, Width: 768, Height: 1024, Sampler: "euler"}
	v := VideoOptions{Frames: 141, FPS: 24, Long: &LongVideoOptions{Seconds: 60, Window: 141, Overlap: 22, Method: "context", KeepReference: true, Resume: true}}
	r := Request{Video: &v, ReferenceImages: []string{"first.png"}}
	require.NoError(t, v.ValidateFor(p))
	require.Equal(t, 141, v.OutputFrames())
	require.Equal(t, "first.png", imageArgument(t, buildArguments(p, r, "dir", "clip.webm", 7), "--init-img"))
	v.Long.Enabled = true
	v.Story = "day\nnight"
	require.NoError(t, v.ValidateFor(p))
	require.Equal(t, "1440,141,22,0", v.WindowsSpec())
	require.Equal(t, 1450, v.NativeFrames())
	require.Equal(t, 1440, v.OutputFrames())
	require.Equal(t, 12, v.Windows())
	require.Equal(t, 8, v.CheckpointUnits(8))
	require.Equal(t, "1450", imageArgument(t, buildArguments(p, r, "dir", "clip.webm", 7), "--video-frames"))
	require.Equal(t, "first.png", imageArgument(t, buildArguments(p, r, "dir", "clip.webm", 7), "--ref-image"))
	require.Equal(t, int64(1440*768*1024*3), v.FrameBufferBytes(p))
	require.Error(t, v.CheckFrameMemory(p, 3<<30))
	require.NoError(t, v.CheckFrameMemory(p, 4<<30))
	v.Long.Method = "motion"
	require.Equal(t, 12, v.CheckpointUnits(8))
	require.Error(t, v.ValidateFor(Profile{ModelID: WanRapidI2V}))
	v.Long.Seconds = 300
	require.Error(t, v.ValidateFor(p))
	v.Long.Resume = false
	require.NoError(t, v.ValidateFor(p))
	v.Long.Overlap = 141
	require.Error(t, v.ValidateFor(p))
	v.Long.Overlap = 22
	v.Long.Seconds = 3
	require.Error(t, v.ValidateFor(p))
	v.Long.Seconds = 60
	v.Story = "one\n\nthree"
	require.Error(t, v.ValidateFor(p))
}
func TestMiniMaxWindowProgress(t *testing.T) {
	for _, test := range []struct {
		line string
		want int
	}{
		{"wildvideo h3 window 3/12 step 2/8 motion 0", 14},
		{"wildvideo h3 window 3/12 step 2/8 motion 1", 17},
	} {
		var w wanProgress
		p, ok := w.observe("[I] "+test.line+" --- log", 8)
		require.True(t, ok)
		require.Equal(t, test.want, p.Current)
		require.Equal(t, 96, p.Total)
		require.Contains(t, p.Message, "Janela 3/12")
		_, ok = w.observe("|==| 8/8", 8)
		require.False(t, ok)
	}
}

func TestMiniMaxWindowDecodeProgress(t *testing.T) {
	var w wanProgress
	w.restart(1)
	w.h3Blocks = 85
	w.motion = true
	p, ok := w.observe("wildvideo resumed step 2/12", 8)
	require.True(t, ok)
	require.Contains(t, p.Message, "2/12 janelas")
	p, ok = w.observe("generating latent video completed", 8)
	require.True(t, ok)
	require.Contains(t, p.Message, "áudio")
	w.observe("decoding audio latent completed", 8)
	for i := 1; i <= 85; i++ {
		w.observe("wildvideo tile 0/2", 8)
		p, ok = w.observe("|==| 2/2", 8)
		require.True(t, ok)
		if i == 1 {
			require.Less(t, p.VideoPercent, 89)
		}
	}
	require.Contains(t, p.Message, "85/85")
	require.Equal(t, 98, p.VideoPercent)
}
