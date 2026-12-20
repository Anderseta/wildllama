package imagegen

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
)

// VideoSource describes the prepared clip, never a caller-supplied path.
type VideoSource struct {
	ID             string `json:"id"`
	Width          int    `json:"width"`
	Height         int    `json:"height"`
	OriginalWidth  int    `json:"original_width"`
	OriginalHeight int    `json:"original_height"`
	CropWidth      int    `json:"crop_width"`
	CropHeight     int    `json:"crop_height"`
	Frames         int    `json:"frames"`
	Audio          bool   `json:"audio"`
}

type VideoHistory struct {
	ID      string `json:"id"`
	Frames  int    `json:"frames"`
	Prefix  int    `json:"prefix"`
	Include bool   `json:"include"`
}

func (v VideoOptions) PublishedFrames() int {
	n := v.OutputFrames()
	if h := v.History; h != nil {
		n -= h.Prefix
		if h.Include {
			n += h.Frames
		}
	}
	return n
}

func (v *VideoOptions) WithSource(s VideoSource, include bool) error {
	if !v.LongEnabled() || v.Long.Method != "motion" || s.Frames < 5 {
		return errors.New("a continuação exige vídeo com pelo menos 5 quadros e modo movimento")
	}
	// Cap the imported tail, regardless of the duration of the source.
	n := min(s.Frames, v.Long.Overlap, 56)
	if n < 5 {
		return errors.New("sobreposição inválida")
	}
	v.History = &VideoHistory{ID: s.ID, Frames: s.Frames, Prefix: 5 + 17*((n-5)/17), Include: include}
	return nil
}

// Use the same area and edge budget as Wildgoose's automatic image sizing.
// Never enlarge or letterbox. An already aligned input only needs scaling.
func sourceDimensions(w, h int) (VideoSource, error) {
	var s VideoSource
	if min(w, h) < 64 || max(w, h) > 16384 || int64(w)*int64(h) > 64<<20 {
		return s, errors.New("dimensões do vídeo fora do intervalo suportado")
	}
	s.OriginalWidth, s.OriginalHeight = w, h
	scale := min(1., 1280/float64(max(w, h)), math.Sqrt(921600/float64(w*h)))
	s.Width, s.Height = int(float64(w)*scale+1e-7)/32*32, int(float64(h)*scale+1e-7)/32*32
	if min(s.Width, s.Height) < 64 {
		return s, errors.New("proporção de vídeo incompatível com o MiniMax")
	}
	s.CropWidth, s.CropHeight = w, h
	if w%32 != 0 || h%32 != 0 {
		s.CropWidth = min(w, h*s.Width/s.Height)
		s.CropHeight = min(h, w*s.Height/s.Width)
	} else if scale < 1 {
		// Keep an exact aspect ratio where it fits without an excessive reduction.
		for x := s.Width; x >= 64 && x*5 >= s.Width*4; x -= 32 {
			if x*h%w == 0 && (x*h/w)%32 == 0 && x*h/w >= 64 {
				s.Width, s.Height = x, x*h/w
				break
			}
		}
	}
	return s, nil
}

func videoCommand(ctx context.Context, name string, args ...string) *exec.Cmd {
	c := exec.CommandContext(ctx, name, args...)
	prepareCommand(c)
	return c
}

type mediaProbe struct {
	Streams []struct {
		Type   string `json:"codec_type"`
		Width  int
		Height int
		Side   []struct{ Rotation int } `json:"side_data_list"`
	} `json:"streams"`
	Format struct{ Duration string }
}

func probeSource(ctx context.Context, path string) (VideoSource, float64, error) {
	var data mediaProbe
	c := videoCommand(ctx, "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,webm,avi,flv,mpeg,mpegts,asf", "-show_entries", "format=duration:stream=codec_type,width,height:stream_side_data=rotation", "-of", "json", path)
	b, err := c.Output()
	if err != nil || json.Unmarshal(b, &data) != nil {
		return VideoSource{}, 0, errors.New("não foi possível ler o vídeo com FFprobe")
	}
	w, h := 0, 0
	audio := false
	for _, stream := range data.Streams {
		if stream.Type == "audio" {
			audio = true
		}
		if stream.Type != "video" || w != 0 {
			continue
		}
		w, h = stream.Width, stream.Height
		for _, side := range stream.Side {
			if side.Rotation%180 != 0 {
				w, h = h, w
			}
		}
	}
	duration, _ := strconv.ParseFloat(data.Format.Duration, 64)
	s, err := sourceDimensions(w, h)
	s.Audio = audio
	return s, duration, err
}

// Avoid an unbounded error log for a damaged input stream.
type videoDiagnostics struct{ msg bytes.Buffer }

func (d *videoDiagnostics) Write(b []byte) (int, error) {
	if left := 2048 - d.msg.Len(); left > 0 {
		_, _ = d.msg.Write(b[:min(left, len(b))])
	}
	return len(b), nil
}
func mediaConvert(ctx context.Context, progress func(string), args ...string) error {
	c := videoCommand(ctx, "ffmpeg", append([]string{"-nostdin", "-hide_banner", "-loglevel", "error", "-nostats", "-progress", "pipe:1", "-filter_threads", "2", "-threads", "3"}, args...)...)
	pipe, err := c.StdoutPipe()
	if err != nil {
		return err
	}
	var details videoDiagnostics
	c.Stderr = &details
	if err = c.Start(); err != nil {
		return err
	}
	scan := bufio.NewScanner(pipe)
	for scan.Scan() {
		if progress != nil {
			progress(scan.Text())
		}
	}
	if err = c.Wait(); err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		msg := strings.TrimSpace(details.msg.String())
		if len(msg) > 520 {
			msg = msg[:520]
		}
		return fmt.Errorf("FFmpeg: %w (%s)", err, msg)
	}
	return scan.Err()
}

func PrepareVideoSource(ctx context.Context, input, output string, update func(int)) (VideoSource, error) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		return VideoSource{}, errors.New("FFmpeg não encontrado no WildLlama")
	}
	if _, err := exec.LookPath("ffprobe"); err != nil {
		return VideoSource{}, errors.New("FFprobe não encontrado no WildLlama")
	}
	s, duration, err := probeSource(ctx, input)
	if err != nil {
		return s, err
	}
	filter := fmt.Sprintf("fps=24:start_time=0,crop=%d:%d:exact=1,scale=%d:%d:flags=lanczos,setsar=1,format=yuv420p", s.CropWidth, s.CropHeight, s.Width, s.Height)
	args := []string{"-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,webm,avi,flv,mpeg,mpegts,asf", "-i", input}
	audio := "0:a:0"
	if !s.Audio {
		args = append(args, "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo")
		audio = "1:a:0"
	}
	// Intra VP8 also lets the gallery extract the exact middle frame without
	// decoding the whole clip. Keep the last packet even for fractional seconds.
	args = append(args, "-map", "0:v:0", "-map", audio, "-map_metadata", "-1", "-vf", filter, "-af", "aresample=48000:async=1:first_pts=0,apad", "-shortest",
		"-c:v", "libvpx", "-threads", "4", "-g", "1", "-deadline", "good", "-cpu-used", "4", "-crf", "10", "-b:v", "32M", "-c:a", "libopus", "-b:a", "160k", "-ac", "2", "-ar", "48000", "-f", "webm", output)
	last := 0
	convert, cancel := context.WithCancel(ctx)
	defer cancel()
	guard := monitorImageDisks(convert, cancel, []string{output})
	err = mediaConvert(convert, func(line string) {
		if n, ok := strings.CutPrefix(line, "frame="); ok {
			s.Frames, _ = strconv.Atoi(strings.TrimSpace(n))
			if duration > 0 && update != nil {
				percent := min(99, int(float64(s.Frames)*100/(duration*24)))
				if percent > last {
					last = percent
					update(percent)
				}
			}
		}
	}, args...)
	cancel()
	if diskErr := <-guard; diskErr != nil {
		return s, diskErr
	}
	if err != nil {
		return s, err
	}
	if s.Frames < 5 {
		return s, errors.New("o vídeo precisa de pelo menos 5 quadros a 24 FPS")
	}
	return s, checkWebM(output, s.Frames, s.Width, s.Height, true)
}

// Only a bounded prefix is converted to RGB and planarized inside the VAE.
// Seek to a preceding frame to tolerate container timestamp rounding.
func prepareHistory(ctx context.Context, dir, file string, h *VideoHistory, w, height int) error {
	if h == nil || h.Frames < h.Prefix || h.Prefix < 5 || h.Prefix > 56 || h.Prefix%17 != 5 || file == "" {
		return errors.New("histórico de vídeo inválido")
	}
	if err := CheckDiskSpace(ctx, dir, int64(h.Prefix*w*height*3)+(2<<20)); err != nil {
		return err
	}
	rgb, pcm := filepath.Join(dir, "history.rgb"), filepath.Join(dir, "history.pcm")
	frames := h.Prefix
	samples := ((frames*5 + 1) / 3) * 800
	start := max(0, h.Frames-frames-24)
	offset := h.Frames - start - frames
	// Audio VAE uses the nearest 40 Hz boundary. End at the same sample as
	// the last input frame, rather than dropping the final syllable.
	end := (h.Frames - start) * 32000 / 24
	sound := fmt.Sprintf("aresample=32000:async=1:first_pts=0,apad,atrim=end_sample=%d,areverse,apad,atrim=end_sample=%d,areverse", end, samples)
	if err := mediaConvert(ctx, nil, "-ss", fmt.Sprintf("%.9f", float64(start)/24), "-protocol_whitelist", "file", "-f", "matroska", "-i", file,
		"-map", "0:v:0", "-vf", fmt.Sprintf("fps=24:start_time=0,trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS", offset, offset+frames), "-f", "rawvideo", "-pix_fmt", "rgb24", "-threads", "1", rgb,
		"-map", "0:a:0", "-af", sound, "-ar", "32000", "-ac", "2", "-f", "f32le", pcm); err != nil {
		return err
	}
	for path, n := range map[string]int64{rgb: int64(w) * int64(height) * 3 * int64(frames), pcm: int64(samples) * 8} {
		info, err := os.Stat(path)
		if err != nil || info.Size() != n {
			return errors.New("a referência não forneceu todos os quadros ou amostras de áudio")
		}
	}
	return nil
}

// Both inputs are intra-only VP8. Remove exactly the prefix packets, without
// re-encoding either picture stream or relying on millisecond seek rounding.
// The short equal-gain audio blend occupies the *end* of the original,
// using the decoded history immediately before the new section.
func finishHistory(ctx context.Context, file, generated string, v VideoOptions, w, height int) (string, error) {
	h := v.History
	if err := checkWebM(generated, v.OutputFrames(), w, height, true); err != nil {
		return "", err
	}
	dir := filepath.Dir(generated)
	out := filepath.Join(dir, "continuation.webm")
	args := []string{}
	keep := 0
	if h.Include {
		list := filepath.Join(dir, "join.ffconcat")
		entry := func(p string) string { return "file '" + strings.ReplaceAll(filepath.ToSlash(p), "'", "'\\''") + "'\n" }
		if err := os.WriteFile(list, []byte("ffconcat version 1.0\n"+entry(file)+entry(generated)), 0600); err != nil {
			return "", err
		}
		args = append(args, "-protocol_whitelist", "file", "-f", "concat", "-safe", "0", "-an", "-i", list)
		keep = h.Frames
	} else {
		args = append(args, "-an", "-i", generated)
	}
	// 48 kHz is exactly 2000 samples/frame at 24 fps. Avoid time-base drift.
	fade := 0
	if h.Include {
		fade = 1440
	}
	cut := h.Prefix*2000 - fade
	filter := fmt.Sprintf("[2:a]aresample=48000,apad,atrim=start_sample=%d:end_sample=%d,asetpts=N/SR/TB", cut, v.OutputFrames()*2000)
	if h.Include {
		filter += fmt.Sprintf("[new];[1:a]aresample=48000,apad,atrim=end_sample=%d,asetpts=N/SR/TB[old];[old][new]acrossfade=ns=%d", keep*2000, fade)
	}
	filter += "[sound]"
	bsf := fmt.Sprintf("noise=drop=between(n\\,%d\\,%d),setts=pts=round(N*1000/24):dts=round(N*1000/24):time_base=1/1000", keep, keep+h.Prefix-1)
	args = append(args, "-vn", "-i", file, "-vn", "-i", generated, "-filter_complex", filter, "-map", "0:v:0", "-map", "[sound]", "-map_metadata", "-1", "-c:v", "copy", "-bsf:v", bsf, "-c:a", "libopus", "-b:a", "160k", "-ar", "48000", "-ac", "2", "-f", "webm", out)
	if err := mediaConvert(ctx, nil, args...); err != nil {
		return "", err
	}
	return out, nil
}
