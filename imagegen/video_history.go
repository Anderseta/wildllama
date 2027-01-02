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
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/internal/filesnapshot"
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

// An H3 temporal group emits 17 frames and only affects the following
// five. With an imported tail of 5+17n frames none of the first n groups
// contribute a visible pixel. Audio still spans the full timeline.
func (v VideoOptions) omittedHistory(status RunnerStatus) int {
	if h := v.History; h != nil && status.MiniMaxHistoryTrim && status.MiniMaxVideoHistory &&
		v.LongEnabled() && v.Long.Method == "motion" && h.Prefix >= 22 && h.Prefix <= 56 && h.Prefix%17 == 5 {
		return h.Prefix - 5
	}
	return 0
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
		Type        string `json:"codec_type"`
		Codec       string `json:"codec_name"`
		Pixel       string `json:"pix_fmt"`
		SAR         string `json:"sample_aspect_ratio"`
		Rate        string `json:"avg_frame_rate"`
		TimeBase    string `json:"time_base"`
		Start       string `json:"start_time"`
		Duration    string `json:"duration"`
		Disposition struct {
			AttachedPic int `json:"attached_pic"`
		}
		Tags struct {
			Alpha    string `json:"alpha_mode"`
			Duration string `json:"DURATION"`
		}
		Width  int
		Height int
		Side   []struct{ Rotation int } `json:"side_data_list"`
	} `json:"streams"`
	Format struct {
		Duration string
		Start    string `json:"start_time"`
		Kind     string `json:"format_name"`
	}
}

func probeSource(ctx context.Context, path string) (VideoSource, float64, bool, error) {
	var data mediaProbe
	const fields = "format=duration,format_name,start_time:" +
		"stream=codec_type,codec_name,width,height,pix_fmt,sample_aspect_ratio,avg_frame_rate,time_base,start_time,duration:" +
		"stream_disposition=attached_pic:stream_side_data=rotation:stream_tags=alpha_mode,DURATION"
	c := videoCommand(ctx, "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", videoInputFormats, "-show_entries", fields, "-of", "json", path)
	// Only a few fields per stream are requested. Keep unusually large tags
	// from consuming unbounded RAM, and never accept a truncated JSON prefix.
	out := videoDiagnostics{limit: 2 << 20}
	c.Stdout = &out
	err := c.Run()
	if ctx.Err() != nil {
		return VideoSource{}, 0, false, ctx.Err()
	}
	if out.truncated {
		return VideoSource{}, 0, false, errors.New("os metadados do vídeo são grandes demais para a preparação")
	}
	if err != nil || json.Unmarshal(out.msg.Bytes(), &data) != nil {
		return VideoSource{}, 0, false, errors.New("não foi possível ler o vídeo com FFprobe")
	}
	return data.inspectSource(ctx, path)
}

// FFprobe may omit a timestamp or return N/A. ParseFloat also accepts
// non-finite values, which would suppress a valid per-track duration.
func probeSeconds(value string) (float64, bool) {
	n, err := strconv.ParseFloat(value, 64)
	if err != nil || math.IsNaN(n) || math.IsInf(n, 0) {
		return 0, false
	}
	return n, true
}

func (data mediaProbe) inspectSource(ctx context.Context, path string) (VideoSource, float64, bool, error) {
	if err := ctx.Err(); err != nil {
		return VideoSource{}, 0, false, err
	}
	w, h := 0, 0
	duration, _ := probeSeconds(data.Format.Duration)
	start, haveStart := probeSeconds(data.Format.Start)
	var videoSeconds float64
	audio, video, direct := false, false, false
	for i, stream := range data.Streams {
		if stream.Type == "audio" {
			audio = true
		}
		// Match FFmpeg's 0:V:0. A cover image can precede the movie.
		if stream.Type != "video" || stream.Disposition.AttachedPic != 0 || video {
			continue
		}
		video = true
		w, h = stream.Width, stream.Height
		// fps=start_time=0 includes the lead-in when the audio starts first.
		// Packet copy resets video timestamps and cannot add those frames.
		var offset float64
		t, haveVideoStart := probeSeconds(stream.Start)
		if haveVideoStart && haveStart {
			offset = t - start
		}
		videoSeconds, _ = probeSeconds(stream.Duration)
		if end := videoSeconds + offset; videoSeconds > 0 && end > 0 && end <= 86400 {
			duration = end
		} else if data.Format.Kind == "matroska,webm" && stream.Tags.Duration != "" {
			// Matroska often has only a per-track end timestamp. A longer
			// audio track otherwise causes a second mux of every picture.
			// Use the tag only as an estimate, never to approve packet copy.
			if end, err := time.Parse("15:04:05", stream.Tags.Duration); err == nil {
				seconds := float64(end.Hour()*3600+end.Minute()*60+end.Second()) + float64(end.Nanosecond())/1e9 - start
				if seconds > 0 && seconds <= 86400 && (duration <= 0 || seconds < duration) {
					duration = seconds
				}
			}
		}
		// With both starts omitted the packet scan still checks the origin.
		// A one-sided timestamp cannot establish the audio lead-in. Even a
		// sub-frame lead-in can move the end across a rounding boundary.
		knownOrigin := haveVideoStart && haveStart || stream.Start == "" && data.Format.Start == ""
		sameLength := videoSeconds == 0 || math.Round(videoSeconds*24) == math.Round((videoSeconds+offset)*24)
		// The output -map puts video first even when a two-track source
		// declares its audio first. The packet scan checks the actual roles.
		supportedOrder := i == 0 || i == 1 && len(data.Streams) == 2 && data.Streams[0].Type == "audio"
		direct = supportedOrder && knownOrigin && sameLength && math.Abs(offset)*24 < 0.5 && data.Format.Kind == "matroska,webm" && stream.Codec == "vp8" &&
			stream.Pixel == "yuv420p" && stream.SAR == "1:1" && stream.Rate == "24/1" &&
			stream.TimeBase == "1/1000" && stream.Tags.Alpha == "" && len(stream.Side) == 0
		for _, side := range stream.Side {
			if side.Rotation%180 != 0 {
				w, h = h, w
			}
		}
	}
	if !video {
		return VideoSource{}, 0, false, errors.New("o arquivo não contém uma faixa de vídeo")
	}
	duration = max(0, duration)
	s, err := sourceDimensions(w, h)
	s.Audio = audio
	if err != nil || !direct || s.Width != w || s.Height != h || duration > 86400 {
		return s, duration, false, err
	}
	// Average fps alone also matches variable-rate clips. Check the actual
	// millisecond timestamps and every VP8 keyframe before copying packets.
	file, openErr := os.Open(path)
	if openErr != nil {
		return s, duration, false, openErr
	}
	defer file.Close()
	// Matroska's container duration may be missing or include an audio tail.
	// Use the verified picture count for both packet copy and Opus trimming.
	// An explicit, conflicting video duration still needs the fps filter.
	frames, scanErr := inspectVideoWebM(ctx, file, 0, w, h, audio, nil, nil, true)
	direct = scanErr == nil && frames >= 5 && frames <= 86400*24 &&
		(videoSeconds == 0 || math.Round(videoSeconds*24) == float64(frames))
	if direct {
		duration = float64(frames) / 24
	}
	return s, duration, direct, ctx.Err()
}

// Avoid an unbounded error log for a damaged input stream.
type videoDiagnostics struct {
	msg       bytes.Buffer
	limit     int
	truncated bool
}

func (d *videoDiagnostics) Write(b []byte) (int, error) {
	n := min(len(b), d.limit-d.msg.Len())
	d.truncated = d.truncated || n < len(b)
	_, _ = d.msg.Write(b[:n])
	return len(b), nil
}
func mediaConvert(ctx context.Context, progress func(string), args ...string) error {
	flags := []string{"-nostdin", "-hide_banner", "-loglevel", "error", "-nostats", "-filter_threads", "2", "-threads", "3"}
	// History extraction, audio alignment and the final mux have no progress
	// consumer. Leave stdout disconnected instead of creating another pipe.
	if progress != nil {
		flags = append(flags, "-progress", "pipe:1")
	}
	c := videoCommand(ctx, "ffmpeg", append(flags, args...)...)
	details := videoDiagnostics{limit: 2048}
	c.Stderr = &details
	var runErr, scanErr error
	if progress == nil {
		runErr = c.Run()
	} else {
		pipe, err := c.StdoutPipe()
		if err != nil {
			return err
		}
		if err := c.Start(); err != nil {
			return err
		}
		scan := bufio.NewScanner(pipe)
		for scan.Scan() {
			progress(scan.Text())
		}
		// Unblock the writer on a malformed or oversized progress record.
		if scanErr = scan.Err(); scanErr != nil {
			_ = pipe.Close()
		}
		runErr = c.Wait()
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if runErr != nil {
		msg := strings.TrimSpace(details.msg.String())
		if len(msg) > 520 {
			msg = msg[:520]
		}
		return fmt.Errorf("FFmpeg: %w (%s)", runErr, msg)
	}
	return scanErr
}

func PrepareVideoSource(ctx context.Context, input, output string, update func(int)) (VideoSource, error) {
	if err := ctx.Err(); err != nil {
		return VideoSource{}, err
	}
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		return VideoSource{}, errors.New("FFmpeg não encontrado no WildLlama")
	}
	if _, err := exec.LookPath("ffprobe"); err != nil {
		return VideoSource{}, errors.New("FFprobe não encontrado no WildLlama")
	}
	// Some builds of FFmpeg may exit successfully with -n and an existing
	// output. Do not mistakenly accept a previous clip of the same size.
	if _, err := os.Lstat(output); err == nil {
		return VideoSource{}, fmt.Errorf("o destino do vídeo já existe: %w", os.ErrExist)
	} else if !errors.Is(err, os.ErrNotExist) {
		return VideoSource{}, err
	}
	// The probe, conversion and any audio repair open the input separately.
	// Do not publish a mix of two files if the source was replaced.
	source, err := snapshotVideoSource(input)
	if err != nil {
		return VideoSource{}, err
	}
	s, duration, direct, err := probeSource(ctx, input)
	if err != nil {
		return s, err
	}
	if err := source.check(); err != nil {
		return s, err
	}
	// FFmpeg can leave a playable but incomplete file on cancellation or
	// validation failure. Keep both conversion and audio repair private.
	work, err := os.MkdirTemp(filepath.Dir(output), ".prepare-video-*")
	if err != nil {
		return s, err
	}
	defer os.Remove(work)
	staged := filepath.Join(work, "source.webm")
	defer os.Remove(staged)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	var progressErr error
	update = guardImageCallback(update, "video preparation", cancel, &progressErr)
	// Minimal FFmpeg distributions may lack the timestamp filter. Keep the
	// general encoder available if packet copy fails before creating a file.
	last := 0
	var progress func(int)
	if update != nil {
		progress = func(percent int) {
			if percent > last && ctx.Err() == nil {
				last = percent
				update(percent)
			}
		}
	}
	result, err := convertSource(ctx, source, staged, s, duration, direct, progress)
	if err != nil && direct && ctx.Err() == nil {
		var processErr *exec.ExitError
		if errors.As(err, &processErr) {
			if _, statErr := os.Lstat(staged); errors.Is(statErr, os.ErrNotExist) {
				if changed := source.check(); changed != nil {
					return s, changed
				}
				result, err = convertSource(ctx, source, staged, s, duration, false, progress)
			}
		}
	}
	if progressErr != nil {
		return result, progressErr
	}
	if err != nil {
		return result, err
	}
	if err := ctx.Err(); err != nil {
		return result, err
	}
	if err := source.check(); err != nil {
		return result, err
	}
	return result, publishOutput(staged, output)
}

const (
	videoInputFormats = "mov,matroska,webm,avi,flv,mpeg,mpegts,asf"
	copyAt24FPS       = "setts=pts=round(N*1000/24):dts=round(N*1000/24):time_base=1/1000"
)

func preparedAudio(args []string, frames int) []string {
	// -shortest can drop part of the last Opus packet or pad past the
	// picture on very short clips. At 24 fps each frame spans 2000 samples.
	filter := fmt.Sprintf("aresample=48000:async=1:first_pts=0,apad,atrim=end_sample=%d", int64(frames)*2000)
	return append(args, "-af", filter, "-c:a", "libopus", "-b:a", "160k", "-ac", "2", "-ar", "48000")
}

// A missing duration, VFR timestamps or an extra-long audio track may
// invalidate the estimate. In that case only, copy the already encoded
// pictures and regenerate the audio once from the original source.
func alignPreparedAudio(ctx context.Context, input, output string, s VideoSource) error {
	dir := filepath.Dir(output)
	info, err := os.Stat(output)
	if err != nil {
		return err
	}
	if err := CheckDiskSpace(ctx, dir, info.Size()+int64(s.Frames)*1000+(2<<20)); err != nil {
		return err
	}
	work, err := os.MkdirTemp(dir, ".align-video-*")
	if err != nil {
		return err
	}
	defer os.Remove(work)
	frames := filepath.Join(work, "frames.webm")
	if err := os.Rename(output, frames); err != nil {
		return err
	}
	defer os.Remove(frames)
	args := []string{"-n", "-protocol_whitelist", "file", "-f", "matroska", "-i", frames}
	if s.Audio {
		args = append(args, "-vn", "-protocol_whitelist", "file", "-format_whitelist", videoInputFormats, "-i", input)
	} else {
		args = append(args, "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo")
	}
	args = append(args, "-map", "0:v:0", "-map", "1:a:0", "-map_metadata", "-1", "-c:v", "copy", "-bsf:v", copyAt24FPS)
	args = append(preparedAudio(args, s.Frames), "-f", "webm", output)
	return mediaConvert(ctx, nil, args...)
}

// The direct path already knows the frame count. Only a re-encode must
// consume progress records when the caller has no progress listener.
func sourceProgress(s *VideoSource, duration float64, direct bool, progress func(int)) func(string) {
	if direct && (progress == nil || duration <= 0) {
		return nil
	}
	return func(line string) {
		var seconds float64
		if direct {
			us, ok := strings.CutPrefix(line, "out_time_us=")
			if !ok {
				return
			}
			n, err := strconv.ParseInt(strings.TrimSpace(us), 10, 64)
			if err != nil {
				return
			}
			seconds = float64(n) / 1e6
		} else {
			n, ok := strings.CutPrefix(line, "frame=")
			if !ok {
				return
			}
			frames, err := strconv.Atoi(strings.TrimSpace(n))
			if err != nil || frames < 0 {
				return
			}
			s.Frames = frames
			seconds = float64(frames) / 24
		}
		if progress != nil && duration > 0 && seconds > 0 {
			progress(min(99, int(seconds*100/duration)))
		}
	}
}

func convertSource(ctx context.Context, source historySource, output string, s VideoSource, duration float64, direct bool, progress func(int)) (VideoSource, error) {
	args := []string{"-n", "-protocol_whitelist", "file", "-format_whitelist", videoInputFormats, "-i", source.path}
	predicted := 0
	if duration > 0 && duration <= 86400 {
		predicted = int(math.Round(duration * 24))
	}
	audio := "0:a:0"
	if predicted > 0 && !s.Audio {
		args = append(args, "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo")
		audio = "1:a:0"
	}
	args = append(args, "-map", "0:V:0")
	if predicted > 0 {
		args = append(args, "-map", audio)
		args = preparedAudio(args, predicted)
	}
	args = append(args, "-map_metadata", "-1")
	if direct {
		// Packet copy does not report a frame counter. The scan verified
		// both the frame count and cadence, including fractional seconds.
		s.Frames = predicted
		args = append(args, "-c:v", "copy", "-bsf:v", copyAt24FPS)
	} else {
		filter := fmt.Sprintf("fps=24:start_time=0,crop=%d:%d:exact=1,scale=%d:%d:flags=lanczos,setsar=1,format=yuv420p", s.CropWidth, s.CropHeight, s.Width, s.Height)
		args = append(args, "-vf", filter, "-c:v", "libvpx", "-threads:v", "4", "-g", "1", "-deadline", "good", "-cpu-used", "4", "-crf", "10", "-b:v", "32M")
	}
	args = append(args, "-f", "webm", output)
	convert, cancel := context.WithCancel(ctx)
	defer cancel()
	guard := monitorImageDisks(convert, cancel, []string{output})
	err := mediaConvert(convert, sourceProgress(&s, duration, direct, progress), args...)
	if err == nil && s.Frames >= 5 && predicted != s.Frames {
		if s.Audio {
			err = source.check()
		}
		if err == nil {
			err = alignPreparedAudio(convert, source.path, output, s)
		}
	}
	cancel()
	if diskErr := <-guard; diskErr != nil {
		return s, diskErr
	}
	if err != nil {
		return s, err
	}
	if ctx.Err() != nil {
		return s, ctx.Err()
	}
	if s.Frames < 5 {
		return s, errors.New("o vídeo precisa de pelo menos 5 quadros a 24 FPS")
	}
	if err := checkWebMContext(ctx, output, s.Frames, s.Width, s.Height, true); err != nil {
		return s, err
	}
	if progress != nil {
		progress(99)
	}
	return s, nil
}

// A completed motion window commits its input history to both recovery
// slots. A compatible runner validates the saved layout and schedule before
// using those latents. Earlier versions still read the raw files on resume.
func (r Request) resumeHasHistory(status RunnerStatus) bool {
	return r.canResumeHistory(status) && r.VideoCheckpoint.Step() > 0
}

// The same shared slot is visible to retries before Run hands it back to
// the caller. Inspect the publication once for both history and conditioning.
// A completed motion plan counts windows; a context plan counts sampler steps.
type miniMaxResumePlan struct {
	reuseHistory bool
	decodeOnly   bool
}

func (r Request) miniMaxResume(status RunnerStatus, checkpoint wanReference, steps int) miniMaxResumePlan {
	if !r.Video.LongResume() || !status.MiniMaxHistoryResume {
		return miniMaxResumePlan{}
	}
	units := r.Video.CheckpointUnits(steps)
	published := checkpoint.publishedStep(units)
	return miniMaxResumePlan{
		reuseHistory: r.canResumeHistory(status) && (published > 0 || r.VideoCheckpoint.Step() > 0),
		decodeOnly:   units > 0 && published == units,
	}
}

func (r Request) canResumeHistory(status RunnerStatus) bool {
	return r.Video != nil && r.Video.History != nil && status.MiniMaxVideoHistory && status.MiniMaxHistoryResume &&
		r.Video.LongResume() && r.Video.Long.Method == "motion"
}

// Use the same 40 Hz rounding for admission, trimming and output validation.
func (h VideoHistory) audioSamples() int {
	return ((h.Prefix*5 + 1) / 3) * 800
}

func (h VideoHistory) scratchBytes(width, height int) int64 {
	return int64(h.Prefix)*int64(width)*int64(height)*3 + int64(h.audioSamples())*8
}

// The input may be consumed twice, with minutes of inference in between.
// Do not splice a replacement file onto the continuation of a different clip.
type historySource struct {
	path string
	videoFileSnapshot
}

// InspectPreparedVideo captures a file ID before returning it to the queue.
// The optional stamp belongs only in the private sidecar. Filesystems
// without change stamps still get the size, modification time and file ID.
func InspectPreparedVideo(f *os.File, expected os.FileInfo) (os.FileInfo, string, error) {
	s, err := snapshotOpenVideo(f)
	if err != nil {
		return nil, "", err
	}
	if !filesnapshot.Same(expected, s.info) {
		return nil, "", errors.New("o vídeo preparado foi alterado")
	}
	return s.info, s.stamp, nil
}

func (r Request) captureHistorySource(status RunnerStatus) (historySource, error) {
	if r.Video == nil || r.Video.History == nil || (!r.Video.History.Include && r.resumeHasHistory(status)) {
		return historySource{}, nil
	}
	return snapshotVideoSource(r.HistoryFile)
}

func snapshotVideoSource(path string) (historySource, error) {
	// Avoid blocking on a FIFO before the regular-file check.
	if runtime.GOOS != "windows" {
		if info, err := os.Stat(path); err != nil {
			return historySource{}, err
		} else if !info.Mode().IsRegular() {
			return historySource{}, errors.New("vídeo de referência vazio ou inválido")
		}
	}
	f, err := os.Open(path)
	if err != nil {
		return historySource{}, err
	}
	defer f.Close()
	snap, err := snapshotOpenVideo(f)
	if err != nil {
		return historySource{}, err
	}
	if !snap.info.Mode().IsRegular() || snap.info.Size() == 0 {
		return historySource{}, errors.New("vídeo de referência vazio ou inválido")
	}
	return historySource{path, snap}, nil
}

func (s historySource) check() error {
	if s.info == nil {
		return nil
	}
	now, err := snapshotVideoSource(s.path)
	if err != nil {
		return err
	}
	if !s.same(now.videoFileSnapshot) {
		return errors.New("o vídeo de referência foi alterado durante a geração")
	}
	return nil
}

// After the last native attempt the mux only uses the original source and
// generated WebM. Free the decoded tail before writing the joined copy.
// Normal job cleanup retries failures.
func releaseHistoryScratch(jobDir string) {
	for _, name := range []string{"history.rgb", "history.pcm"} {
		_ = os.Remove(filepath.Join(jobDir, name))
	}
}

// Only a bounded prefix is converted to RGB and planarized inside the VAE.
// Seek to a preceding frame to tolerate container timestamp rounding.
func prepareHistory(ctx context.Context, dir, file string, h *VideoHistory, w, height int) error {
	if h == nil || h.Frames < h.Prefix || h.Prefix < 5 || h.Prefix > 56 || h.Prefix%17 != 5 || file == "" {
		return errors.New("histórico de vídeo inválido")
	}
	if err := CheckDiskSpace(ctx, dir, h.scratchBytes(w, height)+(2<<20)); err != nil {
		return err
	}
	rgb, pcm := filepath.Join(dir, "history.rgb"), filepath.Join(dir, "history.pcm")
	frames := h.Prefix
	samples := h.audioSamples()
	start := max(0, h.Frames-frames-24)
	offset := h.Frames - start - frames
	// Audio VAE uses the nearest 40 Hz boundary. End at the same sample as
	// the last input frame, rather than dropping the final syllable.
	end := (h.Frames - start) * 32000 / 24
	const resample = "aresample=32000:async=1:first_pts=0,apad,"
	// Usually the tail is a simple sample interval. A very short source
	// can need leading silence when rounded to the nearest 40 Hz boundary.
	sound := fmt.Sprintf("%satrim=start_sample=%d:end_sample=%d", resample, end-samples, end)
	if samples > end {
		sound = fmt.Sprintf("%satrim=end_sample=%d,areverse,apad,atrim=end_sample=%d,areverse", resample, end, samples)
	}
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

// The concat demuxer resolves relative names against the list's directory,
// while the audio inputs are relative to the caller's working directory.
// Use absolute names in the list so both reads select the same files.
func historyConcatList(file, generated string) ([]byte, error) {
	var list strings.Builder
	list.WriteString("ffconcat version 1.0\n")
	for _, path := range []string{file, generated} {
		abs, err := filepath.Abs(path)
		if err != nil {
			return nil, err
		}
		if path == "" || strings.ContainsAny(abs, "\x00\r\n") {
			return nil, errors.New("caminho inválido na montagem do vídeo")
		}
		list.WriteString("file '")
		list.WriteString(strings.ReplaceAll(filepath.ToSlash(abs), "'", "'\\''"))
		list.WriteString("'\n")
	}
	return []byte(list.String()), nil
}

// Both inputs are intra-only VP8. Remove exactly the prefix packets, without
// re-encoding either picture stream or relying on millisecond seek rounding.
// The short equal-gain audio blend occupies the *end* of the original,
// using the decoded history immediately before the new section.
func (c *webMCheck) finishHistory(ctx context.Context, file, generated string, v VideoOptions, w, height, omitted int, silent bool) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	h := v.History
	if h == nil || (omitted != 0 && (omitted != h.Prefix-5 || omitted < 17 || omitted > 51 || omitted%17 != 0)) {
		return "", errors.New("sobreposição de vídeo inconsistente")
	}
	if err := c.validate(ctx, v.nativeVideoOutput(generated, w, height, omitted, true)); err != nil {
		return "", err
	}
	dir := filepath.Dir(generated)
	out := filepath.Join(dir, "continuation.webm")
	args := []string{}
	keep := 0
	if h.Include {
		list := filepath.Join(dir, "join.ffconcat")
		data, err := historyConcatList(file, generated)
		if err != nil {
			return "", err
		}
		if err := os.WriteFile(list, data, 0600); err != nil {
			return "", err
		}
		defer os.Remove(list)
		args = append(args, "-protocol_whitelist", "file", "-f", "concat", "-safe", "0", "-an", "-i", list)
		keep = h.Frames
	} else {
		// The generated stream already contains the overlap. With the source
		// excluded, one input provides both tracks, including its audio.
		args = append(args, "-i", generated)
	}
	args = appendHistorySound(args, file, generated, keep, h.Prefix, v.OutputFrames(), silent)
	bsf := fmt.Sprintf("noise=drop=between(n\\,%d\\,%d),%s", keep, keep+h.Prefix-omitted-1, copyAt24FPS)
	args = append(args, "-map", "0:v:0", "-map", "[sound]", "-map_metadata", "-1", "-c:v", "copy", "-bsf:v", bsf, "-c:a", "libopus", "-b:a", "160k", "-ar", "48000", "-ac", "2", "-f", "webm", out)
	if err := mediaConvert(ctx, nil, args...); err != nil {
		return "", err
	}
	return out, nil
}

// 48 kHz is exactly 2000 samples/frame at 24 fps. The native soundtrack
// includes all prefix frames even when the decoder drops their RGB packets.
func appendHistorySound(args []string, file, generated string, keep, prefix, frames int, silent bool) []string {
	fade := 0
	stream := 0
	old := "[1:a]aresample=48000,apad"
	if keep > 0 {
		fade = 1440
		stream = 1
		if silent {
			// The importer generated the silence. Recreate it rather than
			// demux the entire prepared clip again for its empty soundtrack.
			old = "anullsrc=r=48000:cl=stereo,aformat=sample_fmts=fltp"
		} else {
			args = append(args, "-vn", "-i", file)
			stream++
		}
		args = append(args, "-vn", "-i", generated)
	}
	cut := prefix*2000 - fade
	filter := fmt.Sprintf("[%d:a]aresample=48000,apad,atrim=start_sample=%d:end_sample=%d,asetpts=N/SR/TB", stream, cut, frames*2000)
	if keep > 0 {
		filter += fmt.Sprintf("[new];%s,atrim=end_sample=%d,asetpts=N/SR/TB[old];[old][new]acrossfade=ns=%d", old, int64(keep)*2000, fade)
	}
	return append(args, "-filter_complex_threads", "2", "-filter_complex", filter+"[sound]")
}
