package imagegen

import (
	"fmt"
	"math"
	"strconv"
	"strings"
	"time"
)

// The percentage estimates overall work. It advances on native events, never on a timer.
// The step counter comes from the sampler; segment counters subdivide an evaluation.
type wanProgress struct {
	attentionUsed                                          string
	windowLabel                                            string
	vramShortfall, ramShortfall                            string
	window, windows, windowStep, windowSteps, resumedUnits int
	h3Block, h3Blocks                                      int
	h3Input, h3Inputs                                      int
	h3ExplicitBlocks                                       bool
	motion                                                 bool
	savedStep, resumedStep                                 int
	stage                                                  string
	attempt, high, evaluations, evaluation, stepsDone      int
	tile, tiles, chunk, chunks, segment, segments          int
	samplingSince, decodeSince                             time.Time
	hostWeights                                            bool
}

func (w *wanProgress) restart(cfg float64) {
	*w = wanProgress{attempt: w.attempt + 1, high: w.high, savedStep: w.savedStep, evaluations: 1, tiles: 1}
	if cfg > 1 {
		w.evaluations = 2
	}
}

// MiniMax decodes a separate spatial grid per temporal block, even
// for a single window. The decoder pads the shortest clip to one block.
func (w *wanProgress) startH3(video VideoOptions, status RunnerStatus) {
	w.h3Blocks = max(1, (video.NativeFrames()-video.omittedHistory(status)-5)/17)
	w.motion = video.LongEnabled() && video.Long.Method == "motion"
}

func h3Pair(pair string) (n, total int, ok bool) {
	a, b, ok := strings.Cut(pair, "/")
	if !ok || len(a) < 1 || len(a) > 9 || len(b) < 1 || len(b) > 9 || a[0] < '0' || b[0] < '0' {
		return 0, 0, false
	}
	n, e1 := strconv.Atoi(a)
	total, e2 := strconv.Atoi(b)
	return n, total, e1 == nil && e2 == nil && n > 0 && n <= total
}

func h3WindowStep(event string) (i, count, step, steps int, motion, ok bool) {
	windows, rest, found := strings.Cut(event, " step ")
	if !found {
		return
	}
	pair, mode, found := strings.Cut(rest, " motion ")
	if !found {
		return
	}
	i, count, found = h3Pair(windows)
	if !found || count > 500 {
		return
	}
	step, steps, found = h3Pair(pair)
	if !found {
		return
	}
	mode, _, _ = strings.Cut(mode, " ")
	return i, count, step, steps, mode == "1", mode == "0" || mode == "1"
}

func (w *wanProgress) observe(line string, steps int) (Progress, bool) {
	if w.attempt == 0 {
		w.restart(1)
	}
	if strings.Contains(line, "execution engine cannot make enough memory available on cuda") {
		w.vramShortfall = WanVRAMShortfall(line)
		return Progress{}, false
	}
	if strings.Contains(line, "wan sageattention needs ") || strings.Contains(line, "cuda could not pin ") {
		if reason := wanRAMShortfall(line); reason != "" {
			w.ramShortfall = reason
		}
		return Progress{}, false
	}
	// A progress bar may share a log line with a native progress event.
	// Parse the event's counters, never a stale fraction from the bar.
	event := strings.Index(line, "wildvideo ")
	if event > 0 {
		line = line[event:]
	}
	if strings.HasPrefix(line, "wildvideo attention ") {
		var backend string
		switch {
		case line == "wildvideo attention sage h3":
			backend = MiniMaxAttentionSage
		case strings.HasPrefix(line, "wildvideo attention flash4 dense fp16 h3 "):
			backend = MiniMaxAttentionFlash4
		case strings.HasPrefix(line, "wildvideo attention cudnn dense fp16 h3 "):
			backend = MiniMaxAttentionCuDNN
		case strings.HasPrefix(line, "wildvideo attention flash dense fp16 h3 "), strings.HasPrefix(line, "wildvideo attention fallback flash "):
			backend = MiniMaxAttentionFlash
		}
		if backend != "" {
			if w.attentionUsed != "" && w.attentionUsed != backend {
				backend = "mixed"
			}
			w.attentionUsed = backend
			return Progress{}, false
		}
	}
	switch line {
	case "wildvideo attention sage_fp8":
		w.attentionUsed = WanAttentionSageFP8
		return Progress{}, false
	case "wildvideo attention cute":
		w.attentionUsed = WanAttentionCuTe
		return Progress{}, false
	}
	steps = max(1, steps)
	rawBar := strings.HasPrefix(line, "|") && !(strings.ContainsAny(line, "bB") && byteRatePattern.MatchString(line))
	var n, total int
	window, isWindow := strings.CutPrefix(line, "wildvideo h3 window ")
	if rawBar || event >= 0 && !isWindow {
		n, total = progressCounter(line)
		if n > total {
			return Progress{}, false
		}
	}
	switch {
	case w.h3Blocks > 0 && strings.HasPrefix(line, "wildvideo h3 input "):
		if n < 1 || total > 4 || w.stage == "decode" || w.stage == "resume" {
			return Progress{}, false
		}
		w.stage, w.h3Input, w.h3Inputs = "reference", n, total
		w.tile, w.tiles, w.chunk, w.chunks = 0, 1, 0, 0
	case w.h3Blocks > 0 && strings.HasPrefix(line, "wildvideo h3 history reused"):
		w.h3Input, w.h3Inputs = 1, 1
		w.stage = "reference"
		w.high = max(w.high, 23)
		return Progress{Phase: "encoding", Message: "Quadros de referência recuperados da RAM", VideoPercent: w.high, VideoAttempt: w.attempt, VideoHostWeights: w.hostWeights}, true
	case w.h3Inputs > 0 && strings.HasPrefix(line, "wildvideo h3 history audio"):
		w.stage = "history_audio"
		w.high = max(w.high, 24)
		return Progress{Phase: "encoding", Message: "Codificando o áudio do vídeo de referência",
			VideoPercent: w.high, VideoAttempt: w.attempt, VideoHostWeights: w.hostWeights}, true
	case strings.HasPrefix(line, "wildvideo h3 prompt "):
		if n < 1 || total > 500 || w.stage != "text" {
			return Progress{}, false
		}
		// Native events count unique prompt encodings, not timeline windows.
		w.high = max(w.high, 25+4*(n-1)/total)
		return Progress{Phase: "encoding", Message: fmt.Sprintf("Preparando roteiro · trecho %d/%d", n, total),
			Current: n - 1, Total: total, VideoPercent: w.high, VideoAttempt: w.attempt, VideoHostWeights: w.hostWeights}, true
	case strings.HasPrefix(line, "wildvideo h3 resume decode"):
		w.stage = "resume"
		w.high = max(w.high, 86)
		return Progress{Phase: "preparing", Message: "Geração já concluída · retomando a decodificação do vídeo",
			VideoPercent: w.high, VideoAttempt: w.attempt, VideoHostWeights: w.hostWeights}, true
	case isWindow:
		i, count, j, size, motion, ok := h3WindowStep(window)
		if !ok || size != steps {
			return Progress{}, false
		}
		if w.windows == 0 {
			w.samplingSince = time.Now()
		}
		// Many segment notices can refer to the very same window and
		// denoising step. Keep the label until either counter changes.
		if w.window != i || w.windows != count || w.windowStep != j || w.windowSteps != size {
			w.windowLabel = fmt.Sprintf("Janela %d/%d · passo %d/%d", i, count, j, size)
		}
		w.stage, w.window, w.windows, w.windowStep, w.windowSteps, w.motion = "sample", i, count, j, size, motion
		w.segment, w.segments, w.evaluation = 0, 0, 0
	case n > 0 && strings.Contains(line, "wildvideo saved step ") && (total == steps || w.motion && total == w.windows):
		w.savedStep = max(w.savedStep, n)
		return Progress{}, false
	case n > 0 && (total == steps || w.motion) && strings.Contains(line, "wildvideo resumed step "):
		w.resumedUnits = total
		if w.stage == "resume" && n == total && w.h3Blocks > 0 {
			w.resumedStep = n
			if !w.motion {
				w.stepsDone = n
			}
			return Progress{Phase: "decoding", Message: "Retomando a decodificação do vídeo a partir da RAM",
				Current: n, Total: total, VideoPercent: w.high, VideoAttempt: w.attempt, VideoHostWeights: w.hostWeights}, true
		}
		if w.motion {
			w.resumedStep, w.samplingSince = n, time.Now()
			w.high = max(w.high, 30+56*n/total)
			return Progress{Phase: "sampling", Message: fmt.Sprintf("Retomado · %d/%d janelas já concluídas", n, total), Current: n, Total: total, VideoPercent: w.high, VideoAttempt: w.attempt}, true
		}
		w.stepsDone, w.resumedStep, w.stage, w.samplingSince = n, n, "sample", time.Now()
		w.high = max(w.high, 30+56*n/steps)
		return Progress{Phase: "sampling", Message: fmt.Sprintf("Retomado da RAM · %d/%d passos já concluídos", n, steps), Current: n, Total: steps, VideoPercent: w.high, VideoAttempt: w.attempt}, true
	case strings.Contains(line, "auto-fit: --backend") && strings.Contains(line, "--params-backend") && strings.Contains(line, "=cpu"):
		w.hostWeights = true
		return Progress{Phase: "preparing", Message: "GPU selecionada para o cálculo, com pesos na RAM", VideoPercent: w.high, VideoAttempt: w.attempt, VideoHostWeights: true}, true
	case strings.Contains(line, "wan restored ") && strings.Contains(line, "mib of weights from ram"):
		if w.hostWeights || w.stage != "sample" {
			return Progress{}, false
		}
		w.hostWeights = true
	case strings.Contains(line, "sampling using ") && w.stage == "":
		w.stage = "prepare"
	case strings.Contains(line, "img2vid"):
		w.stage = "vision"
	case strings.Contains(line, "get_clip_vision_output completed"):
		w.stage = "reference"
	case strings.Contains(line, "encode_first_stage completed"), strings.Contains(line, "wildvideo stage text"):
		w.stage = "text"
	case strings.Contains(line, "wildvideo reference reused"):
		w.stage = "text"
		w.high = max(w.high, 25)
		return Progress{Phase: "encoding", Message: "Referência recuperada da tentativa anterior", VideoPercent: w.high, VideoAttempt: w.attempt}, true
	case strings.Contains(line, "wildvideo stage negative"):
		w.stage = "negative"
	case strings.Contains(line, "conditioning disk cache hit"):
		return Progress{Phase: "encoding", Message: "Codificação do prompt recuperada do cache", VideoPercent: w.high, VideoAttempt: w.attempt}, true
	case strings.Contains(line, "generate_video ") && !strings.Contains(line, "completed"):
		// The native dimensions banner is also printed on decode-only recovery.
		if w.stage == "resume" {
			return Progress{}, false
		}
		w.stage, w.samplingSince = "sample", time.Now()
	case w.h3Blocks > 0 && strings.Contains(line, "generating latent video completed"):
		w.stage = "audio"
		w.high = max(w.high, 86)
		return Progress{Phase: "decoding", Message: "Decodificando o áudio do vídeo", VideoPercent: w.high, VideoAttempt: w.attempt}, true
	case w.h3Blocks > 0 && strings.Contains(line, "decoding audio latent completed"):
		w.stage, w.tile, w.tiles, w.h3Block = "decode", 0, 1, 0
		w.chunk, w.chunks = 0, 0
	case strings.Contains(line, "generating latent video completed"):
		w.stage, w.tile, w.tiles, w.chunk, w.chunks = "decode", 0, 1, 0, 0
	case strings.Contains(line, "decode_first_stage completed"), strings.Contains(line, "save result video to"):
		w.stage = "save"
	case total > 0 && strings.Contains(line, "wildvideo segment ") && w.stage == "sample":
		if n == 0 && w.segments > 0 && w.segment == w.segments {
			w.evaluation++
		}
		w.segment, w.segments = n, total
	case w.h3Blocks > 0 && total > 0 && n > 0 && strings.Contains(line, "wildvideo h3 block ") && (w.stage == "decode" || w.stage == "audio"):
		// Spatial tiling can restart when a block needs smaller tiles. Only
		// the decoder knows the temporal block, including during retries.
		// Exclude decoder startup, which includes the VAE upload. Relearn
		// timing when the native decoder restarts with a smaller tile size.
		if n == 1 || n <= w.h3Block || total != w.h3Blocks {
			w.decodeSince = time.Time{}
		}
		if n == 2 {
			w.decodeSince = time.Now()
		}
		w.h3ExplicitBlocks = true
		w.stage, w.h3Block, w.h3Blocks = "decode", n, total
		w.tile, w.tiles, w.chunk, w.chunks = 0, 1, 0, 0
	case total > 0 && strings.Contains(line, "wildvideo tile ") && (w.stage == "reference" || w.stage == "decode" || w.stage == "audio"):
		if w.h3Blocks > 0 && !w.h3ExplicitBlocks && n == 0 && w.stage != "reference" {
			w.stage = "decode"
			w.h3Block = min(w.h3Blocks, w.h3Block+1)
		}
		w.tile, w.tiles, w.chunk, w.chunks = n, total, 0, 0
	case total > 0 && strings.Contains(line, "wildvideo chunk ") && (w.stage == "reference" || w.stage == "decode"):
		w.chunk, w.chunks = n, total
	case rawBar && total > 0 && w.stage == "sample" && w.windows == 0 && total == steps:
		w.stepsDone, w.evaluation, w.segment, w.segments = n, 0, 0, 0
	case rawBar && total > 0 && (w.stage == "reference" || w.stage == "decode"):
		w.tile, w.tiles, w.chunk, w.chunks = n, total, 0, 0
	default:
		return Progress{}, false
	}

	var p Progress
	var local float64
	switch w.stage {
	case "prepare":
		p.Phase, p.Message = "preparing", "Preparando o gerador de vídeo"
	case "vision":
		p.Phase, p.Message, local = "encoding", "Lendo a imagem inicial com CLIP Vision", 2
	case "text", "negative":
		p.Phase, p.Message, local = "encoding", "Codificando o prompt do vídeo", 25
		if w.stage == "negative" {
			p.Message, local = "Codificando o prompt negativo do vídeo", 28
		}
	case "reference", "decode":
		f := float64(w.tile) + float64(w.chunk)/float64(max(1, w.chunks))
		p.Phase, p.Message, local = "encoding", "Codificando a referência com o VAE", 4+21*f/float64(w.tiles)
		if w.stage == "decode" {
			p.Phase, p.Message, local = "decoding", "Convertendo o vídeo em quadros com o VAE", 86+12*f/float64(w.tiles)
		}
		if w.stage == "reference" && w.h3Inputs > 0 {
			fraction := (float64(w.h3Input-1) + f/float64(w.tiles)) / float64(w.h3Inputs)
			local = 4 + 20*fraction
			p.Message = fmt.Sprintf("Codificando o vídeo de referência · bloco temporal %d/%d", w.h3Input, w.h3Inputs)
		}
		if w.stage == "decode" && w.h3Blocks > 0 {
			fraction := (float64(max(0, w.h3Block-1)) + f/float64(w.tiles)) / float64(w.h3Blocks)
			local = 87 + 11*fraction
			if !w.decodeSince.IsZero() {
				elapsed := time.Since(w.decodeSince).Seconds()
				done := float64(w.h3Block-2) + f/float64(w.tiles)
				if remaining := float64(w.h3Blocks-1) - done; done >= 1 && remaining > 0 && elapsed >= 2 {
					p.VideoETASeconds = int(math.Ceil(elapsed / done * remaining))
				}
			}
			p.Message += fmt.Sprintf(" · bloco temporal %d/%d", max(1, w.h3Block), w.h3Blocks)
		}
		// Decoder startup only declares the temporal block. The spatial
		// grid arrives later and may change if the decoder retries.
		if w.tiles > 1 || w.stage == "reference" && w.h3Inputs == 0 || w.stage == "decode" && w.h3Blocks == 0 {
			p.Message += fmt.Sprintf(" · área %d/%d", min(w.tile+1, w.tiles), w.tiles)
		}
		if w.chunks > 1 {
			p.Message += fmt.Sprintf(" · bloco temporal %d/%d", min(w.chunk+1, w.chunks), w.chunks)
		}
	case "sample":
		eval := min(float64(w.evaluations), float64(w.evaluation)+float64(w.segment)/float64(max(1, w.segments)))
		f := min(1., (float64(w.stepsDone)+eval/float64(w.evaluations))/float64(steps))
		p.Phase, p.Current, p.Total = "sampling", w.stepsDone, steps
		if w.windows > 0 {
			completed := (w.windowStep-1)*w.windows + w.window - 1
			if w.motion {
				completed = (w.window-1)*w.windowSteps + w.windowStep - 1
			}
			p.Current, p.Total = completed, w.windowSteps*w.windows
			f = (float64(completed) + eval/float64(w.evaluations)) / float64(p.Total)
			p.Message = w.windowLabel
		} else {
			p.Message = fmt.Sprintf("Difusão · passo %d/%d", min(steps, w.stepsDone+1), steps)
			if w.segments > 0 {
				p.Message += fmt.Sprintf(" · segmentos concluídos %d/%d", w.segment, w.segments)
			}
		}
		local = 30 + 56*f
		resumed := float64(w.resumedStep) / float64(max(1, w.resumedUnits))
		newWork := f - resumed
		// On a late resume the entire remaining clip can be under 5% of
		// the original. Warm up the estimate against unfinished work only.
		threshold := 0.05
		if w.windows > 0 && w.resumedUnits > 0 && w.resumedStep > 0 && p.Total%w.resumedUnits == 0 {
			// Subtract whole steps before dividing. Subtracting fractions
			// near 1 can round the first complete step below the threshold.
			offset := w.resumedStep * (p.Total / w.resumedUnits)
			newWork = (float64(p.Current-offset) + eval/float64(w.evaluations)) / float64(p.Total)
			threshold = max(float64(p.Total-offset)*0.05, 1) / float64(p.Total)
		}
		if elapsed := time.Since(w.samplingSince).Seconds(); newWork >= threshold && elapsed >= 4 {
			p.VideoETASeconds = int(math.Ceil(elapsed / newWork * ((1 - f) + 12./56)))
		}
	case "save":
		p.Phase, p.Message, local = "saving", "Finalizando e gravando o arquivo WebM", 99
	}
	// Replayed steps only catch up to the previous attempt. Crediting them
	// twice makes a failed second step appear close to the end of the clip.
	w.high = max(w.high, min(99, int(local)))
	p.VideoPercent, p.VideoAttempt = w.high, w.attempt
	p.VideoHostWeights = w.hostWeights
	return p, true
}
