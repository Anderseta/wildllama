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
	window, windows, windowStep, windowSteps, sampleOffset int
	h3Block, h3Blocks                                      int
	decodeStartBlock, previousGrid                         int
	lastArea                                               videoArea
	areaLabel                                              string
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
	if video.LongEnabled() {
		w.windows, w.motion = video.Windows(), video.Long.Method == "motion"
	}
}

type videoArea struct {
	decode                                    bool
	block, blocks, tile, tiles, chunk, chunks int
}

// Native tile notices and progress bars often describe the same area.
// Cache just the displayed counters, never the timing or work fraction.
func (w *wanProgress) videoAreaLabel() string {
	a := videoArea{decode: w.stage == "decode", block: w.h3Input, blocks: w.h3Inputs,
		tile: min(w.tile+1, w.tiles), tiles: w.tiles, chunk: min(w.chunk+1, w.chunks), chunks: w.chunks}
	if a.decode {
		a.block, a.blocks = max(1, w.h3Block), w.h3Blocks
	}
	if a == w.lastArea && w.areaLabel != "" {
		return w.areaLabel
	}
	var b strings.Builder
	b.Grow(112)
	switch {
	case a.decode:
		b.WriteString("Convertendo o vídeo em quadros com o VAE")
	case a.blocks > 0:
		b.WriteString("Codificando o vídeo de referência")
	default:
		b.WriteString("Codificando a referência com o VAE")
	}
	if a.blocks > 0 {
		fmt.Fprintf(&b, " · bloco temporal %d/%d", a.block, a.blocks)
	}
	if a.tiles > 1 || a.blocks == 0 {
		fmt.Fprintf(&b, " · área %d/%d", a.tile, a.tiles)
	}
	if a.chunks > 1 {
		fmt.Fprintf(&b, " · bloco temporal %d/%d", a.chunk, a.chunks)
	}
	w.lastArea, w.areaLabel = a, b.String()
	return w.areaLabel
}

func videoPair(pair string) (n, total int, ok bool) {
	a, b, ok := strings.Cut(pair, "/")
	if !ok || len(a) < 1 || len(a) > 9 || len(b) < 1 || len(b) > 9 || a[0] < '0' || b[0] < '0' {
		return 0, 0, false
	}
	n, e1 := strconv.Atoi(a)
	total, e2 := strconv.Atoi(b)
	return n, total, e1 == nil && e2 == nil && total > 0 && n <= total
}

// Match the entire name before the first fraction. A malformed native
// counter must not be replaced by an unrelated fraction in a log suffix.
func nativeVideoCounter(message string) (string, int, int) {
	slash := strings.IndexByte(message, '/')
	if slash < 0 {
		return "", 0, 0
	}
	space := strings.LastIndexByte(message[:slash], ' ')
	if space < 0 {
		return "", 0, 0
	}
	pair, _, _ := strings.Cut(message[space+1:], " ")
	n, total, ok := videoPair(pair)
	if !ok {
		return "", 0, 0
	}
	return message[:space], n, total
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
	i, count, found = videoPair(windows)
	if !found || i == 0 || count > 500 {
		return
	}
	step, steps, found = videoPair(pair)
	if !found || step == 0 {
		return
	}
	mode, _, _ = strings.Cut(mode, " ")
	return i, count, step, steps, mode == "1", mode == "0" || mode == "1"
}

func (w *wanProgress) pastSampling() bool {
	return w.stage == "audio" || w.stage == "decode" || w.stage == "save"
}

// Context visits every window per step. Motion finishes all steps in a
// window first. Only restart can begin a new pass over completed work.
func (w *wanProgress) advanceWindow(event string, steps int) bool {
	i, count, j, size, motion, ok := h3WindowStep(event)
	if !ok || size != steps || w.stage == "resume" || w.pastSampling() {
		return false
	}
	if w.windows > 0 && (count != w.windows || motion != w.motion) {
		return false
	}
	unit, within, width := j, i, count
	if motion {
		unit, within, width = i, j, size
	}
	completed := (unit-1)*width + within - 1
	if unit <= w.resumedStep || w.window > 0 && completed <= w.stepsDone {
		return false
	}
	if w.window == 0 {
		// Even when the resume notice or first few windows were lost,
		// the clock only measures work following this first observation.
		w.samplingSince, w.sampleOffset = time.Now(), completed
	}
	w.stage, w.stepsDone = "sample", completed
	w.window, w.windows, w.windowStep, w.windowSteps, w.motion = i, count, j, size, motion
	w.windowLabel = fmt.Sprintf("Janela %d/%d · passo %d/%d", i, count, j, size)
	w.segment, w.segments, w.evaluation = 0, 0, 0
	return true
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
	var counter string
	window, isWindow := strings.CutPrefix(line, "wildvideo h3 window ")
	if rawBar {
		n, total = progressCounter(line)
		if n > total {
			return Progress{}, false
		}
	} else if event >= 0 && !isWindow {
		counter, n, total = nativeVideoCounter(line[len("wildvideo "):])
	}
	// The dimensions banner or a restored checkpoint ends input preparation.
	// Delayed encoder logs must not take over sampling or decode on this attempt.
	preparing := w.stage != "sample" && w.stage != "resume" && !w.pastSampling()
	switch {
	case counter == "segment" && w.stage == "sample" && (w.windows == 0 || w.window > 0):
		if n == 0 && w.segments > 0 && w.segment == w.segments {
			w.evaluation++
		}
		w.segment, w.segments = n, total
	case counter == "tile" && (w.stage == "reference" || w.stage == "decode" || w.stage == "audio"):
		w.previousGrid = 0
		// Older decoders start a grid with tile zero. If that notice or
		// the audio handoff was lost, the first tile still belongs to block 1.
		if w.h3Blocks > 0 && !w.h3ExplicitBlocks && w.stage != "reference" && (w.h3Block == 0 || n == 0) {
			w.stage = "decode"
			w.h3Block = min(w.h3Blocks, w.h3Block+1)
		}
		w.tile, w.tiles, w.chunk, w.chunks = n, total, 0, 0
	case counter == "chunk" && (w.stage == "reference" || w.stage == "decode"):
		w.chunk, w.chunks = n, total
	case counter == "h3 input" && w.h3Blocks > 0:
		if n < 1 || total > 4 || !preparing {
			return Progress{}, false
		}
		w.stage, w.h3Input, w.h3Inputs = "reference", n, total
		w.tile, w.tiles, w.chunk, w.chunks = 0, 1, 0, 0
	case w.h3Blocks > 0 && strings.HasPrefix(line, "wildvideo h3 history reused"):
		if !preparing {
			return Progress{}, false
		}
		w.h3Input, w.h3Inputs = 1, 1
		w.stage = "reference"
		w.high = max(w.high, 23)
		return Progress{Phase: "encoding", Message: "Quadros de referência recuperados da RAM", VideoPercent: w.high, VideoAttempt: w.attempt, VideoHostWeights: w.hostWeights}, true
	case w.h3Inputs > 0 && strings.HasPrefix(line, "wildvideo h3 history audio"):
		if !preparing {
			return Progress{}, false
		}
		w.stage = "history_audio"
		w.high = max(w.high, 24)
		return Progress{Phase: "encoding", Message: "Codificando o áudio do vídeo de referência",
			VideoPercent: w.high, VideoAttempt: w.attempt, VideoHostWeights: w.hostWeights}, true
	case counter == "h3 prompt":
		if n < 1 || total > 500 || w.stage != "text" {
			return Progress{}, false
		}
		// Native events count unique prompt encodings, not timeline windows.
		w.high = max(w.high, 25+4*(n-1)/total)
		return Progress{Phase: "encoding", Message: fmt.Sprintf("Preparando roteiro · trecho %d/%d", n, total),
			Current: n - 1, Total: total, VideoPercent: w.high, VideoAttempt: w.attempt, VideoHostWeights: w.hostWeights}, true
	case strings.HasPrefix(line, "wildvideo h3 resume decode"):
		if w.window > 0 || w.stepsDone > 0 || w.resumedStep > 0 || w.pastSampling() {
			return Progress{}, false
		}
		w.stage = "resume"
		w.high = max(w.high, 86)
		return Progress{Phase: "preparing", Message: "Geração já concluída · retomando a decodificação do vídeo",
			VideoPercent: w.high, VideoAttempt: w.attempt, VideoHostWeights: w.hostWeights}, true
	case isWindow:
		if !w.advanceWindow(window, steps) {
			return Progress{}, false
		}
	case counter == "saved step" || counter == "resumed step":
		units := steps
		if w.motion {
			units = w.windows
			if units == 0 && total <= 500 && counter == "resumed step" {
				units = total
			}
		}
		if n == 0 || total != units {
			return Progress{}, false
		}
		if counter == "saved step" {
			w.savedStep = max(w.savedStep, n)
			return Progress{}, false
		}
		if w.window > 0 || w.stepsDone > 0 || w.resumedStep > 0 || w.pastSampling() {
			return Progress{}, false
		}
		if w.stage == "resume" && n != total {
			return Progress{}, false
		}
		w.resumedStep = n
		// A successful full restore also confirms decode-only recovery
		// when the earlier H3 preflight notice was lost.
		if w.h3Blocks > 0 && n == total {
			w.stage, w.samplingSince = "resume", time.Time{}
			w.high = max(w.high, 86)
			if !w.motion {
				w.stepsDone = n
			}
			return Progress{Phase: "decoding", Message: "Retomando a decodificação do vídeo a partir da RAM",
				Current: n, Total: total, VideoPercent: w.high, VideoAttempt: w.attempt, VideoHostWeights: w.hostWeights}, true
		}
		if w.motion {
			w.windows, w.stage = total, "sample"
			w.high = max(w.high, 30+56*n/total)
			return Progress{Phase: "sampling", Message: fmt.Sprintf("Retomado · %d/%d janelas já concluídas", n, total), Current: n, Total: total, VideoPercent: w.high, VideoAttempt: w.attempt}, true
		}
		w.stepsDone, w.sampleOffset = n, n
		w.stage, w.samplingSince = "sample", time.Now()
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
	case preparing && strings.Contains(line, "img2vid"):
		w.stage = "vision"
	case preparing && strings.Contains(line, "get_clip_vision_output completed"):
		w.stage = "reference"
	case preparing && (strings.Contains(line, "encode_first_stage completed") || strings.Contains(line, "wildvideo stage text")):
		w.stage = "text"
	case preparing && strings.Contains(line, "wildvideo reference reused"):
		w.stage = "text"
		w.high = max(w.high, 25)
		return Progress{Phase: "encoding", Message: "Referência recuperada da tentativa anterior", VideoPercent: w.high, VideoAttempt: w.attempt}, true
	case preparing && strings.Contains(line, "wildvideo stage negative"):
		w.stage = "negative"
	case preparing && strings.Contains(line, "conditioning disk cache hit"):
		return Progress{Phase: "encoding", Message: "Codificação do prompt recuperada do cache", VideoPercent: w.high, VideoAttempt: w.attempt}, true
	case preparing && strings.Contains(line, "generate_video ") && !strings.Contains(line, "completed"):
		w.stage, w.samplingSince = "sample", time.Now()
	case w.h3Blocks > 0 && strings.Contains(line, "generating latent video completed"):
		if w.pastSampling() {
			return Progress{}, false
		}
		w.stage = "audio"
		w.high = max(w.high, 86)
		return Progress{Phase: "decoding", Message: "Decodificando o áudio do vídeo", VideoPercent: w.high, VideoAttempt: w.attempt}, true
	case w.h3Blocks > 0 && strings.Contains(line, "decoding audio latent completed"):
		if w.stage == "decode" || w.stage == "save" {
			return Progress{}, false
		}
		w.stage, w.tile, w.tiles, w.h3Block = "decode", 0, 1, 0
		w.chunk, w.chunks = 0, 0
		w.decodeSince, w.previousGrid, w.h3ExplicitBlocks = time.Time{}, 0, false
	case strings.Contains(line, "generating latent video completed"):
		w.stage, w.tile, w.tiles, w.chunk, w.chunks = "decode", 0, 1, 0, 0
	case strings.Contains(line, "decode_first_stage completed"), strings.Contains(line, "save result video to"):
		w.stage = "save"
	case counter == "h3 block" && w.h3Blocks > 0 && n > 0:
		// The packed video decoder alone emits H3 block counters. If
		// both audio handoff lines were lost, require the expected grid.
		handoff := total == w.h3Blocks && (w.stage == "sample" || w.stage == "resume")
		if w.stage != "decode" && w.stage != "audio" && !handoff {
			return Progress{}, false
		}
		// Chained spatial readback announces the next block before it
		// prints the final bar for the previous grid (native patch 0131).
		w.previousGrid = 0
		if w.h3Block > 0 && n == w.h3Block+1 && w.tiles > 1 && w.tile+1 == w.tiles {
			w.previousGrid = w.tiles
		}
		// Exclude the initial VAE upload and relearn the timing when
		// the decoder retries a block with a smaller spatial grid.
		if n == 1 {
			w.decodeSince = time.Time{}
		} else if w.decodeSince.IsZero() || n <= w.h3Block || total != w.h3Blocks {
			w.decodeSince, w.decodeStartBlock = time.Now(), n
		}
		w.h3ExplicitBlocks = true
		w.stage, w.h3Block, w.h3Blocks = "decode", n, total
		w.tile, w.tiles, w.chunk, w.chunks = 0, 1, 0, 0
	case rawBar && w.stage == "sample" && w.windows == 0 && total == steps:
		// A repeated bar can arrive after the next evaluation has begun.
		if n <= w.stepsDone {
			return Progress{}, false
		}
		w.stepsDone, w.evaluation, w.segment, w.segments = n, 0, 0, 0
	case rawBar && total > 0 && (w.stage == "reference" || w.stage == "decode"):
		previous := w.previousGrid
		w.previousGrid = 0
		if n == total && total == previous {
			return Progress{}, false
		}
		if w.stage == "decode" && w.h3Blocks > 0 && w.h3Block == 0 && n > 0 {
			w.h3Block = 1
		}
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
		p.Phase, local = "encoding", 4+21*f/float64(w.tiles)
		if w.stage == "decode" {
			p.Phase, local = "decoding", 86+12*f/float64(w.tiles)
		}
		if w.stage == "reference" && w.h3Inputs > 0 {
			fraction := (float64(w.h3Input-1) + f/float64(w.tiles)) / float64(w.h3Inputs)
			local = 4 + 20*fraction
		}
		if w.stage == "decode" && w.h3Blocks > 0 {
			fraction := (float64(max(0, w.h3Block-1)) + f/float64(w.tiles)) / float64(w.h3Blocks)
			local = 87 + 11*fraction
			if !w.decodeSince.IsZero() {
				elapsed := time.Since(w.decodeSince).Seconds()
				done := float64(w.h3Block-w.decodeStartBlock) + f/float64(w.tiles)
				if remaining := float64(w.h3Blocks-w.decodeStartBlock+1) - done; done >= 1 && remaining > 0 && elapsed >= 2 {
					p.VideoETASeconds = int(math.Ceil(elapsed / done * remaining))
				}
			}
		}
		p.Message = w.videoAreaLabel()
	case "sample":
		if steps <= 0 {
			return Progress{}, false
		}
		eval := min(float64(w.evaluations), float64(w.evaluation)+float64(w.segment)/float64(max(1, w.segments)))
		p.Phase, p.Current, p.Total = "sampling", w.stepsDone, steps
		if w.window > 0 {
			p.Total, p.Message = w.windowSteps*w.windows, w.windowLabel
		} else {
			p.Message = fmt.Sprintf("Difusão · passo %d/%d", min(steps, w.stepsDone+1), steps)
			if w.segments > 0 {
				p.Message += fmt.Sprintf(" · segmentos concluídos %d/%d", w.segment, w.segments)
			}
		}
		done := min(float64(p.Total), float64(p.Current)+eval/float64(w.evaluations))
		local = 30 + 56*done/float64(p.Total)
		// Keep work in whole step units until the final division. On late
		// resumes warm up against only the remaining part of the timeline.
		measured := done - float64(w.sampleOffset)
		threshold := float64(p.Total) * 0.05
		if w.window > 0 && w.sampleOffset > 0 {
			threshold = max(float64(p.Total-w.sampleOffset)*0.05, 1)
		}
		if measured >= threshold {
			if elapsed := time.Since(w.samplingSince).Seconds(); elapsed >= 4 {
				remaining := float64(p.Total) - done + float64(p.Total)*12/56
				p.VideoETASeconds = int(math.Ceil(elapsed / measured * remaining))
			}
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
