package imagegen

import (
	"errors"
	"fmt"
	"strings"
)

const (
	miniMaxStoryBytes        = 16 << 10
	miniMaxWindowPromptBytes = 256 << 10
)

// The original short-clip frame count stays intact when the user switches modes.
type LongVideoOptions struct {
	Enabled       bool   `json:"enabled"`
	Seconds       int    `json:"seconds"`
	WindowCount   int    `json:"window_count,omitempty"`
	Window        int    `json:"window_frames"`
	Overlap       int    `json:"overlap_frames"`
	Method        string `json:"method"`
	KeepReference bool   `json:"keep_reference"`
	Resume        bool   `json:"resume"`
}

func (v *VideoOptions) LongEnabled() bool { return v != nil && v.Long != nil && v.Long.Enabled }
func (v VideoOptions) OutputFrames() int {
	if v.LongEnabled() {
		// A full first window already includes the imported tail. Subsequent
		// windows contribute one stride each, on the native 5+17n grid.
		if o := v.Long; o.WindowCount > 0 {
			return o.Window + (o.WindowCount-1)*(o.Window-o.Overlap)
		}
		if v.History != nil {
			return v.Long.Seconds*24 + v.History.Prefix
		}
		return v.Long.Seconds * 24
	}
	return v.Frames
}

func (v VideoOptions) NativeFrames() int {
	if !v.LongEnabled() {
		return v.Frames
	}
	return 5 + 17*((v.OutputFrames()-5+16)/17)
}

func (v VideoOptions) Windows() int {
	if !v.LongEnabled() || v.Long.Window <= v.Long.Overlap {
		return 1
	}
	remaining := v.NativeFrames() - v.Long.Window
	if remaining <= 0 {
		return 1
	}
	stride := v.Long.Window - v.Long.Overlap
	return 1 + (remaining+stride-1)/stride
}

func (v *VideoOptions) CheckpointUnits(steps int) int {
	if v.LongEnabled() && v.Long.Method == "motion" {
		return v.Windows()
	}
	return steps
}

func (v VideoOptions) LongLatentBytes(width, height int) int64 {
	frames := v.NativeFrames()
	volume := int64(width/16) * int64(height/16) * int64(2+5*((frames-5)/17))
	if volume <= 0 {
		return 0
	}
	audio := int64((frames*5+1)/3) * 64
	return 4 * volume * (24 + (audio+volume-1)/volume)
}

// The two recovery slots belong to the parent process. Do not forget to
// charge them to the same host cap as the renderer.
func (v VideoOptions) RecoveryBytes(width, height int) int64 {
	if !v.LongResume() {
		return 0
	}
	return 16 + 2*v.LongLatentBytes(width, height)
}

func (v VideoOptions) WindowsSpec() string {
	how := 0
	if v.Long.Method == "motion" {
		how = 1
	}
	if v.History != nil {
		window := min(v.NativeFrames(), v.Long.Window)
		return fmt.Sprintf("%d,%d,%d,%d,%d", v.OutputFrames(), window, min(window-17, v.Long.Overlap), how, v.History.Prefix)
	}
	return fmt.Sprintf("%d,%d,%d,%d", v.OutputFrames(), v.Long.Window, v.Long.Overlap, how)
}

// H3 reads the legacy story one line at a time. A single final line ending
// terminates the last chapter. Keep the caller's text intact for retries,
// and leave newlines inside individual window prompts untouched.
func (v VideoOptions) storyText() string {
	return strings.TrimSuffix(strings.ReplaceAll(v.Story, "\r\n", "\n"), "\n")
}

func (v VideoOptions) validateTimeline(p Profile) error {
	if h := v.History; h != nil && (!v.LongEnabled() || v.Long.Method != "motion" || v.Long.Window <= h.Prefix || h.Prefix < 5 || h.Prefix > 56 || h.Prefix%17 != 5 || h.Frames < h.Prefix || h.ID == "") {
		return errors.New("sobreposição de vídeo inválida")
	}
	if !v.LongEnabled() {
		if v.Story != "" || v.WindowPrompts != nil {
			return errors.New("o roteiro por janelas requer vídeo longo")
		}
		return nil
	}
	o := v.Long
	if !p.IsMiniMaxVideo() || v.FPS != 24 {
		return errors.New("vídeo longo requer MiniMax H3 a 24 FPS")
	}
	if o.Method != "context" && o.Method != "motion" {
		return errors.New("método de continuidade desconhecido")
	}
	if o.Window < 39 || o.Window > 362 || o.Window%17 != 5 || o.Overlap < 5 || o.Overlap >= o.Window || o.Overlap%17 != 5 {
		return errors.New("use janelas de 39 a 362 quadros e sobreposição menor que a janela, em incrementos de 17 a partir de 5")
	}
	if o.WindowCount != 0 {
		prefix := 0
		if v.History != nil {
			prefix = v.History.Prefix
		}
		// Bound the untrusted count before multiplying by the stride.
		maxWindows := 1 + (300*24+prefix-o.Window)/(o.Window-o.Overlap)
		if o.Seconds != 0 || o.WindowCount < 1 || o.WindowCount > maxWindows || v.OutputFrames()-prefix < 24 {
			return errors.New("escolha apenas a quantidade de janelas, com duração gerada de 1 a 300 segundos")
		}
	} else if o.Seconds < 1 || o.Seconds > 300 {
		return errors.New("use uma duração de 1 a 300 segundos")
	}
	if v.History == nil && v.OutputFrames() <= o.Window {
		return errors.New("a duração deve ultrapassar uma janela. Reduza a janela ou use Vídeo normal")
	}
	if v.WindowPrompts != nil {
		if v.Story != "" {
			return errors.New("escolha somente um formato de roteiro")
		}
		if count := v.Windows(); len(v.WindowPrompts) != count {
			return fmt.Errorf("preencha as %d janelas do roteiro ou desative o roteiro", count)
		}
		bytes := 0
		for i, text := range v.WindowPrompts {
			if len(text) > miniMaxWindowPromptBytes-bytes {
				return fmt.Errorf("o roteiro ultrapassa 256 KiB na janela %d", i+1)
			}
			if strings.TrimSpace(text) == "" || strings.ContainsRune(text, '\x00') {
				return fmt.Errorf("preencha o roteiro da janela %d com texto válido", i+1)
			}
			bytes += len(text)
		}
	}
	if v.Story != "" {
		if len(v.Story) > miniMaxStoryBytes {
			return errors.New("o roteiro ultrapassa 16 KiB")
		}
		limit, chapter := min(32, v.Windows()), 0
		for line := range strings.SplitSeq(v.storyText(), "\n") {
			chapter++
			if chapter > limit {
				return fmt.Errorf("o roteiro excede o limite de etapas deste vídeo (%d)", limit)
			}
			if strings.TrimSpace(line) == "" || strings.ContainsAny(line, "\x00\r") {
				return fmt.Errorf("preencha a etapa %d do roteiro com texto válido", chapter)
			}
		}
	}
	if p.Width > 0 && p.Height > 0 {
		latent := v.LongLatentBytes(p.Width, p.Height)
		if latent <= 0 || latent/4 > 1<<32-1 {
			return errors.New("o vídeo ultrapassa o limite de latentes. Reduza a duração ou a resolução")
		}
		if o.Resume && latent > 128<<20 {
			return errors.New("a retomada comporta até 128 MiB por estado. Desmarque a retomada ou diminua a duração")
		}
	}
	return nil
}

func (v *VideoOptions) LongResume() bool { return v.LongEnabled() && v.Long.Resume }

func (s RunnerStatus) prepareLongRecovery(p Profile, r Request) (wanReference, wanReference, error) {
	var empty wanReference
	bytes := r.Video.RecoveryBytes(p.Width, p.Height)
	if p.Sampler != "euler" || bytes <= 16 || bytes > 16+2*(128<<20) {
		return empty, empty, errors.New("a retomada de vídeo longo exige Euler e estado de até 128 MiB")
	}
	if s.CheckFrameMemory(*r.Video, p, 0) != nil {
		return empty, empty, errors.New("o limite de RAM não comporta o vídeo e a retomada")
	}
	if r.VideoCheckpoint.Step() > 0 {
		if r.VideoCheckpoint.size != bytes || r.VideoCheckpoint.memory.size != bytes {
			return empty, empty, errors.New("o vídeo salvo não corresponde ao tamanho solicitado")
		}
		return empty, r.VideoCheckpoint.memory, nil
	}
	mem := newWanReference(bytes)
	if mem.close == nil {
		return empty, empty, errors.New("sem memória para habilitar a retomada do vídeo longo")
	}
	return empty, mem, nil
}
