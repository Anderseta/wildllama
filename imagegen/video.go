package imagegen

import (
	"bufio"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"math/bits"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"

	"github.com/ollama/ollama/internal/filesnapshot"
)

const WanRapidI2V = "wan-rapid-v10-i2v"
const WanRapidT2V = "wan-rapid-v10-t2v"

const MiniMaxVideoPackageID = "minimax-h3-triprism-w4a8"
const MiniMaxTinyPackageID = "minimax-h3-tiny17b-w4a8"
const MiniMaxVideoI2V = MiniMaxVideoPackageID + "-i2v"
const MiniMaxVideoT2V = MiniMaxVideoPackageID + "-t2v"
const MiniMaxTinyI2V = MiniMaxTinyPackageID + "-i2v"
const MiniMaxTinyT2V = MiniMaxTinyPackageID + "-t2v"

func IsMiniMaxVideoRecipe(recipe string) bool {
	return recipe == MiniMaxVideoPackageID || recipe == MiniMaxTinyPackageID
}

func (p Profile) MiniMaxVideoRecipe() string {
	switch p.ModelID {
	case MiniMaxVideoI2V, MiniMaxVideoT2V:
		return MiniMaxVideoPackageID
	case MiniMaxTinyI2V, MiniMaxTinyT2V:
		return MiniMaxTinyPackageID
	}
	return ""
}

func (p Profile) IsMiniMaxVideo() bool {
	return p.MiniMaxVideoRecipe() != ""
}

func (p Profile) IsMiniMaxVideoT2V() bool {
	return p.ModelID == MiniMaxVideoT2V || p.ModelID == MiniMaxTinyT2V
}

const WanAttentionCuTe = "cute"
const WanAttentionSageFP8 = "sage_fp8"
const MiniMaxAttentionFlash = "flash"
const MiniMaxAttentionSage = "sage"
const MiniMaxAttentionFlash4 = "flash4"
const MiniMaxAttentionCuDNN = "cudnn"

// Keep the old "auto" value bound to classic Flash for saved requests and
// continuation matching.
func (s RunnerStatus) MiniMaxAttentionBackends() []string {
	out := []string{MiniMaxAttentionFlash}
	if !s.SageAttentionUnavailable {
		out = append(out, MiniMaxAttentionSage)
	}
	if s.MiniMaxVideoFlash4 {
		out = append(out, MiniMaxAttentionFlash4)
	}
	if s.MiniMaxVideoCuDNN {
		out = append(out, MiniMaxAttentionCuDNN)
	}
	return out
}

func (v VideoOptions) ValidateWanAttention(s RunnerStatus) error {
	if v.AttentionPreference() == WanAttentionSageFP8 && !s.WanSageFP8Supported {
		return errors.New("SageAttention FP8 indisponível neste motor ou GPU. Selecione a atenção padrão do Wan")
	}
	return nil
}

func (v VideoOptions) ValidateMiniMaxAttention(s RunnerStatus) error {
	if !slices.Contains(s.MiniMaxAttentionBackends(), v.MiniMaxAttentionPreference()) {
		return errors.New("esta versão do motor de vídeo não oferece a atenção escolhida. Atualize o WildLlama ou selecione Flash Attention")
	}
	return nil
}

type VideoOptions struct {
	History          *VideoHistory     `json:"history,omitempty"`
	Long             *LongVideoOptions `json:"long_video,omitempty"`
	Story            string            `json:"story,omitempty"`
	WindowPrompts    []string          `json:"window_prompts,omitempty"`
	Frames           int               `json:"frames"`
	FPS              int               `json:"fps"`
	AllowCPUFallback bool              `json:"allow_cpu_fallback,omitempty"`
	AttentionBackend string            `json:"attention_backend,omitempty"`
}

type VideoLimits struct {
	MinFrames int `json:"min_frames"`
	MaxFrames int `json:"max_frames"`
	FrameStep int `json:"frame_step"`
	MinFPS    int `json:"min_fps"`
	MaxFPS    int `json:"max_fps"`
}

// The H3 audiovisual timeline advances by 17 frames per block. The native
// 15-second preset uses 21 blocks after its 5 initial frames (362 at 24 FPS).
func (p Profile) VideoLimits() VideoLimits {
	if p.IsMiniMaxVideo() {
		return VideoLimits{MinFrames: 5, MaxFrames: 362, FrameStep: 17, MinFPS: 24, MaxFPS: 24}
	}
	// Wan exposes 1024 temporal RoPE positions. The VAE emits its first
	// frame followed by four output frames for each further latent position.
	return VideoLimits{MinFrames: 5, MaxFrames: 1 + 4*(1024-1), FrameStep: 4, MinFPS: 1, MaxFPS: 60}
}

func (v VideoOptions) AttentionPreference() string {
	if v.AttentionBackend == "" {
		return WanAttentionCuTe
	}
	return v.AttentionBackend
}

func (v VideoOptions) MiniMaxAttentionPreference() string {
	if v.AttentionBackend == "" || v.AttentionBackend == "auto" {
		return MiniMaxAttentionFlash
	}
	return v.AttentionBackend
}

// Normalize historical requests before matching measurements or reporting a saved clip.
func (v VideoOptions) AttentionPreferenceFor(p Profile) string {
	if p.IsMiniMaxVideo() {
		return v.MiniMaxAttentionPreference()
	}
	return v.AttentionPreference()
}

// CPUFallbackError applies both at admission and after the two CUDA attempts.
func (v *VideoOptions) CPUFallbackError() error {
	if v == nil {
		return nil
	}
	if v.LongEnabled() {
		if v.AttentionBackend == MiniMaxAttentionSage {
			return errors.New("SageAttention do MiniMax requer CUDA. Diminua a janela ou a resolução, ou use Flash Attention para permitir a tentativa na CPU.")
		}
		if !v.AllowCPUFallback {
			return errors.New("VRAM insuficiente para o vídeo longo. Diminua a janela ou a resolução, libere VRAM ou habilite a tentativa na CPU.")
		}
		return nil
	}
	if v.AttentionPreference() == WanAttentionSageFP8 {
		return errors.New("VRAM insuficiente para o vídeo. SageAttention FP8 executa na GPU. Reduza o número de quadros ou a resolução.")
	}
	if v.AttentionBackend == MiniMaxAttentionSage {
		return errors.New("SageAttention do MiniMax requer CUDA. Libere VRAM, reduza o vídeo ou escolha Flash Attention para permitir a tentativa na CPU.")
	}
	if !v.AllowCPUFallback {
		return errors.New("VRAM insuficiente para o vídeo. Reduza os quadros ou a resolução, libere VRAM ou habilite a tentativa na CPU.")
	}
	return nil
}

// The native planner prints binary MiB (labelled MB) and distinguishes the
// allocation still needed on the device from the total allowed for the job.
var wanCUDACapacity = regexp.MustCompile(`(?i)execution engine cannot make enough memory available on CUDA[0-9]+: need ([0-9.]+) MB device / ([0-9.]+) MB budget, available (unknown|[0-9.]+ MB) device / (unlimited|[0-9.]+ MB) budget`)

// WanVRAMShortfall describes a measured CUDA shortfall, including in saved logs.
func WanVRAMShortfall(log string) string {
	m := wanCUDACapacity.FindStringSubmatch(log)
	if m == nil {
		return ""
	}
	var reasons []string
	formatGiB := func(mib float64) string {
		return strings.ReplaceAll(fmt.Sprintf("%.1f", mib/1024), ".", ",")
	}
	for i, format := range []string{"A etapa precisava alocar mais %s GiB na GPU e havia %s GiB livres.", "O cálculo precisava de %s GiB e o orçamento disponível na GPU era de %s GiB."} {
		needed, e1 := strconv.ParseFloat(m[i+1], 64)
		number, _, _ := strings.Cut(m[i+3], " ")
		available, e2 := strconv.ParseFloat(number, 64)
		if e1 == nil && e2 == nil && needed > available {
			reasons = append(reasons, fmt.Sprintf(format, formatGiB(needed), formatGiB(available)))
		}
	}
	if len(reasons) == 0 {
		return ""
	}
	return "VRAM insuficiente. " + strings.Join(reasons, " ") + " Reduza o número de quadros ou a resolução."
}

// These are native terminal admission failures. The process exit code decides
// whether they should be surfaced, independently of earlier device-fit probes.
var wanHostCapacity = regexp.MustCompile(`(?i)wan sageattention needs ([0-9]+) mib of (?:additional ram for the block, |mapped ram; (?:system headroom is )?)([0-9]+) mib\b`)
var wanHostPin = regexp.MustCompile(`(?i)cuda could not pin ([0-9]+) mib of system memory for wan sageattention`)

func wanRAMShortfall(line string) string {
	if m := wanHostCapacity.FindStringSubmatch(line); m != nil {
		return fmt.Sprintf("RAM insuficiente para o Wan usar a GPU com apoio da RAM. A etapa precisava de mais %s MiB e havia %s MiB disponíveis para essa reserva.", m[1], m[2])
	}
	if m := wanHostPin.FindStringSubmatch(line); m != nil {
		return fmt.Sprintf("O CUDA não conseguiu reservar %s MiB de RAM para acesso direto pela GPU.", m[1])
	}
	return ""
}

func (p Profile) IsWanRapid() bool { return p.ModelID == WanRapidI2V || p.ModelID == WanRapidT2V }

// The Wan pipeline holds an RGB float32 clip on the host for VAE conditioning
// or decode. Weights, spatial tiles, latents and device buffers are additional.
func (v VideoOptions) RGBFloatBytes(width, height int) int64 {
	return int64(width) * int64(height) * int64(v.OutputFrames()) * 3 * 4
}

// H3 packs the decoded chunks directly into RGB8 output frames. Wan decodes
// an entire float32 clip first. Neither figure includes model weights or scratch.
func (v VideoOptions) FrameBufferBytes(p Profile) int64 {
	bytes := v.RGBFloatBytes(p.Width, p.Height)
	if p.IsMiniMaxVideo() {
		return bytes / 4
	}
	return bytes
}

// VideoMemoryCapabilities reads only the layout flags needed before a runner
// has been selected. Never probe a GPU just to update the editor estimate.
// A missing or unreadable manifest keeps the conservative legacy estimate.
// The worker repeats admission with the actual runner before suspending text.
func (c Config) VideoMemoryCapabilities(v *VideoOptions) RunnerStatus {
	if !v.LongEnabled() || v.History == nil || v.Long.Method != "motion" || !filepath.IsAbs(c.RunnerPath) {
		return RunnerStatus{}
	}
	manifest, err := readRuntimeManifest(filepath.Join(filepath.Dir(c.RunnerPath), "wildimage-runtime.json"))
	if err != nil {
		return RunnerStatus{}
	}
	f := manifest.Features
	return RunnerStatus{MiniMaxVideoHistory: f.MiniMaxVideoHistory, MiniMaxHistoryCache: f.MiniMaxHistoryCache, MiniMaxHistoryTrim: f.MiniMaxHistoryTrim}
}

// FrameBufferBytes counts only the packed frames actually requested from the
// decoder. The imported clip still retains its original duration and audio.
func (s RunnerStatus) FrameBufferBytes(v VideoOptions, p Profile) int64 {
	n := v.FrameBufferBytes(p)
	if p.IsMiniMaxVideo() {
		n -= int64(p.Width) * int64(p.Height) * 3 * int64(v.omittedHistory(s))
	}
	return n
}

// Only the parent owns the two recovery slots. The child's cap already
// excludes them. Use the same working set for admission and cache sizing.
func (s RunnerStatus) frameWorkingBytes(v VideoOptions, p Profile) int64 {
	required := v.FrameBufferBytes(p)
	if !v.LongEnabled() {
		return required
	}
	if v.History != nil {
		pixels := int64(p.Width) * int64(p.Height)
		if s.MiniMaxHistoryCache && s.MiniMaxVideoHistory && v.Long.Method == "motion" && p.IsMiniMaxVideo() {
			// Patch 0123 introduced the streaming VAE and history cache
			// together. The encoder reads one padded group of 17 RGB float
			// frames plus a strip, before the RGB8 decoder starts.
			encode := pixels*17*3*4 + 3*min(pixels, 65536)
			required = max(encode, s.FrameBufferBytes(v, p))
		} else {
			required += int64(v.History.Prefix) * pixels * 12
		}
	}
	return required + v.LongLatentBytes(p.Width, p.Height)
}

func (v VideoOptions) CheckFrameMemory(p Profile, totalPhysical uint64) error {
	return (RunnerStatus{}).CheckFrameMemory(v, p, totalPhysical)
}

func (s RunnerStatus) CheckFrameMemory(v VideoOptions, p Profile, totalPhysical uint64) error {
	required := s.frameWorkingBytes(v, p) + v.RecoveryBytes(p.Width, p.Height)
	label := "o tensor RGB do vídeo"
	if v.LongEnabled() {
		label = "o vídeo longo com seu estado temporal"
	}
	var limitMiB uint64
	var source string
	if totalPhysical > 0 && uint64(required) > totalPhysical {
		limitMiB, source = totalPhysical>>20, "a máquina tem"
	}
	if p.MaxRAMMiB > 0 && required > int64(p.MaxRAMMiB)<<20 && (source == "" || uint64(p.MaxRAMMiB) <= limitMiB) {
		limitMiB, source = uint64(p.MaxRAMMiB), "o perfil permite"
	}
	if source != "" {
		return fmt.Errorf("%s exige pelo menos %d MiB de RAM para %d quadros em %d × %d. %s %d MiB. Reduza os quadros ou a resolução",
			label, (required+(1<<20)-1)>>20, v.OutputFrames(), p.Width, p.Height, source, limitMiB)
	}
	return nil
}

func (v VideoOptions) ValidateFor(p Profile) error {
	if err := v.validateTimeline(p); err != nil {
		return err
	}
	limits := p.VideoLimits()
	if v.Frames < limits.MinFrames || v.Frames > limits.MaxFrames || (v.Frames-limits.MinFrames)%limits.FrameStep != 0 {
		return fmt.Errorf("selecione de %d a %d quadros, em incrementos de %d", limits.MinFrames, limits.MaxFrames, limits.FrameStep)
	}
	// Tensor::randn passes the number of latent elements to the native RNG
	// as uint32. Reject an unrepresentable shape before allocating anything.
	if p.IsWanRapid() && WanLatentBytes(p.Width, p.Height, v.Frames)/4 > math.MaxUint32 {
		return errors.New("o tensor de ruído do Wan excede o limite do motor. Reduza os quadros ou a resolução")
	}
	if v.FPS < limits.MinFPS || v.FPS > limits.MaxFPS {
		if limits.MinFPS == limits.MaxFPS {
			return fmt.Errorf("este modelo usa %d FPS", limits.MinFPS)
		}
		return fmt.Errorf("selecione entre %d e %d FPS", limits.MinFPS, limits.MaxFPS)
	}
	if p.IsMiniMaxVideo() {
		switch v.MiniMaxAttentionPreference() {
		case MiniMaxAttentionFlash, MiniMaxAttentionSage, MiniMaxAttentionFlash4, MiniMaxAttentionCuDNN:
			return nil
		default:
			return errors.New("atenção inválida para o MiniMax H3")
		}
	}
	switch v.AttentionPreference() {
	case WanAttentionCuTe, WanAttentionSageFP8:
		return nil
	default:
		return errors.New("unknown Wan attention backend")
	}
}

func (v VideoOptions) Validate() error {
	return v.ValidateFor(Profile{ModelID: WanRapidI2V})
}

// OutputSpaceBudget uses an uncompressed frame allowance, including room for the container.
func OutputSpaceBudget(width, height int, video *VideoOptions) int64 {
	frames := 1
	if video != nil {
		frames = video.OutputFrames()
	}
	return int64(width)*int64(height)*4*int64(frames) + (16 << 20)
}

func validateVideoMode(p Profile, r Request) error {
	if r.VoiceReference != nil {
		if r.Video == nil || !p.IsMiniMaxVideo() {
			return errors.New("a voz de referência requer um vídeo MiniMax H3")
		}
		if err := validateVoiceReference(r.VoiceReference); err != nil {
			return err
		}
	}
	if r.Video == nil && !p.IsWanRapid() && !p.IsMiniMaxVideo() {
		return nil
	}
	if r.Video == nil || (!p.IsWanRapid() && !p.IsMiniMaxVideo()) || r.Inpaint != nil {
		return errors.New("incompatible video pipeline or request")
	}
	refs := 0
	if p.ModelID == WanRapidI2V || p.ModelID == MiniMaxVideoI2V || p.ModelID == MiniMaxTinyI2V {
		refs = 1
	}
	if len(r.ReferenceImages) != refs {
		return fmt.Errorf("this video profile requires %d reference images", refs)
	}
	if err := r.Video.ValidateFor(p); err != nil {
		return err
	}
	if r.Video.LongEnabled() && refs == 1 {
		if r.miniMaxSharedPicture() {
			_, err := r.Video.pictureTimelineSize()
			return err
		}
		// Imported history already owns the opening frames. The native
		// encoder rejects a separate --init-img on this path.
		if r.Video.History != nil {
			return errors.New("a continuação de vídeo não aceita um primeiro quadro separado")
		}
	}
	return nil
}

// Skip encoded payloads with Seek. The native writer produces one video track
// with one non-laced SimpleBlock per frame. Validate the container before rename.
func webmVint(r *bufio.Reader, id bool) (int64, bool, error) {
	b, err := r.ReadByte()
	if err != nil || b == 0 {
		return 0, false, io.ErrUnexpectedEOF
	}
	width := bits.LeadingZeros8(b) + 1
	if id && width > 4 {
		return 0, false, errors.New("invalid EBML element ID")
	}
	n := int64(b)
	if !id {
		n = int64(b & (0xff >> width))
	}
	for i := 1; i < width; i++ {
		b, err = r.ReadByte()
		if err != nil {
			return 0, false, err
		}
		n = n<<8 | int64(b)
	}
	return n, !id && n == (1<<(7*width))-1, nil
}

func checkWebM(path string, frames, width, height int, requireAudio bool) error {
	return checkWebMContext(context.Background(), path, frames, width, height, requireAudio)
}

func checkWebMContext(ctx context.Context, path string, frames, width, height int, requireAudio bool) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	file, err := os.Open(path)
	if err != nil {
		return err
	}
	defer file.Close()
	return scanVideoWebM(ctx, file, frames, width, height, requireAudio, nil, nil)
}

// Wan writes independently decodable VP8 keyframes at constant FPS. Rewrap
// the compressed center frame as WebP without decoding or transcoding it.
func MiddleVideoWebP(file *os.File, frames int) ([]byte, error) {
	return MiddleVideoWebPContext(context.Background(), file, frames)
}

// MiddleVideoWebPContext allows the caller to cancel a long poster scan.
func MiddleVideoWebPContext(ctx context.Context, file *os.File, frames int) ([]byte, error) {
	var data []byte
	err := readVideoPoster(ctx, file, frames, func(packet videoPacket, length int64) error {
		var err error
		data, err = packet.webp(ctx, file, length)
		return err
	})
	if err != nil {
		return nil, err
	}
	return data, nil
}

// Read the native writer's COMMENT only for historical records without job metadata.
func EmbeddedVideoParameters(file *os.File, frames int) ([]byte, error) {
	return EmbeddedVideoParametersContext(context.Background(), file, frames)
}

// EmbeddedVideoParametersContext stops looking for the comment on cancellation.
func EmbeddedVideoParametersContext(ctx context.Context, file *os.File, frames int) ([]byte, error) {
	var data []byte
	err := scanVideoWebM(ctx, file, frames, 0, 0, false, nil, &data)
	return data, err
}

const videoKeyframeHeaderBytes = 10

// Native output uses independently decodable VP8 keyframes. Check the fixed
// header and the declared partition extent without decoding the whole clip.
func checkVideoKeyframe(header []byte, size int64, width, height int) error {
	if size < videoKeyframeHeaderBytes || len(header) < videoKeyframeHeaderBytes {
		return io.ErrUnexpectedEOF
	}
	// VP8 frame tag: keyframe, version 0..3 and show_frame set.
	if header[0]&0x19 != 0x10 || string(header[3:6]) != "\x9d\x01\x2a" {
		return errors.New("invalid VP8 keyframe")
	}
	w := int(binary.LittleEndian.Uint16(header[6:]) & 0x3fff)
	h := int(binary.LittleEndian.Uint16(header[8:]) & 0x3fff)
	if w != width || h != height {
		return fmt.Errorf("invalid VP8 frame: expected %dx%d, found %dx%d", width, height, w, h)
	}
	partition := int64(binary.LittleEndian.Uint32(header)&0xffffff) >> 5
	// At least one token partition must follow the control partition.
	if partition == 0 || partition >= size-videoKeyframeHeaderBytes {
		return errors.New("invalid VP8 first partition size")
	}
	return nil
}

func scanVideoWebM(ctx context.Context, file *os.File, frames, width, height int, requireAudio bool, middle func(int64, int64) error, comment *[]byte) error {
	_, err := inspectVideoWebM(ctx, file, frames, width, height, requireAudio, middle, comment, false)
	return err
}

// At import, count the actual pictures and require a regular 24 fps timeline
// in a container previously probed as having millisecond ticks. For output
// validation require the caller's exact frame count, independent of cadence.
func inspectVideoWebM(ctx context.Context, file *os.File, frames, width, height int, requireAudio bool, middle func(int64, int64) error, comment *[]byte, importing bool) (int, error) {
	if err := ctx.Err(); err != nil {
		return 0, err
	}
	info, err := file.Stat()
	if err != nil {
		return 0, err
	}
	var reader io.ReaderAt = file
	if importing || middle == nil && comment == nil {
		reader = videoScanReader{file}
	}
	return inspectVideoPackets(ctx, reader, info.Size(), frames, width, height, requireAudio, middle, comment, importing)
}

// Silent videos and H3's alternating VP8 and PCM use large blocks. On this
// layout every seek discards almost the entire bufio buffer. One cache line
// fits the block header, track, flags and VP8 header. Peek can still refill
// across boundaries. Keep normal read-ahead for compact Opus records.
type webMHeaderReader struct {
	*io.SectionReader
	sparse bool
}

func (r *webMHeaderReader) Read(p []byte) (int, error) {
	if r.sparse && len(p) > 64 {
		p = p[:64]
	}
	return r.SectionReader.Read(p)
}

type webMTrack struct {
	number, kind    uint64
	channels, depth uint64
	rate            float64
	codec           string
	width, height   int
}

func inspectVideoPackets(ctx context.Context, file io.ReaderAt, length int64, frames, width, height int, requireAudio bool, middle func(int64, int64) error, comment *[]byte, importing bool) (int, error) {
	out := webMOutput{frames: frames, width: width, height: height, audio: requireAudio}
	return inspectWebMStream(ctx, file, length, out, middle, comment, importing)
}

func inspectWebMStream(ctx context.Context, file io.ReaderAt, length int64, out webMOutput, middle func(int64, int64) error, comment *[]byte, importing bool) (int, error) {
	frames, width, height, requireAudio := out.frames, out.width, out.height, out.audio
	var entry webMTrack
	var numbered, videoTrack, audioTrack, pcm bool
	videoNumber, audioNumber := uint64(1), uint64(2)
	var pcmStride, pcmBytes int64
	var checkPCM, unmeasurable bool
	metadataOnly := comment != nil && middle == nil && width == 0 && !requireAudio && !importing
	var header, audioPacket bool
	var clusterMS, firstMS int64
	var pixelWidth, pixelHeight int
	count := 0
	found := errors.New("requested WebM data found")
	section := &webMHeaderReader{SectionReader: io.NewSectionReader(file, 0, length)}
	r := bufio.NewReader(section)
	// Keep the read-ahead for adjacent EBML headers; seek over large blocks.
	position := func() int64 { n, _ := section.Seek(0, io.SeekCurrent); return n - int64(r.Buffered()) }
	var walk func(int64, int64, int64) error
	walk = func(start, end, parent int64) error {
		var isComment bool
		var textOffset, textSize int64
		for start < end {
			if err := ctx.Err(); err != nil {
				return err
			}
			delta := start - position()
			if delta >= 0 && delta <= int64(r.Buffered()) {
				_, _ = r.Discard(int(delta))
			} else {
				if _, err := section.Seek(start, io.SeekStart); err != nil {
					return err
				}
				r.Reset(section)
			}
			id, _, err := webmVint(r, true)
			if err != nil {
				return err
			}
			size, unknown, err := webmVint(r, false)
			if err != nil {
				return err
			}
			pos := position()
			if unknown && id != 0x18538067 {
				return errors.New("unsupported unknown WebM element length")
			}
			if unknown {
				size = end - pos
			}
			if pos > end || size > end-pos {
				return io.ErrUnexpectedEOF
			}
			if parent == 0x18538067 && id != 0x1f43b675 {
				section.sparse = false
			}
			switch {
			case parent == 0 && start == 0 && id == 0x1a45dfa3:
				header = true
			case metadataOnly && parent == 0x18538067 && (id == 0x1f43b675 || id == 0x1654ae6b):
				// COMMENT lives in Segment/Tags. A legacy details lookup
				// needs neither packet counts nor individual track fields.
				section.sparse = size > int64(r.Size())
			case parent == 0 && id == 0x18538067 && header,
				parent == 0x18538067 && (id == 0x1f43b675 || id == 0x1654ae6b),
				parent == 0x1654ae6b && id == 0xae, parent == 0xae && id == 0xe0,
				requireAudio && parent == 0xae && id == 0xe1:
				if id == 0xae {
					entry = webMTrack{}
				}
				if importing && id == 0x1f43b675 {
					clusterMS = -1
				}
				if err := walk(pos, pos+size, id); err != nil {
					return err
				}
			case parent == 0xae && (id == 0xd7 || id == 0x83), parent == 0xe1 && (id == 0x9f || id == 0x6264):
				if size < 1 || size > 8 {
					return errors.New("invalid WebM track field")
				}
				var value uint64
				for range size {
					b, err := r.ReadByte()
					if err != nil {
						return err
					}
					value = value<<8 | uint64(b)
				}
				if value == 0 {
					return errors.New("invalid WebM track value")
				}
				switch id {
				case 0xd7:
					entry.number = value
				case 0x83:
					entry.kind = value
				case 0x9f:
					entry.channels = value
				case 0x6264:
					entry.depth = value
				}
			case parent == 0xe1 && id == 0xb5 && out.pcmFrames > 0 && (size == 4 || size == 8):
				// Matroska SamplingFrequency is a big-endian float.
				b, err := r.Peek(int(size))
				if err != nil {
					return err
				}
				if size == 4 {
					entry.rate = float64(math.Float32frombits(binary.BigEndian.Uint32(b)))
				} else {
					entry.rate = math.Float64frombits(binary.BigEndian.Uint64(b))
				}
			case parent == 0xae && id == 0x86:
				if size == 0 || size > 128 {
					return errors.New("invalid WebM codec identifier")
				}
				codec, err := r.Peek(int(size))
				if err != nil {
					return err
				}
				entry.codec = string(codec)
			case importing && parent == 0x1f43b675 && id == 0xe7:
				if size < 1 || size > 8 {
					return errors.New("invalid WebM cluster time")
				}
				clock, err := r.Peek(int(size))
				if err != nil {
					return err
				}
				clusterMS = 0
				for _, b := range clock {
					clusterMS = clusterMS<<8 | int64(b)
				}
			case comment != nil && (parent == 0x18538067 && id == 0x1254c367 || parent == 0x1254c367 && id == 0x7373 || parent == 0x7373 && id == 0x67c8):
				if err := walk(pos, pos+size, id); err != nil {
					return err
				}
			case comment != nil && parent == 0x67c8 && id == 0x45a3:
				isComment = false
				if size == int64(len("COMMENT")) {
					name, err := r.Peek(int(size))
					if err != nil {
						return err
					}
					isComment = string(name) == "COMMENT"
				}
			case comment != nil && parent == 0x67c8 && id == 0x4487:
				// TagString may precede TagName. Skip unrelated strings,
				// even when they are much larger than the header buffer.
				textOffset, textSize = pos, size
			case parent == 0xe0 && (id == 0xb0 || id == 0xba):
				if size < 1 || size > 4 {
					return errors.New("invalid video track dimensions")
				}
				n := 0
				for range size {
					b, err := r.ReadByte()
					if err != nil {
						return err
					}
					n = n<<8 | int(b)
				}
				if id == 0xb0 {
					entry.width = n
				} else {
					entry.height = n
				}
			case parent == 0x1f43b675 && id == 0xa0:
				if err := walk(pos, pos+size, id); err != nil {
					return err
				}
			case parent == 0x1f43b675 && id == 0xa3 || parent == 0xa0 && id == 0xa1:
				if size <= 4 {
					return io.ErrUnexpectedEOF
				}
				number, _, err := webmVint(r, false)
				if err != nil {
					return err
				}
				track := uint64(number)
				if track == 0 {
					return errors.New("invalid WebM block track number")
				}
				offset := position() + 3
				if offset >= pos+size {
					return io.ErrUnexpectedEOF
				}
				// Keep normal read-ahead for compact interleaved audio,
				// even when a poster lookup does not require sound.
				if pcm {
					section.sparse = section.sparse || size >= int64(r.Size())
				} else {
					section.sparse = !requireAudio && !audioTrack && !audioPacket && track == videoNumber && size >= int64(r.Size())
				}
				if track != videoNumber {
					// A full EBML block can still end mid-sample. Laced blocks
					// include additional headers and do not follow this rule.
					if track == audioNumber && pcmStride != 0 && (checkPCM || (pos+size-offset)%pcmStride != 0) {
						h, err := r.Peek(3)
						if err != nil {
							return err
						}
						if h[2]&6 != 0 {
							unmeasurable = true
						} else if (pos+size-offset)%pcmStride != 0 {
							return errors.New("incomplete MiniMax PCM audio sample")
						} else {
							pcmBytes += pos + size - offset
						}
					}
					audioPacket = audioPacket || track == audioNumber
					start = pos + size
					continue
				}
				extract := middle != nil && count == frames/2
				if width > 0 || extract {
					// Inspect the two headers in the read-ahead buffer. The next
					// iteration advances past the complete block, including payload.
					if pos+size-offset < videoKeyframeHeaderBytes {
						return io.ErrUnexpectedEOF
					}
					h, err := r.Peek(3 + videoKeyframeHeaderBytes)
					if err != nil {
						return err
					}
					if h[2]&6 != 0 {
						return errors.New("unsupported laced video frame")
					}
					if h[2]&8 != 0 {
						return errors.New("unexpected invisible video frame")
					}
					if importing {
						// Opus preroll can offset the first video packet by a
						// few ms. The remaining offsets must match every frame.
						ms := clusterMS + int64(int16(binary.BigEndian.Uint16(h[:2])))
						if count == 0 {
							firstMS = ms
						}
						delta := (ms-firstMS)*24 - int64(count)*1000
						if clusterMS < 0 || clusterMS > 86400000 || firstMS < 0 || firstMS > 10 || delta < -24 || delta > 24 {
							return errors.New("WebM video requires timestamp conversion")
						}
					}
					if extract {
						if err := middle(offset, pos+size-offset); err != nil {
							return err
						}
						// A gallery lookup stops here. Publication captures the
						// same offset but still validates this and all later frames.
						if width == 0 {
							return found
						}
					}
					if err := checkVideoKeyframe(h[3:], pos+size-offset, width, height); err != nil {
						return fmt.Errorf("video frame %d: %w", count+1, err)
					}
				}
				count++
			}
			start = pos + size
		}
		// Imported files can declare audio first. Choose the layout only
		// before the first numbered track or packet. Native output always
		// requires VP8 on track 1 and sound on track 2.
		if importing && requireAudio && parent == 0xae && !numbered && count == 0 && !audioPacket && entry.number == 1 && entry.kind == 2 {
			videoNumber, audioNumber = 2, 1
		}
		if parent == 0xae && entry.number == audioNumber {
			pcm = entry.codec == "A_PCM/INT/LIT"
			if pcm && entry.depth == 16 && (entry.channels == 1 || entry.channels == 2) {
				pcmStride = 2 * int64(entry.channels)
				checkPCM = entry.rate == 32000 && out.pcmFrames > 0 && !audioPacket
			}
		}
		if parent == 0xae && (width > 0 || requireAudio) {
			// Validate each TrackEntry as a unit: dimensions from an additional
			// track cannot complete or override the selected video track.
			if entry.number != 0 {
				numbered = true
			}
			switch entry.number {
			case 0: // Older unnumbered headers carry only Video dimensions.
				if !numbered && (entry.width != 0 || entry.height != 0) {
					pixelWidth, pixelHeight = entry.width, entry.height
				}
			case videoNumber:
				if videoTrack || entry.kind != 1 || entry.codec != "V_VP8" {
					return fmt.Errorf("expected one VP8 video track on WebM track %d", videoNumber)
				}
				videoTrack = true
				pixelWidth, pixelHeight = entry.width, entry.height
			case audioNumber:
				if requireAudio && (audioTrack || entry.kind != 2 || !strings.HasPrefix(entry.codec, "A_")) {
					return fmt.Errorf("expected an audio stream on WebM track %d", audioNumber)
				}
				audioTrack = true
			}
		}
		if isComment && textSize > 0 && textSize <= 1<<20 {
			if err := ctx.Err(); err != nil {
				return err
			}
			value := make([]byte, textSize)
			if textOffset == position() {
				if _, err := io.ReadFull(r, value); err != nil {
					return err
				}
			} else if _, err := file.ReadAt(value, textOffset); err != nil {
				return err
			}
			*comment = value
			if metadataOnly {
				return found
			}
		}
		return nil
	}
	if err := walk(0, length, 0); err != nil {
		if err == found {
			return 0, nil
		}
		return 0, err
	}
	if numbered && !videoTrack {
		return 0, fmt.Errorf("missing WebM video track %d", videoNumber)
	}
	if width > 0 && (pixelWidth != width || pixelHeight != height) {
		return 0, fmt.Errorf("invalid WebM: expected %dx%d, found %dx%d", width, height, pixelWidth, pixelHeight)
	}
	if requireAudio && (!audioPacket || numbered && !audioTrack) {
		return 0, errors.New("MiniMax H3 output has no audio packets")
	}
	// The H3 writer keeps the whole 32 kHz soundtrack even when the VAE
	// skips old pictures. Allow one 40 Hz audio unit for end rounding, but
	// never let the join's apad hide a truncated native track. Imported clips,
	// Opus and layouts without a known PCM stride keep their existing checks.
	if checkPCM && !unmeasurable && pcmBytes/pcmStride+800 < int64(out.pcmFrames)*32000/24 {
		return 0, errors.New("incomplete MiniMax PCM audio track")
	}
	if !importing && !metadataOnly && count != frames {
		return 0, fmt.Errorf("invalid WebM: expected %d video frames, found %d", frames, count)
	}
	return count, nil
}

// Keep the file identity and, where available, its change time. A clip
// edited in place can retain both its size and its modification time.
type videoFileSnapshot struct {
	info  os.FileInfo
	stamp string
}

func snapshotOpenVideo(f *os.File) (videoFileSnapshot, error) {
	info, err := f.Stat()
	if err != nil {
		return videoFileSnapshot{}, err
	}
	stamp, _ := conditioningFileStamp(f, info)
	return videoFileSnapshot{info, stamp}, nil
}

func (s videoFileSnapshot) same(next videoFileSnapshot) bool {
	return filesnapshot.Same(s.info, next.info) && (s.stamp == "" || s.stamp == next.stamp)
}

// A child can fail while shutting down after writing a complete video.
// Keep only one successful inspection for the current Run. The joined clip
// is a different file and always needs its own packet and audio checks.
type webMOutput struct {
	path                  string
	frames, width, height int
	audio                 bool
	pcmFrames             int // Full native H3 timeline before optional RGB trimming.
}

func (v VideoOptions) nativeVideoOutput(path string, width, height, omitted int, h3 bool) webMOutput {
	frames := v.OutputFrames()
	out := webMOutput{path: path, frames: frames - omitted, width: width, height: height, audio: h3}
	if h3 {
		out.pcmFrames = frames
	}
	return out
}

type webMCheck struct {
	output   webMOutput
	snapshot videoFileSnapshot
	packet   videoPacket
	pin      *os.File
}

func (c *webMCheck) release() {
	if c.pin != nil {
		c.pin.Close()
		c.pin = nil
	}
}

// Only probe on a retryable failure. A fresh NTFS output cannot rely on
// timestamps alone. Keep a read-only handle until the immediate handoff.
func (c *webMCheck) probe(ctx context.Context, out webMOutput) error {
	pin := pinRunnerFile(out.path)
	if err := c.validate(ctx, out); err != nil {
		if pin != nil {
			pin.Close()
		}
		return err
	}
	c.pin = pin
	return nil
}

func (c *webMCheck) validate(ctx context.Context, out webMOutput) error {
	previous := *c
	*c = webMCheck{}
	held := previous.pin != nil
	if held {
		defer previous.release()
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	f, err := os.Open(out.path)
	if err != nil {
		return err
	}
	defer f.Close()
	before, err := snapshotOpenVideo(f)
	if err != nil {
		return err
	}
	// Only reuse an exact match. If pinning failed, a recent change stamp
	// can still be ambiguous and calls for another inspection.
	if previous.output == out && previous.snapshot.stamp != "" &&
		previous.snapshot.same(before) && (held || conditioningStampCanReuse(before.stamp)) {
		c.output, c.snapshot, c.packet = out, before, previous.packet
		return ctx.Err()
	}
	var packet videoPacket
	var capture func(int64, int64) error
	if out.width > 0 {
		capture = func(offset, size int64) error {
			packet = videoPacket{offset, size}
			return nil
		}
	}
	if _, err := inspectWebMStream(ctx, videoScanReader{f}, before.info.Size(), out, capture, nil, false); err != nil {
		return err
	}
	after, err := snapshotOpenVideo(f)
	if err != nil {
		return err
	}
	if !before.same(after) {
		return errors.New("generated video changed during validation")
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	*c = webMCheck{output: out, snapshot: before, packet: packet}
	return nil
}

func (c *webMCheck) publish(out webMOutput, target string) error {
	// A late cancellation must not discard a complete output.
	if err := c.validate(context.Background(), out); err != nil {
		return fmt.Errorf("incomplete generated video: %w", err)
	}
	current, err := os.Lstat(out.path)
	if err != nil {
		return err
	}
	if !filesnapshot.Same(c.snapshot.info, current) {
		return errors.New("generated video changed during validation")
	}
	if err := publishOutput(out.path, target); err != nil {
		return err
	}
	if c.packet.size != 0 {
		c.packet.rememberPublished(target, c.snapshot.info, out.frames)
	}
	return nil
}
