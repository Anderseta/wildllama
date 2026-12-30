package imagegen

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
)

// Video accepts at most one picture. Preserve every other marker literally.
const (
	miniMaxImageTag   = "<image1>"
	miniMaxPictureTag = "<Picture 1>"
)

// MiniMax voice references are mono PCM16, 32 kHz, with a canonical WAV header.
const (
	voiceBytesPerSecond = 32000 * 2
	MinVideoVoiceBytes  = 44 + voiceBytesPerSecond
	MaxVideoVoiceBytes  = 44 + 10*voiceBytesPerSecond
)

var errInvalidVideoVoice = errors.New("amostra de voz inválida: use WAV PCM de 16 bits, mono, 32 kHz, de 1 a 10 segundos")

// CheckVideoVoiceSize rejects impossible samples before fingerprinting a request.
func CheckVideoVoiceSize(size int) error {
	if size < MinVideoVoiceBytes || size > MaxVideoVoiceBytes || size%2 != 0 {
		return errInvalidVideoVoice
	}
	return nil
}

// Accept only the canonical format produced by the desktop importer. Keeping
// the input bounded also bounds the number of audio tokens in every DiT step.
func validateVoiceReference(wav []byte) error {
	n := len(wav) - 44
	le := binary.LittleEndian
	if CheckVideoVoiceSize(len(wav)) != nil ||
		string(wav[:4]) != "RIFF" || le.Uint32(wav[4:]) != uint32(n+36) ||
		string(wav[8:16]) != "WAVEfmt " || le.Uint32(wav[16:]) != 16 ||
		le.Uint16(wav[20:]) != 1 || le.Uint16(wav[22:]) != 1 ||
		le.Uint32(wav[24:]) != 32000 || le.Uint32(wav[28:]) != voiceBytesPerSecond ||
		le.Uint16(wav[32:]) != 2 || le.Uint16(wav[34:]) != 16 ||
		string(wav[36:40]) != "data" || le.Uint32(wav[40:]) != uint32(n) {
		return errInvalidVideoVoice
	}
	return nil
}

// Ref2VA and keyframe conditioning are mutually exclusive. Define each
// reference's role explicitly, leaving the user's original prompt in history.
func miniMaxVoicePrompt(prompt string, withPicture bool) string {
	const voice = "<Audio 1>: reference - use only the main speaker's voice timbre, accent and delivery. Generate fresh speech for the scene, synchronized with the speaker's lips. Speak the specified dialogue verbatim in its original language, or improvise a short line in the scene's language if no dialogue is given. Do not replay the recording, its words or background sounds.\n"
	const picture = "Use <Picture 1> as the exact opening frame. Match the composition, camera angle, pose, facial features, hair, clothing, background, colors and lighting. Maintain the subject's identity throughout. Animate continuously from this frame, changing only what the scene calls for.\n"
	if withPicture {
		prompt = strings.ReplaceAll(prompt, miniMaxImageTag, miniMaxPictureTag)
		return picture + voice + prompt
	}
	return voice + prompt
}

func (r Request) miniMaxSharedPicture() bool {
	return len(r.ReferenceImages) == 1 && (r.VoiceReference != nil || r.Video.LongEnabled() && r.Video.Long.KeepReference)
}

type timelineSize struct {
	bytes   int
	markers int
}

// Check the actual UTF-8 size at admission, before queuing a job or loading
// models. Only the on-disk representation counts the NUL between windows.
func (v VideoOptions) pictureTimelineSize() (timelineSize, error) {
	var size timelineSize
	add := func(text string) {
		markers := strings.Count(text, miniMaxImageTag)
		size.markers += markers
		size.bytes += len(text) + markers*(len(miniMaxPictureTag)-len(miniMaxImageTag))
	}
	if v.WindowPrompts == nil {
		add(v.storyText())
		if size.bytes > miniMaxStoryBytes {
			return timelineSize{}, errors.New("o roteiro com as referências de imagem ultrapassa 16 KiB")
		}
		return size, nil
	}
	for i, text := range v.WindowPrompts {
		add(text)
		if size.bytes > miniMaxWindowPromptBytes {
			return timelineSize{}, fmt.Errorf("o roteiro com as referências de imagem ultrapassa 256 KiB na janela %d", i+1)
		}
	}
	size.bytes += max(0, len(v.WindowPrompts)-1)
	return size, nil
}

func (v VideoOptions) miniMaxTimeline(sharedPicture bool) (string, error) {
	var size timelineSize
	if sharedPicture {
		var err error
		size, err = v.pictureTimelineSize()
		if err != nil {
			return "", err
		}
	}
	// A shared picture is often mentioned only in the main prompt. In that
	// case no chapter needs a second search for a marker.
	if size.markers == 0 {
		if v.WindowPrompts != nil {
			return strings.Join(v.WindowPrompts, "\x00"), nil
		}
		return v.storyText(), nil
	}
	if v.WindowPrompts == nil {
		return strings.ReplaceAll(v.storyText(), miniMaxImageTag, miniMaxPictureTag), nil
	}
	// Write directly into the final buffer, without joining the original
	// script first or allocating a formatted string for each marker.
	var timeline strings.Builder
	timeline.Grow(size.bytes)
	for i, text := range v.WindowPrompts {
		if i > 0 {
			timeline.WriteByte(0)
		}
		for size.markers > 0 {
			part, rest, found := strings.Cut(text, miniMaxImageTag)
			if !found {
				break
			}
			timeline.WriteString(part)
			timeline.WriteString(miniMaxPictureTag)
			size.markers--
			text = rest
		}
		timeline.WriteString(text)
	}
	return timeline.String(), nil
}

// The main prompt is prepended to every H3 window. An instruction to restore
// the opening pose would fight the committed tail on each continuation.
// Only the runner copy is adapted. Keep the original text for history/retry.
func (r Request) miniMaxVideoPrompts() (string, string, error) {
	prompt := r.Prompt
	voiced, picture := r.VoiceReference != nil, len(r.ReferenceImages) == 1
	if !r.Video.LongEnabled() {
		if voiced {
			prompt = miniMaxVoicePrompt(prompt, picture)
		}
		return prompt, "", nil
	}
	shared := r.miniMaxSharedPicture()
	timeline, err := r.Video.miniMaxTimeline(shared)
	if err != nil {
		return "", "", err
	}
	if shared {
		prompt = strings.ReplaceAll(prompt, miniMaxImageTag, miniMaxPictureTag)
		prompt = "Use <Picture 1> as a consistent reference for subject identity, clothing, setting and lighting throughout the shot. Maintain continuous motion.\n" + prompt
	}
	if voiced {
		prompt = "<Audio 1>: keep the same speaker's timbre, accent and delivery throughout the continuous shot. Continue the scene's speech and pauses naturally. Speak the current dialogue verbatim in its original language, synchronized with lip movement. Do not replay the sample or previous lines.\n" + prompt
	}
	return prompt, timeline, nil
}

func MiniMaxVideoComponents() []Component {
	return MiniMaxVideoComponentsFor(MiniMaxVideoPackageID)
}

// The two packages differ only in their diffusion weights.
func MiniMaxVideoComponentsFor(recipe string) []Component {
	if !IsMiniMaxVideoRecipe(recipe) {
		return nil
	}
	const repo = "OliviaRossi/Minimax-H3-Sulphur3-10Erosmax-SingularityV2-TriPrism-TurboFusion"
	model := Component{Required: true, Role: "diffusion", Repo: repo, Revision: "8c7524855fce361ace889d80141945aa0e096465", Filename: "Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_pruned_w4a8_mixed.safetensors", Size: 12628159000, SHA256: "ec237d8f0ea5966a31491604b5f581ffc4dcfb9300f0934e5b30299f87fcc011"}
	if recipe == MiniMaxTinyPackageID {
		model = Component{Required: true, Role: "diffusion", Repo: repo, Revision: "fed198c7d052ee63f531205a93da9c5d6819466e", Filename: "Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_h3tiny17b_w4a8_mixed.safetensors", Size: 10864054296, SHA256: "3749372e7f2c248dc282b2396d0e79fb193237650cc5897c293a68e946fe6687"}
	}
	const vaeRepo = "Comfy-Org/MiniMax-H3"
	const vaeRevision = "4b53a35191437de05370da548e59aeabe2a5a09a"
	return []Component{
		model,
		miniMaxVideoEncoder(),
		{Required: true, Role: "vae", Repo: vaeRepo, Revision: vaeRevision, Filename: "vae/minimax_h3_video_vae_fp16.safetensors", Size: 5207808496, SHA256: "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"},
		{Required: true, Role: "audio_vae", Repo: vaeRepo, Revision: vaeRevision, Filename: "vae/minimax_h3_audio_vae_fp32.safetensors", Size: 605254808, SHA256: "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"},
	}
}

func SharedMiniMaxEncoder(modelsDir string) string {
	c := miniMaxVideoEncoder()
	return filepath.Join(modelsDir, MiniMaxH3RecipeID, c.Role, filepath.Base(c.Filename))
}

func InstallMiniMaxVideo(ctx context.Context, modelsDir string, p Profile, progress func(DownloadProgress)) (map[string]string, error) {
	files := MiniMaxVideoComponentsFor(p.MiniMaxVideoRecipe())
	if len(files) == 0 {
		return nil, errors.New("unknown MiniMax video package")
	}
	return downloadVideoPackage(ctx, modelsDir, p.MiniMaxVideoRecipe(), map[string]string{"diffusion": p.DiffusionModel, "text_encoder": p.TextEncoder, "vae": p.VAE, "audio_vae": p.AudioVAE}, files, downloadClient, "https://huggingface.co", progress)
}
