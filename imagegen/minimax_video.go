package imagegen

import (
	"context"
	"encoding/binary"
	"errors"
	"path/filepath"
)

// Accept only the canonical format produced by the desktop importer. Keeping
// the input bounded also bounds the number of audio tokens in every DiT step.
func validateVoiceReference(wav []byte) error {
	const bytesPerSecond = 32000 * 2
	n := len(wav) - 44
	le := binary.LittleEndian
	if n < bytesPerSecond || n > 10*bytesPerSecond || n%2 != 0 ||
		string(wav[:4]) != "RIFF" || le.Uint32(wav[4:]) != uint32(n+36) ||
		string(wav[8:16]) != "WAVEfmt " || le.Uint32(wav[16:]) != 16 ||
		le.Uint16(wav[20:]) != 1 || le.Uint16(wav[22:]) != 1 ||
		le.Uint32(wav[24:]) != 32000 || le.Uint32(wav[28:]) != bytesPerSecond ||
		le.Uint16(wav[32:]) != 2 || le.Uint16(wav[34:]) != 16 ||
		string(wav[36:40]) != "data" || le.Uint32(wav[40:]) != uint32(n) {
		return errors.New("amostra de voz inválida: use WAV PCM de 16 bits, mono, 32 kHz, de 1 a 10 segundos")
	}
	return nil
}

// Ref2VA and keyframe conditioning are mutually exclusive. Define each
// reference's role explicitly, leaving the user's original prompt in history.
func miniMaxVoicePrompt(prompt string, withPicture bool) string {
	const voice = "<Audio 1>: reference - use only the main speaker's voice timbre, accent and delivery. Generate fresh speech for the scene, synchronized with the speaker's lips. Speak the specified dialogue verbatim in its original language, or improvise a short line in the scene's language if no dialogue is given. Do not replay the recording, its words or background sounds.\n"
	const picture = "Use <Picture 1> as the exact opening frame. Match the composition, camera angle, pose, facial features, hair, clothing, background, colors and lighting. Maintain the subject's identity throughout. Animate continuously from this frame, changing only what the scene calls for.\n"
	if withPicture {
		prompt, _ = formatReferencePrompts("<Picture %d>", 1, prompt, "")
		return picture + voice + prompt
	}
	return voice + prompt
}

// Both modes share the same transformer, encoder and decoders.
func MiniMaxVideoComponents() []Component {
	const vaeRepo = "Comfy-Org/MiniMax-H3"
	const vaeRevision = "4b53a35191437de05370da548e59aeabe2a5a09a"
	return []Component{
		{Required: true, Role: "diffusion", Repo: "OliviaRossi/Minimax-H3-Sulphur3-10Erosmax-SingularityV2-TriPrism-TurboFusion", Revision: "8c7524855fce361ace889d80141945aa0e096465", Filename: "Sulphur3_10ErosMax_SingularityV2_TriPRISM_TurboFusion_realism_pruned_w4a8_mixed.safetensors", Size: 12628159000, SHA256: "ec237d8f0ea5966a31491604b5f581ffc4dcfb9300f0934e5b30299f87fcc011"},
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
	encoder := p.TextEncoder
	if encoder == "" {
		encoder = SharedMiniMaxEncoder(modelsDir)
	}
	return downloadVideoPackage(ctx, modelsDir, MiniMaxVideoPackageID, map[string]string{"diffusion": p.DiffusionModel, "text_encoder": encoder, "vae": p.VAE, "audio_vae": p.AudioVAE}, MiniMaxVideoComponents(), downloadClient, "https://huggingface.co", progress)
}
