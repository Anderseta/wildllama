package imagegen

import (
	"context"
	"path/filepath"
)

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
