package server

import (
	"errors"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
)

func isVideoJob(job *imageJob) bool { return job.Kind == "video" || job.Kind == "video_install" }

func (s *Server) videoInstallHandler(c *gin.Context) {
	var req struct {
		RequestID string `json:"request_id"`
	}
	if !imageBind(c, &req) {
		return
	}
	if !imageSafeID(req.RequestID) {
		c.JSON(400, gin.H{"error": "missing or invalid request_id"})
		return
	}
	v := s.imageService()
	mode, recipe, ok := videoSelection(c)
	if !ok {
		return
	}
	if recipe == "" && mode != "i2v" {
		c.JSON(400, gin.H{"error": "the Wan download is for I2V"})
		return
	}
	packageID := imagegen.WanI2VPackageID
	if recipe != "" {
		packageID = recipe
	}
	p, err := v.loadVideoRecipe(mode, recipe)
	if err != nil {
		c.JSON(500, gin.H{"error": err.Error()})
		return
	}
	v.mu.Lock()
	cfg := cloneImageConfig(v.config)
	v.mu.Unlock()
	job, err := v.enqueue(&imageJob{Kind: "video_install", ModelID: packageID, RequestID: req.RequestID, Fingerprint: imageFingerprint([]string{packageID, req.RequestID}), Config: cfg, Profile: p.runtimeProfile(mode)})
	if err != nil {
		c.JSON(409, gin.H{"error": err.Error()})
		return
	}
	v.writeJob(c, 202, job)
}

func (v *imageService) installVideoPackage(job *imageJob) error {
	p := job.Profile.Profile
	report := func(progress imagegen.DownloadProgress) { v.updateDownload(job, progress) }
	var paths map[string]string
	var err error
	if p.IsMiniMaxVideo() {
		paths, err = imagegen.InstallMiniMaxVideo(job.ctx, job.Config.ModelsDir, p, report)
	} else {
		paths, err = imagegen.InstallWanI2V(job.ctx, job.Config.ModelsDir, map[string]string{
			"diffusion": p.DiffusionModel, "text_encoder": p.TextEncoder, "vae": p.VAE, "vision_encoder": p.VisionEncoder, "wan_vocabulary": p.Tokenizer,
		}, report)
	}
	if err != nil {
		return err
	}
	return v.applyVideoPackage(job, paths)
}

func (v *imageService) applyVideoPackage(job *imageJob, paths map[string]string) error {
	p := job.Profile.Profile
	recipe := ""
	if p.IsMiniMaxVideo() {
		recipe = imagegen.MiniMaxVideoPackageID
	}
	v.videoProfileMu.Lock()
	defer v.videoProfileMu.Unlock()
	if err := job.ctx.Err(); err != nil {
		return err
	}
	latest, err := v.loadVideoRecipe("i2v", recipe)
	if err != nil {
		return err
	}
	saved := latest.runtimeProfile("i2v").Profile
	if saved.DiffusionModel != p.DiffusionModel || saved.TextEncoder != p.TextEncoder || saved.VisionEncoder != p.VisionEncoder || saved.Tokenizer != p.Tokenizer || saved.VAE != p.VAE || saved.AudioVAE != p.AudioVAE {
		return errors.New("Pacote baixado. Os componentes do perfil foram editados durante o download. Clique em baixar novamente para aplicar os arquivos verificados.")
	}
	latest.Diffusion, latest.Encoder, latest.VAE = paths["diffusion"], paths["text_encoder"], paths["vae"]
	if p.IsMiniMaxVideo() {
		latest.AudioVAE = paths["audio_vae"]
	} else {
		latest.Vision, latest.Vocabulary = paths["vision_encoder"], paths["wan_vocabulary"]
	}
	return writeImageJSON(v.videoProfilePath("i2v", recipe), latest)
}
