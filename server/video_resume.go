package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
	"github.com/ollama/ollama/internal/filesnapshot"
)

func (j *imageJob) videoCheckpointPath() string {
	if j.Video == nil || j.Generation == nil || (j.Generation.Profile.ModelID != imagegen.WanRapidI2V && !(j.Generation.Profile.IsMiniMaxVideo() && j.Video.LongResume())) || !imageSafeID(j.ID) || !filepath.IsAbs(j.VideoWorkDir) {
		return ""
	}
	return filepath.Join(j.VideoWorkDir, "video-checkpoints", j.ID+".wanstep")
}

func (j *imageJob) latentSize() int64 {
	p := j.Generation.Profile
	if j.Video.LongEnabled() {
		return j.Video.LongLatentBytes(p.Width, p.Height)
	}
	return imagegen.WanLatentBytes(p.Width, p.Height, j.Video.Frames)
}

func (j *imageJob) resumableStep() int {
	if j.executing || !imageTerminal(j.Status) || j.HistoryCleared || j.VideoFile != nil {
		return 0
	}
	return max(j.diskStep, j.checkpoint.Step())
}

func (j *imageJob) canResumeVideo() bool {
	if j.resumableStep() > 0 {
		return true
	}
	// A storage failure at startup must not evict a saved attempt or free
	// its inputs. resumeVideo rechecks the file before accepting a retry.
	retry := j.Status == "paused" || (j.unreadableStep && imageTerminal(j.Status))
	return retry && !j.executing && !j.HistoryCleared && j.VideoFile == nil && j.videoCheckpointPath() != ""
}

// Publication can hide resume controls while the output is still unverified.
// A cancelled retry also owns its inputs until its terminal state is durable.
func (j *imageJob) needsVideoInputs() bool {
	return j.canResumeVideo() || j.VideoRecordPending || j.recoveryReadError != nil ||
		(j.historyPending && j.ResumeFromStart)
}

func (j *imageJob) finishVideoInterruption(shutdown bool) {
	pause := j.pauseRequested || shutdown && j.Phase != "cancelling"
	if pause && j.VideoFile == nil && j.videoCheckpointPath() != "" {
		// Before the first commit there is still a valid original request,
		// including its resolved seed. Never invent a completed step.
		j.markVideoPaused()
		return
	}
	j.Status, j.Phase = "cancelled", "cancelled"
	j.Progress.VideoETASeconds = 0
}

// Automatic pauses can bypass the live pause handler on shutdown or restart.
func (j *imageJob) markVideoPaused() {
	j.Status, j.Error = "paused", ""
	j.stopMediaProgress("paused")
}

func (s *Server) videoPauseHandler(c *gin.Context) {
	v := s.imageService()
	v.mu.Lock()
	for _, job := range v.jobs {
		if job.ID != c.Param("id") || job.Kind != "video" || job.HistoryCleared {
			continue
		}
		if (job.Status == "running" || job.Status == "queued") && job.cancel != nil && job.ctx != nil && job.VideoFile == nil && job.videoCheckpointPath() != "" && !job.pauseRequested && job.ctx.Err() == nil {
			job.pauseRequested = true
			job.cancel()
			if job.Status == "queued" {
				now := time.Now().UTC()
				job.FinishedAt = &now
				job.finishVideoInterruption(false)
				v.compactImageQueueLocked()
				v.persistImageJobStateLocked(job)
			} else {
				job.stopMediaProgress("pausing")
			}
		} else if job.Status == "paused" && job.pauseRequested && job.PersistenceError != "" {
			// A queued pause has no worker left to retry a failed history write.
			v.persistImageJobStateLocked(job)
		} else if job.Status != "paused" && (!job.pauseRequested || imageTerminal(job.Status)) {
			v.mu.Unlock()
			c.JSON(409, gin.H{"error": "Este vídeo não está em geração com retomada habilitada."})
			return
		}
		result := cloneImageJobLocked(job)
		v.mu.Unlock()
		if result.Status == "paused" && result.PersistenceError != "" {
			c.JSON(500, gin.H{"error": "O vídeo foi pausado, mas o estado não foi salvo: " + result.PersistenceError, "job": result})
			return
		}
		c.JSON(202, gin.H{"job": result})
		return
	}
	v.mu.Unlock()
	c.JSON(404, gin.H{"error": "Vídeo não encontrado."})
}

// A draft is mutable. Bind each resumable video to its own validated sample,
// never to whichever audio is currently selected in the desktop editor.
func videoVoiceDigest(wav []byte) string {
	sum := sha256.Sum256(wav)
	return hex.EncodeToString(sum[:])
}

func (j *imageJob) resumeVoice() ([]byte, error) {
	if j.VoiceDigest == "" {
		return nil, nil
	}
	if j.voiceReference != nil {
		if videoVoiceDigest(j.voiceReference) != j.VoiceDigest {
			return nil, errors.New("amostra de voz de retomada inconsistente")
		}
		return j.voiceReference, nil
	}
	path := j.videoCheckpointPath()
	if path == "" {
		return nil, errors.New("local de retomada indisponível")
	}
	return j.readStoredVoice(path+".voice", true)
}

// Only a manual resume needs the entire sample. Check the digest at startup
// and compare to a validated RAM copy on pause or shutdown in bounded chunks.
func (j *imageJob) readStoredVoice(path string, load bool) ([]byte, error) {
	info, err := os.Lstat(path)
	if err != nil || !info.Mode().IsRegular() || info.Size() <= 0 || info.Size() > imagegen.MaxVideoVoiceBytes {
		return nil, errors.New("amostra de voz original indisponível")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, errors.New("amostra de voz original indisponível")
	}
	defer f.Close()
	opened, err := f.Stat()
	if err != nil || !filesnapshot.Same(opened, info) {
		return nil, errors.New("falha ao ler a amostra de voz original")
	}
	sample := j.voiceReference
	mismatch := errors.New("a amostra de voz salva não corresponde a este vídeo")
	if sample == nil && !load {
		h := sha256.New()
		n, err := io.Copy(h, io.LimitReader(f, opened.Size()))
		if err != nil || n != opened.Size() || hex.EncodeToString(h.Sum(nil)) != j.VoiceDigest {
			return nil, mismatch
		}
	} else if sample == nil {
		sample = make([]byte, opened.Size())
		if _, err := io.ReadFull(f, sample); err != nil || videoVoiceDigest(sample) != j.VoiceDigest {
			return nil, mismatch
		}
	} else {
		if int64(len(sample)) != opened.Size() {
			return nil, mismatch
		}
		buf := make([]byte, min(len(sample), 32<<10))
		for remaining := sample; len(remaining) > 0; {
			chunk := buf[:min(len(buf), len(remaining))]
			if _, err := io.ReadFull(f, chunk); err != nil || !bytes.Equal(chunk, remaining[:len(chunk)]) {
				return nil, mismatch
			}
			remaining = remaining[len(chunk):]
		}
	}
	if current, err := os.Lstat(path); err != nil || !filesnapshot.Same(opened, current) {
		return nil, mismatch
	}
	return sample, nil
}

// Pausing and shutdown cancel the job before its last write. Keep the
// configured disk reserve even though cancellation must not abort the save.
func (j *imageJob) checkResumeWrite(path string, incoming int64) error {
	if path == "" {
		return errors.New("local de retomada indisponível")
	}
	if err := imageWriteAllowed(filepath.Dir(path)); err != nil {
		return err
	}
	ctx := imagegen.WithDiskReserve(context.Background(), j.Config.MinFreeDiskMiB)
	return imagegen.CheckDiskSpace(ctx, path, incoming)
}

const resumeVoiceErrorPrefix = "Não foi possível guardar a voz para retomada: "

func (j *imageJob) saveResumeVoice() error {
	if j.VoiceDigest == "" || j.voiceReference == nil {
		return nil
	}
	return j.saveVoiceWithCheckpointReserve(j.videoCheckpointPath(), 0)
}

// The voice and checkpoint share a directory. Reserve space for the two
// writes together, counting the voice only if it needs to be replaced.
func (j *imageJob) saveVoiceWithCheckpointReserve(path string, checkpointBytes int64) error {
	if path == "" || j.voiceReference == nil || videoVoiceDigest(j.voiceReference) != j.VoiceDigest {
		return errors.New("amostra de voz de retomada inconsistente")
	}
	if _, err := j.readStoredVoice(path+".voice", false); err == nil {
		if checkpointBytes > 0 {
			return j.checkResumeWrite(path, checkpointBytes)
		}
		return nil
	}
	if err := j.checkResumeWrite(path, checkpointBytes+int64(len(j.voiceReference))); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		return err
	}
	f, err := os.OpenFile(path+".voice.partial", os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	_, err = f.Write(j.voiceReference)
	return filesnapshot.CommitPartial(f, path+".voice", int64(len(j.voiceReference)), err)
}

func (j *imageJob) savedVideoStep() (int, error) {
	p := j.Generation.Profile
	seed := int64(-1)
	if p.Seed != nil {
		seed = *p.Seed
	}
	return imagegen.SavedVideoStepForSeed(j.videoCheckpointPath(), j.latentSize(), j.Video.CheckpointUnits(p.Steps), seed)
}

func (j *imageJob) discoverSavedStep() {
	path := j.videoCheckpointPath()
	// A pending clear is handled by scrubDeletedVideoHistory after the
	// deletion journal closes. It removes the partials and final files.
	if path == "" || j.pendingVideoCleanup() {
		return
	}
	if (j.VideoRecordPending || j.recoveryReadError != nil) && !j.HistoryCleared {
		return
	}
	if j.HistoryCleared || j.VideoFile != nil || j.Status == "completed" {
		// Finish an explicit discard or publication interrupted just after the
		// history was committed. This job ID uniquely owns its file.
		if err := j.dropVideoCheckpoint(); err != nil {
			j.PersistenceError = err.Error()
		}
		return
	}
	if j.Status == "interrupted" || j.Status == "paused" || j.Status == "failed" || j.Status == "cancelled" {
		if err := removeCheckpointPartials(path); err != nil {
			j.PersistenceError = err.Error()
		}
	}
	n, err := j.savedVideoStep()
	j.unreadableStep = err != nil && (j.CheckpointStep > 0 || !errors.Is(err, os.ErrNotExist))
	if j.unreadableStep {
		j.PersistenceError = err.Error()
	}
	j.diskStep = n
	if n > 0 {
		j.CheckpointStep, j.ResumeFromStart = n, false
	}
	// A previously paused request can be requeued before its first step.
	// Keep its inputs even if power fails while it waits for the worker.
	// Never silently replace a missing or damaged committed step with zero.
	preserveRetry := j.ResumeFromStart || j.unreadableStep
	// The first durable write can be the voice alone, before either the
	// first checkpoint or the paused history is committed. Recover a manual
	// retry only when the sidecar belongs to this exact request.
	if j.Status == "interrupted" && !preserveRetry && n == 0 && j.Video.LongResume() && j.VoiceDigest != "" {
		if _, err := j.readStoredVoice(path+".voice", false); err == nil {
			j.ResumeFromStart, preserveRetry = true, true
		}
	}
	if j.Status == "interrupted" && (preserveRetry || n > 0 && j.Video.LongResume()) {
		j.markVideoPaused()
	}
	j.releaseAbandonedResumeVoice()
}

// Pausing before the first step saves a voice sample without a checkpoint.
// If the retry ends before producing a step, release that sample only after
// the terminal state is durable. Startup retries interrupted cleanup.
func (j *imageJob) releaseAbandonedResumeVoice() {
	if !j.ResumeFromStart || (j.Status != "cancelled" && j.Status != "failed") ||
		j.historyPending || j.VideoRecordPending || j.canResumeVideo() {
		return
	}
	if path := j.videoCheckpointPath(); path != "" {
		if err := os.Remove(path + ".voice"); err != nil && !errors.Is(err, os.ErrNotExist) {
			if j.PersistenceError != "" {
				j.PersistenceError += "; "
			}
			j.PersistenceError += "Não foi possível remover a voz de retomada: " + err.Error()
		}
	}
}

func removeCheckpointPartials(path string) error {
	var failures error
	for _, file := range []string{path + ".partial", path + ".voice.partial"} {
		if err := os.Remove(file); err != nil && !errors.Is(err, os.ErrNotExist) {
			failures = errors.Join(failures, err)
		}
	}
	return failures
}

func (j *imageJob) dropVideoCheckpoint() error {
	j.checkpoint.Close()
	j.checkpoint = nil
	j.voiceReference, j.VoiceDigest = nil, ""
	j.diskStep = 0
	j.CheckpointStep, j.ResumeFromStart, j.unreadableStep = 0, false, false
	j.CheckpointError = ""
	var failures error
	if path := j.videoCheckpointPath(); path != "" {
		failures = removeCheckpointPartials(path)
		for _, file := range []string{path + ".voice", path} {
			if err := os.Remove(file); err != nil && !errors.Is(err, os.ErrNotExist) {
				failures = errors.Join(failures, err)
			}
		}
	}
	return failures
}

// Only the GPU worker loads saved steps, so queued or duplicate requests do not
// allocate checkpoint RAM or hold up unrelated media operations.
func (v *imageService) prepareVideoCheckpoint(job *imageJob) (*imagegen.VideoCheckpoint, error) {
	v.mu.Lock()
	if err := job.ctx.Err(); err != nil {
		v.mu.Unlock()
		return nil, err
	}
	if !job.isResume || job.diskStep <= job.checkpoint.Step() {
		if job.checkpoint == nil {
			job.checkpoint = &imagegen.VideoCheckpoint{}
		}
		checkpoint := job.checkpoint
		v.mu.Unlock()
		return checkpoint, nil
	}
	path, size, steps := job.videoCheckpointPath(), job.latentSize(), job.Video.CheckpointUnits(job.Generation.Profile.Steps)
	diskStep, expectedSeed := job.diskStep, int64(-1)
	if seed := job.Generation.Profile.Seed; seed != nil {
		expectedSeed = *seed
	}
	v.mu.Unlock()

	loaded, loadErr := imagegen.LoadVideoCheckpointForJob(job.ctx, path, size, steps, diskStep, expectedSeed)
	v.mu.Lock()
	if err := job.ctx.Err(); err != nil {
		v.mu.Unlock()
		loaded.Close()
		return nil, err
	}
	if loadErr != nil {
		v.mu.Unlock()
		return nil, fmt.Errorf("não foi possível carregar o passo salvo para retomar o vídeo: %w", loadErr)
	}
	// CRC protects the file itself, not its association with this job. Reject
	// a valid but different checkpoint copied over the file after discovery.
	seed := job.Generation.Profile.Seed
	if loaded.Step() != job.diskStep || seed != nil && *seed >= 0 && loaded.Seed() != *seed {
		v.mu.Unlock()
		loaded.Close()
		return nil, errors.New("o passo salvo ou a seed não corresponde à geração original")
	}
	previous := job.checkpoint
	job.checkpoint = loaded
	v.mu.Unlock()
	previous.Close()
	return loaded, nil
}

// One writer per running long video. No filesystem operations hold v.mu.
// The engine joins this writer before completing, retrying or dropping the
// mapping. Only successful replacements advance the public disk counter.
func (v *imageService) longVideoSaver(job *imageJob) func(*imagegen.VideoCheckpoint) {
	v.mu.Lock()
	original := *job
	v.mu.Unlock()
	path := original.videoCheckpointPath()
	checkpointBytes := original.latentSize() + 32
	units := original.Video.CheckpointUnits(original.Generation.Profile.Steps)
	voiceReady := original.VoiceDigest == ""
	last := original.diskStep
	return func(cp *imagegen.VideoCheckpoint) {
		if cp.Step() <= last {
			return
		}
		var err error
		if voiceReady {
			err = original.checkResumeWrite(path, checkpointBytes)
		} else {
			err = original.saveVoiceWithCheckpointReserve(path, checkpointBytes)
			voiceReady = err == nil
		}
		var saved int
		if err == nil {
			saved, err = cp.SaveLatest(path, units)
		}
		v.mu.Lock()
		defer v.mu.Unlock()
		if err != nil {
			job.CheckpointError = "Não foi possível atualizar a retomada no disco. A geração continua. " + err.Error()
			return
		}
		last, job.diskStep, job.CheckpointError = saved, saved, ""
		job.CheckpointStep, job.ResumeFromStart = job.diskStep, false
	}
}

// A paused or failed long video can otherwise pin two latent slots (up to
// 256 MiB) for the rest of the session, even after the writer saved them.
// The worker still owns the job, but the child and its writer have exited.
// Check the file without holding the queue mutex. On failure, keep the only
// known-good copy for another attempt or for shutdown recovery.
func (v *imageService) releaseSavedVideoCheckpoint(job *imageJob) {
	v.mu.Lock()
	cp := job.checkpoint
	if v.closed || cp.Step() == 0 || cp.Step() != job.diskStep {
		v.mu.Unlock()
		return
	}
	path, size, steps := job.videoCheckpointPath(), job.latentSize(), job.Video.CheckpointUnits(job.Generation.Profile.Steps)
	v.mu.Unlock()

	// The writer saves the voice once, possibly hours before the last unit.
	// Repair a lost sample before publishing the pause. A failed voice write
	// only needs the original sample in RAM, not both latent slots.
	voiceErr := job.saveResumeVoice()
	err := cp.VerifySaved(path, size, steps)
	v.mu.Lock()
	defer v.mu.Unlock()
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			job.diskStep = 0
		}
		job.CheckpointError = "O passo foi preservado na RAM. " + err.Error()
		return
	}
	cp.Close()
	job.checkpoint = nil
	if voiceErr != nil {
		job.CheckpointError = "A voz de retomada foi preservada na RAM. " + voiceErr.Error()
	}
}

// Called on shutdown after all workers join. Also covers short clips, pauses
// before the first commit and any last long-video unit that failed to flush.
func (v *imageService) saveVideoCheckpoints() error {
	v.mu.Lock()
	defer v.mu.Unlock()
	var failures error
	var pending []*imageJob
	for _, job := range v.jobs {
		// A prior shutdown may have saved the pause but failed to save
		// its voice. Only a live sample can repair that diagnostic.
		retryVoice := job.voiceReference != nil && strings.HasPrefix(job.PersistenceError, resumeVoiceErrorPrefix)
		retryHistory := imageTerminal(job.Status) && (job.historyPending || retryVoice)
		if retryHistory {
			job.PersistenceError, job.historyWriteError = "", ""
			pending = append(pending, job)
		}
		if !job.canResumeVideo() && !job.VideoRecordPending {
			continue
		}
		if err := job.saveResumeVoice(); err != nil {
			if retryHistory {
				job.PersistenceError = resumeVoiceErrorPrefix + err.Error()
			}
			failures = errors.Join(failures, fmt.Errorf("salvar a voz de retomada: %w", err))
			continue
		}
		n := job.checkpoint.Step()
		path := job.videoCheckpointPath()
		if n > 0 && n == job.diskStep {
			// The file may have disappeared since the asynchronous writer
			// acknowledged it. Never free the sole surviving copy on shutdown.
			err := job.checkpoint.VerifySaved(path, job.latentSize(), job.Video.CheckpointUnits(job.Generation.Profile.Steps))
			if errors.Is(err, os.ErrNotExist) {
				job.diskStep = 0
			} else if err != nil {
				failures = errors.Join(failures, fmt.Errorf("verificar o passo salvo do vídeo: %w", err))
				continue
			}
		}
		if n > job.diskStep {
			if err := job.checkResumeWrite(path, job.latentSize()+32); err != nil {
				failures = errors.Join(failures, err)
				continue
			}
			if err := job.checkpoint.Save(path); err != nil {
				failures = errors.Join(failures, err)
				continue
			}
			job.diskStep = n
			job.CheckpointStep, job.ResumeFromStart = n, false
			job.CheckpointError = ""
		}
		job.checkpoint.Close()
		job.checkpoint = nil
	}
	// A failed checkpoint must not strand unrelated pauses or cancellations.
	// Try the shared snapshot once, then every independent record if needed.
	if len(pending) > 0 {
		err := v.persistJobsLocked()
		for _, job := range pending {
			v.finishImageJobWriteLocked(job, err)
			if job.historyPending {
				failures = errors.Join(failures, fmt.Errorf("não foi possível salvar o histórico de mídia (%s): %s", job.ID, job.PersistenceError))
			}
		}
	}
	return failures
}

func (s *Server) videoShutdownHandler(c *gin.Context) {
	host, _, err := net.SplitHostPort(c.Request.RemoteAddr)
	if err != nil || !net.ParseIP(host).IsLoopback() {
		c.JSON(http.StatusForbidden, gin.H{"error": "somente encerramento local"})
		return
	}
	ticket := c.GetHeader("X-Wildgoose-Shutdown")
	if ticket != "" && !imageSafeID(ticket) {
		c.JSON(400, gin.H{"error": "identificador de encerramento inválido"})
		return
	}
	if c.Request.URL.Path == "/api/videos/abort-shutdown" {
		c.JSON(200, gin.H{"reopened": s.imageService().abortMediaShutdown(ticket)})
		return
	}
	if err := s.imageService().prepareDesktopShutdown(c.Request.Context(), c.GetHeader("X-Wildgoose-Idle-Only") == "1", ticket); err != nil {
		if c.Request.Context().Err() != nil {
			return
		}
		if errors.Is(err, errMediaBusy) {
			c.JSON(http.StatusConflict, gin.H{"error": err.Error(), "code": "media_busy"})
			return
		}
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	receipt := gin.H{"saved": true}
	if ticket != "" {
		receipt["ticket"] = ticket
	}
	c.JSON(http.StatusOK, receipt)
}

func (s *Server) videoResumeHandler(c *gin.Context) {
	ctx := c.Request.Context()
	status, result := s.imageService().resumeVideoContext(ctx, c.Param("id"))
	if ctx.Err() != nil {
		return
	}
	c.JSON(status, result)
}

func (v *imageService) resumeVideo(id string) (int, gin.H) {
	return v.resumeVideoContext(context.Background(), id)
}

func (v *imageService) resumeVideoContext(ctx context.Context, id string) (int, gin.H) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if ctx.Err() != nil {
		return http.StatusRequestTimeout, nil
	}
	if v.jobHistoryError != nil {
		return 500, gin.H{"error": v.jobHistoryError.Error()}
	}
	for i, job := range v.jobs {
		if job.ID != id || job.Video == nil {
			continue
		}
		if v.closed {
			return 409, gin.H{"error": "O Wildllama está encerrando."}
		}
		if !imageTerminal(job.Status) && job.isResume {
			// A repeated resume only returns the existing job. Like the
			// queue snapshot, it can be read without a live worker context.
			if job.pauseRequested || (job.ctx != nil && job.ctx.Err() != nil) {
				return 409, gin.H{"error": "Aguarde a conclusão da pausa ou do cancelamento para retomar o vídeo."}
			}
			return 202, gin.H{"job": cloneImageJobLocked(job)}
		}
		if !job.canResumeVideo() {
			return 409, gin.H{"error": "Nenhum passo completo disponível para retomar."}
		}
		if len(v.queue) == cap(v.queue) {
			v.compactImageQueueLocked()
			if len(v.queue) == cap(v.queue) {
				return 409, gin.H{"error": errImageGPUQueueFull.Error()}
			}
		}
		profile := job.Generation.Profile
		if history := job.Video.History; history != nil {
			// A failed resume must not replace a paused job, unload the current
			// text model or release a detached clip still owned by the pause.
			meta, err := v.preparedVideoSource(history.ID)
			if err != nil {
				return 409, gin.H{"error": err.Error()}
			}
			if meta.Width != profile.Width || meta.Height != profile.Height || meta.Frames != history.Frames {
				return 409, gin.H{"error": "O vídeo preparado não corresponde à referência original."}
			}
		} else if !profile.IsMiniMaxVideoT2V() {
			frame, ok := v.liveImageAssetLocked(job.ParentAssetID)
			if !ok {
				return 409, gin.H{"error": "A imagem de referência original está indisponível."}
			}
			f, err := openImageAsset(frame)
			if err != nil {
				return 409, gin.H{"error": "A imagem de referência original está indisponível."}
			}
			f.Close()
		}
		next := *job
		// A checkpoint can reappear after startup. Before starting at zero,
		// check its header just as for a known disk step. Only the worker
		// loads and validates the payload.
		ramStep := job.checkpoint.Step()
		if ramStep == 0 || job.unreadableStep || job.diskStep > ramStep {
			n, err := job.savedVideoStep()
			expected := job.unreadableStep || job.diskStep > 0 || job.CheckpointStep > 0
			if err != nil && (expected || !errors.Is(err, os.ErrNotExist)) {
				return 409, gin.H{"error": "Não foi possível ler o passo salvo para retomar o vídeo: " + err.Error()}
			}
			if job.diskStep > 0 && n != job.diskStep {
				return 409, gin.H{"error": "O passo salvo não corresponde à geração original."}
			}
			next.diskStep, next.unreadableStep = n, false
		}
		next.Config = videoJobConfig(v.config)
		// A queued retry can outlive this process. Repair a lost voice file
		// before publishing a restartable request. A RAM-only checkpoint
		// remains usable even while storage is unavailable.
		if next.voiceReference != nil && next.VoiceDigest != "" && (next.diskStep > 0 || next.checkpoint.Step() == 0) {
			if err := next.saveResumeVoice(); err != nil {
				return 409, gin.H{"error": resumeVoiceErrorPrefix + err.Error()}
			}
		} else {
			sample, err := job.resumeVoice()
			if err != nil {
				return 409, gin.H{"error": err.Error()}
			}
			next.voiceReference = sample
		}
		// Admission can wait on source and checkpoint I/O. Once the retry
		// commits, its lifetime belongs to the service, not the HTTP client.
		if ctx.Err() != nil {
			return http.StatusRequestTimeout, nil
		}
		next.pauseRequested = false
		next.Config.WorkDir = job.VideoWorkDir
		next.Config.OutputDir = filepath.Join(next.Config.OutputDir, "videos")
		next.Profile = job.Generation.Profile
		next.Request = imageJobRequest{RequestID: job.RequestID, Prompt: job.Generation.UserPrompt, NegativePrompt: job.Generation.UserNegativePrompt, InputAssetID: job.ParentAssetID}
		next.Status, next.Phase = "queued", "queued"
		next.Error, next.PersistenceError, next.VideoMemoryIssue = "", "", ""
		next.CheckpointError = ""
		next.RestoreErrors = nil
		next.PriorVideoSeconds = job.cumulativeVideoSeconds()
		queued := time.Now().UTC()
		next.RequeuedAt = &queued
		next.StartedAt, next.FinishedAt, next.Timings = nil, nil, nil
		next.EffectiveMode, next.ComputeBackend, next.RAMOffload = "", "", false
		next.Memory = nil
		next.Progress = imageProgress{}
		next.isResume = true
		next.CheckpointStep = max(next.diskStep, next.checkpoint.Step())
		next.ResumeFromStart = next.CheckpointStep == 0
		next.ctx, next.cancel = context.WithCancel(v.ctx)
		next.ctx = imagegen.WithDiskReserve(next.ctx, next.Config.MinFreeDiskMiB)
		v.jobs[i] = &next
		if err := v.persistJobsLocked(); err != nil {
			next.cancel()
			v.jobs[i] = job
			return 500, gin.H{"error": err.Error()}
		}
		// Resumes reuse the same ID. The old terminal record must not
		// override this attempt if the server restarts while it is queued.
		_ = os.Remove(filepath.Join(v.root, "job-state", next.ID+".json"))
		if !v.workerStarted {
			v.workerStarted = true
			v.workers.Add(1)
			go func() { defer v.workers.Done(); v.work() }()
		}
		v.queue <- &next
		v.notifyImageQueueLocked()
		return 202, gin.H{"job": cloneImageJobLocked(&next)}
	}
	return 404, gin.H{"error": "Vídeo não encontrado."}
}
