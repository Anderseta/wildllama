package server

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
)

func (v *imageService) sourcePath(id string) string {
	return filepath.Join(v.root, "video-inputs", id+".webm")
}

func (s *Server) videoPrepareHandler(c *gin.Context) {
	n := c.Request.ContentLength
	if n < 1 || n > 16<<30 {
		c.JSON(413, gin.H{"error": "O vídeo deve ter até 16 GiB."})
		return
	}
	v := s.imageService()
	v.mu.Lock()
	if v.closed || v.videoPreparing {
		v.mu.Unlock()
		c.JSON(409, gin.H{"error": "Já há um vídeo em preparação ou o WildLlama está encerrando."})
		return
	}
	v.videoPreparing = true
	v.workers.Add(1)
	parent, reserve := v.ctx, v.config.MinFreeDiskMiB
	v.mu.Unlock()
	defer func() {
		v.mu.Lock()
		v.videoPreparing = false
		v.mu.Unlock()
		v.workers.Done()
	}()
	// A stalled upload or preview client must not block an explicit shutdown.
	// Join the callback before Gin can reuse its response writer.
	ctx, cancel := context.WithCancel(imagegen.WithDiskReserve(c.Request.Context(), reserve))
	defer cancel()
	body, controller := c.Request.Body, http.NewResponseController(c.Writer)
	done := make(chan struct{})
	stop := context.AfterFunc(parent, func() {
		defer close(done)
		cancel()
		_ = controller.SetReadDeadline(time.Now())
		_ = controller.SetWriteDeadline(time.Now())
		_ = body.Close()
	})
	defer func() {
		if !stop() {
			<-done
		}
	}()
	id := newImageID()
	dest := v.sourcePath(id)
	dir := filepath.Dir(dest)
	if err := os.MkdirAll(dir, 0700); err != nil {
		c.JSON(500, gin.H{"error": err.Error()})
		return
	}
	if err := imagegen.CheckDiskSpace(ctx, dir, n+(64<<20)); err != nil {
		c.JSON(507, gin.H{"error": err.Error()})
		return
	}
	f, err := os.CreateTemp(dir, "upload-")
	if err != nil {
		c.JSON(500, gin.H{"error": err.Error()})
		return
	}
	defer os.Remove(f.Name())
	_, err = io.CopyN(f, body, n)
	closed := f.Close()
	if err != nil || closed != nil {
		c.JSON(400, gin.H{"error": "Falha ao receber o vídeo."})
		return
	}
	c.Header("Content-Type", "application/x-ndjson")
	enc := json.NewEncoder(c.Writer)
	progress := func(p int) { _ = enc.Encode(gin.H{"progress": p}); c.Writer.Flush() }
	progress(0)
	meta, err := imagegen.PrepareVideoSource(ctx, f.Name(), dest, progress)
	meta.ID = id
	if err == nil {
		err = ctx.Err()
	}
	if err == nil {
		err = writeImageJSON(dest+".json", meta)
	}
	if err != nil {
		if !errors.Is(err, os.ErrExist) {
			os.Remove(dest)
		}
		_ = enc.Encode(gin.H{"error": err.Error()})
		return
	}
	if ctx.Err() != nil || enc.Encode(gin.H{"source": meta}) != nil {
		os.Remove(dest)
		os.Remove(dest + ".json")
	}
}

func (v *imageService) applyVideoSource(p *videoProfile, mode, id string, include bool) error {
	if mode != "i2v" || !imagegen.IsMiniMaxVideoRecipe(p.Recipe) || !imageSafeID(id) {
		return errors.New("selecione um vídeo para continuar no MiniMax")
	}
	if _, err := os.Lstat(v.sourcePath(id) + ".detached"); !os.IsNotExist(err) {
		return errors.New("vídeo removido. Selecione um novo arquivo")
	}
	meta, err := v.preparedVideoSource(id)
	if err != nil {
		return err
	}
	p.Width, p.Height = meta.Width, meta.Height
	return p.WithSource(meta, include)
}

// Detaching a draft blocks new requests, but an existing paused job keeps the
// original file. Validate that file and its metadata in both cases.
func (v *imageService) preparedVideoSource(id string) (imagegen.VideoSource, error) {
	var meta imagegen.VideoSource
	if !imageSafeID(id) {
		return meta, errors.New("identificador de vídeo inválido")
	}
	file := v.sourcePath(id)
	raw, err := os.ReadFile(file + ".json")
	info, e := os.Lstat(file)
	if err != nil || e != nil || !info.Mode().IsRegular() || info.Size() == 0 || json.Unmarshal(raw, &meta) != nil || meta.ID != id {
		return meta, errors.New("vídeo preparado indisponível. Selecione o arquivo novamente")
	}
	return meta, nil
}

func (v *imageService) releaseVideoSourceLocked(id string) {
	if !imageSafeID(id) || v.jobHistoryError != nil {
		return
	}
	f := v.sourcePath(id)
	for _, j := range v.jobs {
		if j.Video == nil || j.Video.History == nil || j.Video.History.ID != id {
			continue
		}
		if !imageTerminal(j.Status) || j.canResumeVideo() || (!j.HistoryCleared && j.PersistenceError != "" && j.videoCheckpointPath() != "") {
			return
		}
	}
	// A detached source may still be needed by a pending or paused request.
	if marker, err := os.Lstat(f + ".detached"); err != nil || !marker.Mode().IsRegular() || marker.Size() != 0 {
		return
	}
	v.videoHistoryCache.Forget(id)
	if err := os.Remove(f); err == nil || os.IsNotExist(err) {
		if err := os.Remove(f + ".json"); err == nil || os.IsNotExist(err) {
			os.Remove(f + ".detached")
		}
	}
}

// Recover only explicit detachments, after checkpoints have been discovered.
// An unmarked file may belong to a draft that was never submitted.
func (v *imageService) recoverDetachedVideoSources() {
	if v.jobHistoryError != nil || v.videoDeleteOpen {
		return
	}
	dir := filepath.Join(v.root, "video-inputs")
	if info, err := os.Lstat(dir); err != nil || !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
		return
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	for _, entry := range entries {
		if id, ok := strings.CutSuffix(entry.Name(), ".webm.detached"); ok {
			v.releaseVideoSourceLocked(id)
		}
	}
}

func (v *imageService) detachVideoSource(id string) error {
	v.videoSourceMu.Lock()
	defer v.videoSourceMu.Unlock()
	v.mu.Lock()
	defer v.mu.Unlock()
	f := v.sourcePath(id)
	if _, err := os.Stat(f + ".json"); err == nil {
		marker, err := os.OpenFile(f+".detached", os.O_CREATE|os.O_WRONLY|os.O_EXCL, 0600)
		if errors.Is(err, os.ErrExist) {
			// A repeated detach is idempotent. Don't overwrite a different file.
			if info, statErr := os.Lstat(f + ".detached"); statErr != nil || !info.Mode().IsRegular() || info.Size() != 0 {
				return err
			}
		} else if err != nil {
			return err
		} else if err := marker.Close(); err != nil {
			return err
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	v.releaseVideoSourceLocked(id)
	return nil
}

func (s *Server) videoSourceHandler(c *gin.Context) {
	v := s.imageService()
	id := c.Param("id")
	if !imageSafeID(id) {
		c.Status(400)
		return
	}
	f := v.sourcePath(id)
	if c.Request.Method == http.MethodDelete {
		if err := v.detachVideoSource(id); err != nil {
			c.JSON(500, gin.H{"error": err.Error()})
			return
		}
		c.Status(204)
		return
	}
	if _, err := os.Stat(f + ".json"); err != nil {
		c.Status(404)
		return
	}
	c.Header("Content-Type", "video/webm")
	c.Header("Cache-Control", "no-store")
	c.File(f)
}
