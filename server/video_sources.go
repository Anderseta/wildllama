package server

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"sync"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
)

// Process a single transcode at a time. Uploads and playback never buffer
// complete videos in the Go or Electron heaps.
var videoPreparing sync.Mutex

func (v *imageService) sourcePath(id string) string {
	return filepath.Join(v.root, "video-inputs", id+".webm")
}

func (s *Server) videoPrepareHandler(c *gin.Context) {
	n := c.Request.ContentLength
	if n < 1 || n > 16<<30 {
		c.JSON(413, gin.H{"error": "O vídeo deve ter até 16 GiB."})
		return
	}
	if !videoPreparing.TryLock() {
		c.JSON(409, gin.H{"error": "Já há um vídeo em preparação."})
		return
	}
	defer videoPreparing.Unlock()
	v := s.imageService()
	id := newImageID()
	dest := v.sourcePath(id)
	dir := filepath.Dir(dest)
	if err := os.MkdirAll(dir, 0700); err != nil {
		c.JSON(500, gin.H{"error": err.Error()})
		return
	}
	v.mu.Lock()
	ctx := imagegen.WithDiskReserve(c.Request.Context(), v.config.MinFreeDiskMiB)
	v.mu.Unlock()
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
	_, err = io.CopyN(f, c.Request.Body, n)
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
	if enc.Encode(gin.H{"source": meta}) != nil {
		os.Remove(dest)
		os.Remove(dest + ".json")
	}
}

func (v *imageService) applyVideoSource(p *videoProfile, mode, id string, include bool) error {
	if mode != "i2v" || p.Recipe != imagegen.MiniMaxVideoPackageID || !imageSafeID(id) {
		return errors.New("selecione um vídeo para continuar no MiniMax")
	}
	file := v.sourcePath(id)
	if _, err := os.Stat(file + ".detached"); err == nil {
		return errors.New("vídeo removido. Selecione um novo arquivo")
	}
	raw, err := os.ReadFile(file + ".json")
	info, e := os.Lstat(file)
	var meta imagegen.VideoSource
	if err != nil || e != nil || !info.Mode().IsRegular() || json.Unmarshal(raw, &meta) != nil || meta.ID != id {
		return errors.New("vídeo preparado indisponível. Selecione o arquivo novamente")
	}
	p.Width, p.Height = meta.Width, meta.Height
	return p.WithSource(meta, include)
}

func (v *imageService) releaseVideoSourceLocked(id string) {
	if !imageSafeID(id) {
		return
	}
	f := v.sourcePath(id)
	for _, j := range v.jobs {
		if j.Video != nil && j.Video.History != nil && j.Video.History.ID == id && (!imageTerminal(j.Status) || j.canResumeVideo()) {
			return
		}
	}
	// A detached source may still be needed by a pending or paused request.
	if _, err := os.Stat(f + ".detached"); err != nil {
		return
	}
	v.videoHistoryCache.Forget(id)
	if err := os.Remove(f); err == nil || os.IsNotExist(err) {
		os.Remove(f + ".json")
		os.Remove(f + ".detached")
	}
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
		v.videoSourceMu.Lock()
		defer v.videoSourceMu.Unlock()
		v.mu.Lock()
		defer v.mu.Unlock()
		if _, err := os.Stat(f + ".json"); err == nil {
			if err := os.WriteFile(f+".detached", nil, 0600); err != nil {
				c.JSON(500, gin.H{"error": err.Error()})
				return
			}
			v.releaseVideoSourceLocked(id)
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
