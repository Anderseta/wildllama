package server

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
	"github.com/ollama/ollama/internal/filesnapshot"
)

func (v *imageService) sourcePath(id string) string {
	return filepath.Join(v.root, "video-inputs", id+".webm")
}

// Stamp the prepared copy, not the user's original. Older drafts have only
// the embedded fields and remain readable. Nothing extra goes over the wire.
type storedVideoSource struct {
	imagegen.VideoSource
	Bytes      int64 `json:"bytes,omitempty"`
	ModifiedNS int64 `json:"modified_ns,omitempty"`
}

// This service accepts a single preparation at a time. Renew the deadline
// while bytes arrive rather than imposing a total limit on large transfers.
func receiveVideoUpload(ctx context.Context, controller *http.ResponseController, body io.Reader, f *os.File, size int64) error {
	src := &uploadReader{ctx: ctx, controller: controller, body: body, remaining: size}
	dir := filepath.Dir(f.Name())
	checkAt := size - 128<<20
	// Coalesce short network reads into one write per block. Keep the
	// cancellation and idle deadline checks on every read, including the last.
	buf := make([]byte, 0, min(size, 128<<10))
	for src.remaining > 0 {
		n, err := src.Read(buf[len(buf):cap(buf)])
		if err != nil && !(errors.Is(err, io.EOF) && src.remaining == 0) {
			return err
		}
		buf = buf[:len(buf)+n]
		if len(buf) < cap(buf) && src.remaining > 0 {
			continue
		}
		if _, err := f.Write(buf); err != nil {
			return err
		}
		buf = buf[:0]
		if src.remaining <= checkAt {
			if err := imagegen.CheckDiskSpace(ctx, dir, src.remaining+(64<<20)); err != nil {
				return err
			}
			checkAt = src.remaining - 128<<20
		}
	}
	_ = controller.SetReadDeadline(time.Time{})
	return ctx.Err()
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
	// Gin accounts for the bytes we write, but its Flush discards errors.
	// Reach the underlying FlushError before starting a long conversion.
	var writer http.ResponseWriter = c.Writer
	if w, ok := writer.(interface{ Unwrap() http.ResponseWriter }); ok {
		writer = w.Unwrap()
	}
	body, controller := c.Request.Body, http.NewResponseController(writer)
	stopShutdown := context.AfterFunc(parent, cancel)
	defer stopShutdown()
	defer guardRequestUpload(ctx, controller, body)()
	id := newImageID()
	dest := v.sourcePath(id)
	dir := filepath.Dir(dest)
	if err := imageWriteAllowed(dir); err != nil {
		c.JSON(500, gin.H{"error": err.Error()})
		return
	}
	if err := os.MkdirAll(dir, 0700); err != nil {
		c.JSON(500, gin.H{"error": err.Error()})
		return
	}
	// Do not receive up to 16 GiB into a redirected directory that would
	// be rejected later by both preview and cleanup.
	if info, err := os.Lstat(dir); err != nil || !validVideoSourceDir(info) {
		c.JSON(500, gin.H{"error": "Pasta de preparação de vídeos inválida."})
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
	err = receiveVideoUpload(ctx, controller, body, f, n)
	// Pin the upload by its open handle. Windows may finalize modification
	// times on close, so take the cleanup stamp afterwards and check the ID.
	written, statErr := f.Stat()
	closed := f.Close()
	stamp, stampErr := os.Lstat(f.Name())
	owned := statErr == nil && stampErr == nil && stamp.Mode().IsRegular() &&
		written.Size() == stamp.Size() && os.SameFile(written, stamp)
	if owned {
		defer removeCheckedImagePath(dir, filepath.Base(f.Name()), false, stamp)
	}
	if ctx.Err() != nil {
		return
	}
	if errors.Is(err, imagegen.ErrInsufficientDiskSpace) {
		c.JSON(http.StatusInsufficientStorage, gin.H{"error": err.Error()})
		return
	}
	if errors.Is(err, os.ErrDeadlineExceeded) {
		c.JSON(http.StatusRequestTimeout, gin.H{"error": "O envio do vídeo ficou sem progresso. Selecione o arquivo novamente."})
		return
	}
	if err != nil || closed != nil || !owned {
		c.JSON(400, gin.H{"error": "Falha ao receber o vídeo."})
		return
	}
	c.Header("Content-Type", "application/x-ndjson")
	enc := json.NewEncoder(c.Writer)
	send := func(message gin.H) error {
		// Limit the individual write, never the interval between updates.
		_ = controller.SetWriteDeadline(time.Now().Add(30 * time.Second))
		defer controller.SetWriteDeadline(time.Time{})
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := enc.Encode(message); err != nil {
			return err
		}
		return controller.Flush()
	}
	progress := func(p int) {
		if ctx.Err() != nil {
			return
		}
		if err := send(gin.H{"progress": p}); err != nil {
			cancel()
		}
	}
	progress(0)
	if ctx.Err() != nil {
		return
	}
	meta, err := imagegen.PrepareVideoSource(ctx, f.Name(), dest, progress)
	if err != nil {
		// Preparation publishes exclusively on success. A failed conversion
		// never owns an existing file at the destination.
		if ctx.Err() == nil {
			_ = send(gin.H{"error": err.Error()})
		}
		return
	}
	meta.ID = id
	if err := v.publishVideoSource(ctx, meta, send); err != nil && ctx.Err() == nil {
		_ = send(gin.H{"error": err.Error()})
	}
}

func validVideoSourceDir(info os.FileInfo) bool {
	return info.IsDir() && info.Mode()&(os.ModeSymlink|os.ModeIrregular) == 0
}

// Only a successfully prepared copy reaches this point. An acknowledgement
// may reach a client even when flushing it fails, so a concurrent submission
// can already own the clip. Use the same detach protocol as a removed draft.
func (v *imageService) publishVideoSource(ctx context.Context, meta imagegen.VideoSource, send func(gin.H) error) error {
	dest := v.sourcePath(meta.ID)
	info, err := os.Lstat(dest)
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || info.Size() == 0 {
		return errors.New("a preparação não produziu um arquivo de vídeo válido")
	}
	info, err = filesnapshot.Capture(dest, info)
	if err != nil {
		return err
	}
	if err = ctx.Err(); err == nil {
		err = writeImageJSON(dest+".json", storedVideoSource{VideoSource: meta, Bytes: info.Size(), ModifiedNS: info.ModTime().UnixNano()})
	}
	if err != nil {
		return errors.Join(err, removeCheckedImagePath(filepath.Dir(dest), filepath.Base(dest), false, info))
	}
	if ctx.Err() != nil || send(gin.H{"source": meta}) != nil {
		if err := v.detachVideoSource(meta.ID); err != nil {
			slog.Warn("video source cleanup pending", "error", err)
		}
	}
	return nil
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
	meta, _, err := v.inspectVideoSource(id, false)
	return meta, err
}

var errChangedVideoSource = errors.New("vídeo preparado indisponível ou alterado. Selecione o arquivo novamente")

// Cleanup can resume after deleting the video or its sidecar. Never treat a
// surviving file with missing or mismatched metadata as an abandoned draft.
func (v *imageService) inspectVideoSource(id string, cleanup bool) (imagegen.VideoSource, os.FileInfo, error) {
	var meta storedVideoSource
	if !imageSafeID(id) {
		return imagegen.VideoSource{}, nil, errors.New("identificador de vídeo inválido")
	}
	file := v.sourcePath(id)
	if dir, err := os.Lstat(filepath.Dir(file)); err != nil || !validVideoSourceDir(dir) {
		if cleanup && os.IsNotExist(err) {
			return imagegen.VideoSource{}, nil, nil
		}
		return imagegen.VideoSource{}, nil, errChangedVideoSource
	}
	sidecar, err := os.Lstat(file + ".json")
	if cleanup && os.IsNotExist(err) {
		if _, err := os.Lstat(file); os.IsNotExist(err) {
			return imagegen.VideoSource{}, nil, nil
		}
	}
	if err != nil || !sidecar.Mode().IsRegular() {
		return imagegen.VideoSource{}, nil, errChangedVideoSource
	}
	metadata, err := os.Open(file + ".json")
	if err != nil {
		return imagegen.VideoSource{}, nil, errChangedVideoSource
	}
	defer metadata.Close()
	if readImageLibraryRecord(metadata, 64<<10, &meta) != nil || meta.ID != id ||
		(!cleanup && (meta.Frames < 5 || meta.Width <= 0 || meta.Height <= 0)) {
		return imagegen.VideoSource{}, nil, errChangedVideoSource
	}
	info, err := os.Lstat(file)
	if cleanup && os.IsNotExist(err) {
		return meta.VideoSource, nil, nil
	}
	if err != nil || !info.Mode().IsRegular() || (!cleanup && info.Size() == 0) ||
		(meta.Bytes != 0 && meta.Bytes != info.Size()) ||
		(meta.ModifiedNS != 0 && meta.ModifiedNS != info.ModTime().UnixNano()) {
		return imagegen.VideoSource{}, nil, errChangedVideoSource
	}
	return meta.VideoSource, info, nil
}

func (j *imageJob) videoSourceID() string {
	if j.Video == nil || j.Video.History == nil {
		return ""
	}
	return j.Video.History.ID
}

func (j *imageJob) retainsVideoSource() bool {
	return !imageTerminal(j.Status) || j.keepJobHistory() ||
		(!j.HistoryCleared && j.PersistenceError != "" && j.videoCheckpointPath() != "")
}

func (v *imageService) releaseVideoSourceLocked(id string) {
	if !imageSafeID(id) || v.jobHistoryError != nil || v.videoDeleteOpen {
		return
	}
	for _, j := range v.jobs {
		if j.videoSourceID() == id && j.retainsVideoSource() {
			return
		}
	}
	v.removeDetachedVideoSource(id)
}

// Called only after checking the ID and all job references.
func (v *imageService) removeDetachedVideoSource(id string) {
	f := v.sourcePath(id)
	if marker, err := os.Lstat(f + ".detached"); err != nil || !marker.Mode().IsRegular() || marker.Size() != 0 {
		return
	}
	if _, _, err := v.inspectVideoSource(id, true); err != nil {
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
	if info, err := os.Lstat(dir); err != nil || !validVideoSourceDir(info) {
		return
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return
	}
	// Paused jobs are exempt from history pruning. Build their ownership
	// index once, and only when there is a detached clip to recover.
	var retained map[string]bool
	for _, entry := range entries {
		id, ok := strings.CutSuffix(entry.Name(), ".webm.detached")
		if !ok || !imageSafeID(id) {
			continue
		}
		if retained == nil {
			retained = make(map[string]bool)
			for _, j := range v.jobs {
				if source := j.videoSourceID(); source != "" && j.retainsVideoSource() {
					retained[source] = true
				}
			}
		}
		if !retained[id] {
			v.removeDetachedVideoSource(id)
		}
	}
}

func (v *imageService) detachVideoSource(id string) error {
	v.videoSourceMu.Lock()
	defer v.videoSourceMu.Unlock()
	v.mu.Lock()
	defer v.mu.Unlock()
	f := v.sourcePath(id)
	meta, _, err := v.inspectVideoSource(id, true)
	if err != nil {
		return err
	}
	if meta.ID != "" {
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
	}
	// A blocked deletion may still be recovering job ownership. The marker
	// blocks new submissions now, and journal recovery retries the unlink.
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
			if errors.Is(err, errChangedVideoSource) {
				c.JSON(http.StatusConflict, gin.H{"error": err.Error()})
				return
			}
			c.JSON(500, gin.H{"error": err.Error()})
			return
		}
		c.Status(204)
		return
	}
	if runtime.GOOS == "windows" {
		// An open preview or sidecar can prevent detach from unlinking the
		// source. Retry after both handles close, keeping all job checks.
		defer func() {
			if _, err := os.Lstat(f + ".detached"); err == nil {
				v.mu.Lock()
				defer v.mu.Unlock()
				v.releaseVideoSourceLocked(id)
			}
		}()
	}
	_, before, err := v.inspectVideoSource(id, false)
	if err != nil {
		c.Status(404)
		return
	}
	file, err := os.Open(f)
	if err != nil {
		c.Status(404)
		return
	}
	defer file.Close()
	info, err := file.Stat()
	if err != nil || !os.SameFile(before, info) || before.Size() != info.Size() || !before.ModTime().Equal(info.ModTime()) {
		c.Status(404)
		return
	}
	c.Header("Content-Type", "video/webm")
	c.Header("Cache-Control", "no-store")
	http.ServeContent(c.Writer, c.Request, filepath.Base(f), info.ModTime(), file)
}
