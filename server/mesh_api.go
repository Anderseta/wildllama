package server

import (
	"bufio"
	"context"
	"crypto/rand"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/netip"
	"os"
	"path/filepath"
	"strconv"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/imagegen"
)

const maxMeshImage = 64 << 20

type meshRequest struct {
	Model            string `json:"model"`
	Seed             uint32 `json:"seed"`
	Color            bool   `json:"color"`
	RemoveBackground bool   `json:"remove_background"`
	Coverage         int    `json:"coverage"`
	Detail           string `json:"detail"`
	Target           int    `json:"target"`
	BudgetMiB        int    `json:"budget_mib"`
}

func decodeMeshRequest(raw string) (meshRequest, error) {
	var req meshRequest
	if len(raw) > 2048 || json.Unmarshal([]byte(raw), &req) != nil || req.Model != "apple-FLiTo" ||
		req.Coverage < 60 || req.Coverage > 95 {
		return req, errors.New("Parâmetros do FLiTo inválidos.")
	}
	switch req.Detail {
	case "light":
		req.Target = 60000
	case "balanced":
		req.Target = 200000
	case "native":
		req.Target = 0
	case "custom":
		if req.Target < 100 || req.Target > 10000000 {
			return req, errors.New("Use de 100 a 10.000.000 de triângulos.")
		}
	default:
		return req, errors.New("Escolha um nível de detalhe disponível.")
	}
	req.BudgetMiB = 0 // Only the server may size the GPU budget.
	return req, nil
}

func storeMeshSource(path string, body io.Reader) error {
	input := bufio.NewReader(body)
	header, err := input.Peek(16)
	if err != nil {
		return errors.New("Imagem de origem incompleta.")
	}
	kind := http.DetectContentType(header)
	switch kind {
	case "image/png", "image/jpeg", "image/webp":
	default:
		return errors.New("Envie uma imagem PNG, JPG ou WebP.")
	}
	file, err := os.OpenFile(path, os.O_RDWR|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	n, err := io.Copy(file, io.LimitReader(input, maxMeshImage+1))
	if n > maxMeshImage {
		err = &http.MaxBytesError{Limit: maxMeshImage}
	} else if err == nil {
		// Match mesh/prepare.py before entering the GPU queue. Decoding the
		// header does not allocate a pixel buffer or re-encode the source.
		cfg, decodeErr := imageDecodeConfig(io.NewSectionReader(file, 0, n), kind)
		if decodeErr != nil {
			err = errors.New("O cabeçalho da imagem está incompleto ou inválido.")
		} else if min(cfg.Width, cfg.Height) < 16 || cfg.Width > 40_000_000/cfg.Height {
			err = errors.New("Use uma imagem de pelo menos 16 px por lado e até 40 megapixels.")
		}
	}
	return errors.Join(err, file.Close())
}

func receiveMeshSource(ctx context.Context, c *gin.Context, path string) error {
	// Body.Close can wait for an in-flight read on a stalled HTTP connection.
	// Interrupt the read first and join before Gin can reuse its writer.
	body := c.Request.Body
	controller := http.NewResponseController(c.Writer)
	done := make(chan struct{})
	stop := context.AfterFunc(ctx, func() {
		defer close(done)
		_ = controller.SetReadDeadline(time.Now())
		_ = body.Close()
	})
	defer func() {
		if !stop() {
			<-done
		}
	}()
	if err := storeMeshSource(path, imageRequestReader{ctx, body}); err != nil {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return err
	}
	if expected := c.Request.ContentLength; expected >= 0 {
		info, err := os.Stat(path)
		if err != nil {
			return err
		}
		if info.Size() != expected {
			return io.ErrUnexpectedEOF
		}
	}
	return ctx.Err()
}

func (s *Server) meshGenerateHandler(c *gin.Context) {
	// Only the local desktop may ask the service to start the fixed Python worker.
	// No request can supply a path, URL, command line or Python module.
	peer, err := netip.ParseAddrPort(c.Request.RemoteAddr)
	if err != nil || !peer.Addr().Unmap().IsLoopback() || c.GetHeader("Origin") != "" {
		c.JSON(http.StatusForbidden, gin.H{"error": "Geração 3D disponível apenas no Wildllama local."})
		return
	}
	req, err := decodeMeshRequest(c.GetHeader("X-Wildllama-Mesh"))
	if err != nil {
		c.JSON(400, gin.H{"error": err.Error()})
		return
	}
	if c.Request.ContentLength > maxMeshImage {
		c.JSON(413, gin.H{"error": "Use uma imagem de até 64 MiB."})
		return
	}
	home := os.Getenv("WILDLLAMA_HOME")
	if home == "" {
		exe, e := os.Executable()
		if e != nil {
			c.JSON(500, gin.H{"error": e.Error()})
			return
		}
		home = filepath.Dir(exe)
	}
	runner, err := imagegen.NewMeshRuntime(home)
	if err != nil {
		c.JSON(503, gin.H{"error": err.Error()})
		return
	}
	v := s.imageService()
	v.mu.Lock()
	if v.closed || v.meshRunning {
		v.mu.Unlock()
		c.JSON(409, gin.H{"error": "O gerador 3D está ocupado ou encerrando."})
		return
	}
	v.meshRunning = true
	v.workers.Add(1)
	parent, restore, reserve := v.ctx, v.config.RestoreTextModels, max(256, v.config.ReserveVRAMMiB)
	v.mu.Unlock()
	defer func() {
		v.mu.Lock()
		v.meshRunning = false
		v.mu.Unlock()
		v.workers.Done()
	}()
	ctx, cancel := context.WithTimeout(c.Request.Context(), 15*time.Minute)
	defer cancel()
	stop := context.AfterFunc(parent, cancel)
	defer stop()
	models := envconfig.Models()
	base := filepath.Dir(models)
	root := filepath.Join(base, "meshes")
	id := strconv.FormatInt(time.Now().UnixMilli(), 10) + "-" + rand.Text()
	dir := filepath.Join(root, ".working-"+id)
	if err = os.MkdirAll(root, 0700); err == nil {
		err = os.Mkdir(dir, 0700)
	}
	if err != nil {
		c.JSON(500, gin.H{"error": "Não foi possível criar a pasta de trabalho 3D."})
		return
	}
	defer os.RemoveAll(dir)
	if err = receiveMeshSource(ctx, c, filepath.Join(dir, "source")); err != nil {
		var limit *http.MaxBytesError
		switch {
		case errors.As(err, &limit):
			c.JSON(413, gin.H{"error": "Use uma imagem de até 64 MiB."})
		case errors.Is(err, context.DeadlineExceeded):
			c.JSON(http.StatusRequestTimeout, gin.H{"error": "O envio da imagem excedeu o tempo de espera."})
		case errors.Is(err, context.Canceled):
			c.JSON(499, gin.H{"error": "Envio cancelado."})
		default:
			c.JSON(400, gin.H{"error": err.Error()})
		}
		return
	}
	c.Header("Content-Type", "application/x-ndjson")
	c.Header("Cache-Control", "no-store")
	controller := http.NewResponseController(c.Writer)
	defer controller.SetWriteDeadline(time.Time{})
	disconnected := false
	emit := func(obj any) {
		if disconnected || c.Request.Context().Err() != nil {
			return
		}
		_ = controller.SetWriteDeadline(time.Now().Add(30 * time.Second))
		if err := json.NewEncoder(c.Writer).Encode(obj); err != nil {
			disconnected = true
			cancel()
			return
		}
		if err := controller.Flush(); err != nil {
			disconnected = true
			cancel()
		}
		_ = controller.SetWriteDeadline(time.Time{})
	}
	progress := func(p imagegen.MeshProgress) { emit(p) }
	progress(imagegen.MeshProgress{Percent: 1, Message: "Aguardando a GPU e as tarefas em andamento"})
	err = v.withMeshGPU(ctx, parent, id, reserve, restore, progress, func(budget int) error {
		req.BudgetMiB = budget
		data, e := json.Marshal(req)
		if e != nil {
			return e
		}
		path := filepath.Join(dir, "request.json")
		if e = os.WriteFile(path, data, 0600); e != nil {
			return e
		}
		if e = runner.Run(ctx, dir, filepath.Join(models, "3d"), progress); e != nil {
			return e
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if e = verifyMeshOutput(dir, req); e != nil {
			return e
		}
		if e = os.Remove(path); e != nil {
			return e
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		return os.Rename(dir, filepath.Join(root, id))
	})
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			err = errors.New("A geração 3D excedeu o tempo de espera. Verifique a GPU.")
		}
		emit(gin.H{"error": err.Error()})
		return
	}
	emit(gin.H{"percent": 100, "message": "Objeto 3D salvo", "id": id})
}

// Share the existing fair GPU gate. A small mesh can coexist with idle text
// weights. Suspend those weights only when they would crowd out this job.
func (v *imageService) withMeshGPU(ctx, parent context.Context, id string, reserve int, restore bool,
	progress func(imagegen.MeshProgress), run func(int) error) error {
	release, err := v.gate.exclusive(ctx, "mesh-"+id)
	if err != nil {
		return err
	}
	defer release()
	free, err := v.text.FreeVRAM(ctx)
	if err != nil {
		return fmt.Errorf("verificar VRAM para o FLiTo: %w", err)
	}
	var saved []imageTextState
	if free>>20 < uint64(5120+reserve) {
		progress(imagegen.MeshProgress{Percent: 2, Message: "Liberando espaço na GPU para o FLiTo"})
		if ctx.Err() != nil {
			return ctx.Err()
		}
		drain, stop := context.WithTimeout(ctx, 2*time.Minute)
		saved, err = v.text.Suspend(drain)
		stop()
		if restore && len(saved) > 0 {
			defer func() {
				if parent.Err() != nil {
					return
				}
				progress(imagegen.MeshProgress{Percent: 99, Message: "Restaurando os modelos de texto anteriores"})
				resume, stop := context.WithTimeout(parent, 90*time.Second)
				defer stop()
				if failed := v.text.Restore(resume, saved); len(failed) > 0 {
					progress(imagegen.MeshProgress{Percent: 99, Message: "Alguns modelos de texto serão recarregados no próximo uso."})
				}
			}()
		}
		if err != nil {
			return err
		}
		free, err = v.text.FreeVRAM(ctx)
		if err != nil {
			return err
		}
	}
	// Leave space for vendor libraries and the driver's allocations as well
	// as the configured desktop headroom. The worker also checks CUDA itself.
	budget := int(free>>20) - reserve - 768
	if budget < 2400 {
		return errors.New("Falta VRAM livre para o FLiTo. Feche outros programas que estão usando a GPU.")
	}
	if ctx.Err() != nil {
		return ctx.Err()
	}
	progress(imagegen.MeshProgress{Percent: 3, Message: "Preparando o gerador 3D local"})
	if ctx.Err() != nil {
		return ctx.Err()
	}
	return run(budget)
}
