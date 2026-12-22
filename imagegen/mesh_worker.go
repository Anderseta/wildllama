package imagegen

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
)

// MeshProgress is the bounded line protocol shared with the private FLiTo interpreter.
type MeshProgress struct {
	Percent int    `json:"percent"`
	Message string `json:"message"`
	Error   string `json:"error,omitempty"`
}

type MeshRuntime struct {
	Python, Worker, Modules string
}

func NewMeshRuntime(home string) (MeshRuntime, error) {
	bin := "bin/python"
	if runtime.GOOS == "windows" {
		bin = "Scripts/python.exe"
	}
	r := MeshRuntime{
		Python:  filepath.Join(home, "runtime", "narration", "tts", bin),
		Worker:  filepath.Join(home, "lib", "mesh", "worker.py"),
		Modules: filepath.Join(home, "runtime", "mesh"),
	}
	for _, file := range []string{r.Python, r.Worker, filepath.Join(r.Modules, "flexicubes", "flexicubes.py")} {
		info, err := os.Stat(file)
		if err != nil || !info.Mode().IsRegular() {
			return r, errors.New("O gerador 3D não está instalado. Verifique a instalação do Wildllama.")
		}
	}
	return r, nil
}

func (r MeshRuntime) Run(ctx context.Context, dir, models string, progress func(MeshProgress)) error {
	cmd := exec.CommandContext(ctx, r.Python, "-I", "-B", "-u", "-X", "utf8", r.Worker, "generate", dir, models, r.Modules)
	cmd.Dir = filepath.Dir(r.Worker)
	cache := os.Getenv("CUDA_CACHE_PATH")
	if cache == "" {
		cache = filepath.Join(filepath.Dir(r.Modules), "cuda-cache")
	}
	if err := os.MkdirAll(cache, 0700); err != nil {
		return fmt.Errorf("preparar cache CUDA: %w", err)
	}
	cmd.Env = append(os.Environ(), "CUDA_MODULE_LOADING=LAZY", "CUDA_CACHE_MAXSIZE=1073741824",
		"CUDA_CACHE_PATH="+filepath.Clean(cache), "OMP_NUM_THREADS=4", "OPENBLAS_NUM_THREADS=1")
	return runMeshCommand(ctx, cmd, progress)
}

// The Windows virtual environment shim launches a child interpreter. Attach
// the entire process tree before accepting cancellation, including on shutdown.
func runMeshCommand(ctx context.Context, cmd *exec.Cmd, progress func(MeshProgress)) error {
	prepareCommand(cmd)
	cmd.WaitDelay = 5 * time.Second
	pipe, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	var mu sync.Mutex
	var guard io.Closer
	cmd.Cancel = func() error {
		mu.Lock()
		defer mu.Unlock()
		if guard != nil {
			return guard.Close()
		}
		return cmd.Process.Kill()
	}
	mu.Lock()
	if err = cmd.Start(); err != nil {
		mu.Unlock()
		return err
	}
	guard, err = attachChild(cmd)
	mu.Unlock()
	if err != nil {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		return fmt.Errorf("isolar o gerador 3D: %w", err)
	}
	defer guard.Close()
	scanner := bufio.NewScanner(pipe)
	var reason string
	for scanner.Scan() {
		var event MeshProgress
		if json.Unmarshal(scanner.Bytes(), &event) != nil {
			continue
		}
		if event.Error != "" {
			reason = strings.TrimSpace(event.Error)
			continue
		}
		if event.Percent > 0 && event.Percent < 100 && event.Message != "" {
			progress(event)
		}
	}
	if scanner.Err() != nil {
		_ = guard.Close()
	}
	err = cmd.Wait()
	if ctx.Err() != nil {
		return ctx.Err()
	}
	if reason != "" {
		return errors.New(reason)
	}
	if err != nil {
		return fmt.Errorf("O gerador 3D foi interrompido (%w). Verifique as dependências do FLiTo.", err)
	}
	return scanner.Err()
}
