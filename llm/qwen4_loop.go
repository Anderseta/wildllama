package llm

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"sync"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/internal/filesnapshot"
)

// Qwen4LoopFile pins the local Looped T3 adapter identity for runner reuse.
// The native loader checks its GGUF architecture and tensor layout.
func Qwen4LoopFile() (os.FileInfo, error) {
	_, info, err := qwen4LoopFile()
	return info, err
}

func qwen4LoopFile() (string, os.FileInfo, error) {
	path := filepath.Join(envconfig.Models(), "mods", "qwen4-loop-t3.gguf")
	info, err := os.Stat(path)
	if err != nil {
		return "", nil, err
	}
	// Match wildllama-qwen4-loop.h. Check before opening a nonregular file.
	if !info.Mode().IsRegular() || info.Size() <= 0 || info.Size() > 64<<20 {
		return "", nil, errors.New("expected a non-empty Looped T3 adapter of at most 64 MiB")
	}
	info, err = filesnapshot.Capture(path, info)
	return path, info, err
}

// Unlike model blobs, the mod has a fixed mutable name. Hash it only for
// runners using saved state, once per launch. A replacement before the first
// checkpoint must never identify old slot contents as belonging to new weights.
func (cfg *imageHandoffConfig) bindLoopAdapter(path string, loaded os.FileInfo) {
	cfg.loopDigest = sync.OnceValues(func() ([32]byte, error) {
		resolved, err := filepath.EvalSymlinks(path)
		if err != nil {
			return [32]byte{}, err
		}
		digest, file, err := handoffChecksum(context.Background(), resolved, loaded.Size())
		if err == nil && !filesnapshot.Same(loaded, file) {
			err = errors.New("Looped T3 adapter changed during model load")
		}
		return digest, err
	})
}
