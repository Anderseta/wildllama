package server

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/url"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/internal/bitcos"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func isBitcos(n model.Name) bool {
	return isHuggingFaceName(n) && strings.EqualFold(n.DisplayNamespaceModel(), bitcos.Repository) && (strings.EqualFold(n.Tag, "bitcos-v1") || strings.EqualFold(n.Tag, "latest"))
}

func bitcosURL(path string) *url.URL {
	u := url.URL{Scheme: "https", Host: "huggingface.co"}
	return u.JoinPath(bitcos.Repository, "resolve", bitcos.Revision, path)
}

var bitcosImport sync.Mutex

func pullBitcos(ctx context.Context, n model.Name, runner string, opts *registryOptions, fn func(api.ProgressResponse)) error {
	if n.ProtocolScheme == "http" {
		return errInsecureProtocol
	}
	if (runner != "" && runner != "llamacpp") || opts.HuggingFace.explicit() {
		return errors.New("use BITCOS V1 with llama.cpp and no file or projector override")
	}
	if !bitcosImport.TryLock() {
		return errors.New("BITCOS V1 import already in progress")
	}
	defer bitcosImport.Unlock()
	// The sources are pruned on success. A second pull of the pinned revision
	// verifies the installed GGUF instead of downloading every source again.
	if installed, err := GetModel(n.LocalName().DisplayShortest()); err == nil && installed.Config.FileType == "BITCOS-V1" {
		metadata, err := llm.LoadImportHeader(installed.ModelPath)
		digest := manifest.NormalizeDigest(filepath.Base(installed.ModelPath))
		if err == nil && metadata.ExactKeyValue("bitcos.revision").Value.String() == bitcos.Revision && manifest.ValidateDigest(digest) == nil {
			fn(api.ProgressResponse{Status: "Verificando BITCOS V1 instalado", Digest: digest})
			if err := verifyBlobContext(ctx, digest); err == nil {
				fn(api.ProgressResponse{Status: "success"})
				return nil
			} else if !errors.Is(err, errDigestMismatch) {
				return err
			}
		}
	}
	path, err := manifest.BlobsPath(bitcos.TokenizerBlob)
	if err != nil {
		return err
	}
	tokenizer, err := bitcos.Tokenizer(path)
	if err != nil {
		return err
	}
	var files []huggingFaceFile
	for _, f := range bitcos.Files() {
		h := huggingFaceFile{Filename: f.Path, Size: f.Size}
		h.LFS.Size = f.Size
		h.LFS.SHA256 = f.Hash
		if err := validateHuggingFaceFile(h); err != nil {
			return err
		}
		files = append(files, h)
	}
	return importHuggingFaceFiles(ctx, n, files, tokenizer, opts, fn)
}

// Stream straight into the model store. A failed writer must unblock the
// producer and a failed producer must never publish a truncated GGUF.
func convertBitcos(ctx context.Context, local map[string]string, tokenizer []byte, fn func(api.ProgressResponse)) (string, error) {
	paths := make(map[string]string, len(local))
	for name, digest := range local {
		path, err := manifest.BlobsPath(digest)
		if err != nil {
			return "", err
		}
		paths[name] = path
	}
	var last time.Time
	progress := func(done, total int64) {
		if done == total || time.Since(last) > 300*time.Millisecond {
			last = time.Now()
			fn(api.ProgressResponse{Status: fmt.Sprintf("Convertendo BITCOS V1 para CUDA · %d%%", done*100/total), Total: total, Completed: done, OverallTotal: total, OverallCompleted: done})
		}
	}
	r, w := io.Pipe()
	done := make(chan struct{})
	go func() {
		defer close(done)
		w.CloseWithError(bitcos.Convert(ctx, paths, tokenizer, w, progress))
	}()
	layer, err := manifest.NewLayer(r, manifest.MediaTypeImageModel)
	r.CloseWithError(err)
	<-done
	if err != nil {
		return "", err
	}
	return layer.Digest, ctx.Err()
}
