package llm

import (
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestQwen4LoopSavedStateFollowsAdapterContents(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("OLLAMA_MODELS", dir)
	exe := filepath.Join(dir, "test-runner")
	if err := os.WriteFile(exe, []byte("runtime"), 0600); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "mods", "qwen4-loop-t3.gguf")
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("first"), 0600); err != nil {
		t.Fatal(err)
	}
	bind := func() *llamaServerRunner {
		t.Helper()
		adapter, info, err := qwen4LoopFile()
		if err != nil {
			t.Fatal(err)
		}
		cfg := &imageHandoffConfig{}
		cfg.bindLoopAdapter(adapter, info)
		cmd := exec.Command(exe)
		cmd.Env = []string{"WILDLLAMA_QWEN4_LOOP=t3", "WILDLLAMA_QWEN4_LOOP_FILE=" + path}
		return &llamaServerRunner{cmd: cmd, launch: llamaServerLaunchConfig{handoff: cfg}}
	}
	keys := func(r *llamaServerRunner) ([32]byte, string) {
		t.Helper()
		img, _, err := r.imageKey()
		if err != nil {
			t.Fatal(err)
		}
		chat, err := r.checkpointRuntimeKey()
		if err != nil {
			t.Fatal(err)
		}
		return img, chat
	}
	original, err := Qwen4LoopFile()
	if err != nil {
		t.Fatal(err)
	}
	first, delayed := bind(), bind()
	img1, chat1 := keys(first)
	if img, chat := keys(bind()); img != img1 || chat != chat1 {
		t.Fatal("same adapter lost reusable state")
	}
	// Equal size and mtime do not make a replacement the same adapter.
	if err := os.Rename(path, path+".old"); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("other"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chtimes(path, original.ModTime(), original.ModTime()); err != nil {
		t.Fatal(err)
	}
	current, err := Qwen4LoopFile()
	if err != nil || os.SameFile(original, current) {
		t.Fatalf("replacement did not change pinned file identity: %v", err)
	}
	if _, _, err := delayed.imageKey(); err == nil {
		t.Fatal("runner accepted a replacement before its first checkpoint")
	}
	if img, chat := keys(first); img != img1 || chat != chat1 {
		t.Fatal("running model changed its identity after an adapter replacement")
	}
	if img, chat := keys(bind()); img == img1 || chat == chat1 {
		t.Fatal("new adapter inherited old image or chat state")
	}
}

func TestQwen4LoopFileRejectsNonWeights(t *testing.T) {
	dir := t.TempDir()
	t.Setenv("OLLAMA_MODELS", dir)
	path := filepath.Join(dir, "mods", "qwen4-loop-t3.gguf")
	if err := os.MkdirAll(path, 0700); err != nil {
		t.Fatal(err)
	}
	if _, err := Qwen4LoopFile(); err == nil {
		t.Fatal("accepted directory")
	}
	if err := os.Remove(path); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, nil, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := Qwen4LoopFile(); err == nil {
		t.Fatal("accepted empty file")
	}
}
