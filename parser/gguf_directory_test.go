package parser

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/stretchr/testify/require"
)

func TestGGUFDirectoryInputs(t *testing.T) {
	for _, ext := range []string{"gguf", "GGUF", "GguF", "bin"} {
		t.Run(ext, func(t *testing.T) {
			root := t.TempDir()
			dir := filepath.Join(root, "model[1]")
			require.NoError(t, os.MkdirAll(filepath.Join(dir, "extras"), 0700))
			for _, sidecar := range []string{"config.json", "tokenizer.json", "chat_template.jinja", "extras/another.json"} {
				require.NoError(t, os.WriteFile(filepath.Join(dir, sidecar), []byte("{}"), 0600))
			}
			require.NoError(t, os.WriteFile(filepath.Join(dir, "tokenizer.model"), []byte{0, 1}, 0600))
			want := make(map[string]string)
			count := 2
			if ext == "bin" {
				count = 1
			}
			for i := range count {
				name := filepath.Join(dir, fmt.Sprintf("model-%05d-of-00002.%s", i+1, ext))
				if count == 1 {
					name = filepath.Join(dir, "model.bin")
				}
				f, err := os.Create(name)
				require.NoError(t, err)
				err = gguftest.Write(f, gguftest.KV{
					"general.architecture": "llama", "split.count": uint16(count),
					"split.no": uint16(i), "split.tensors.count": int32(count),
				}, []*gguftest.Tensor{{Name: fmt.Sprintf("blk.%d.weight", i), Type: gguf.TensorTypeF32, Shape: []uint64{1}}})
				require.NoError(t, f.Close())
				require.NoError(t, err)
				want[name], err = digestForFile(t.Context(), name)
				require.NoError(t, err)
			}
			for _, source := range []string{"FROM ./model[1]", "FROM base\nDRAFT ./model[1]"} {
				mf, err := ParseFile(strings.NewReader(source + "\n"))
				require.NoError(t, err)
				req, err := mf.CreateRequest(root)
				require.NoError(t, err)
				got := req.Files
				if req.From == "base" {
					got = req.DraftFiles
				}
				require.Equal(t, want, got)
			}
		})
	}
}

func TestGGUFDirectoryReportsUnreadablePart(t *testing.T) {
	dir := t.TempDir()
	name := "model-00002-of-00002.gguf"
	require.NoError(t, os.WriteFile(filepath.Join(dir, name), []byte("unresolved pointer"), 0600))
	// A broken GGUF selection must not switch to an unrelated binary.
	require.NoError(t, os.WriteFile(filepath.Join(dir, "other.bin"), []byte{0, 1}, 0600))
	_, err := filesForModel(dir)
	require.ErrorContains(t, err, name)
}

func TestGGUFDirectoryMissingSource(t *testing.T) {
	root := t.TempDir()
	const ref = "base"
	// Only an unmatched source may be interpreted as a model name.
	_, err := expandPaths(ref, root)
	require.ErrorIs(t, err, os.ErrNotExist)
	mf, err := ParseFile(strings.NewReader("FROM " + ref + "\n"))
	require.NoError(t, err)
	req, err := mf.CreateRequest(root)
	require.NoError(t, err)
	require.Equal(t, ref, req.From)
	require.Empty(t, req.Files)
}

func TestUnreadableSafetensorsShardMustNotSelectOtherModel(t *testing.T) {
	root := t.TempDir()
	const part = "model-00002-of-00002.safetensors"
	require.NoError(t, os.WriteFile(filepath.Join(root, "model-00001-of-00002.safetensors"), []byte("first"), 0600))
	require.NoError(t, os.Mkdir(filepath.Join(root, part), 0700))
	require.NoError(t, os.WriteFile(filepath.Join(root, "consolidated.safetensors"), []byte("other"), 0600))
	mf, err := ParseFile(strings.NewReader("FROM .\n"))
	require.NoError(t, err)
	req, err := mf.CreateRequest(root)
	require.ErrorContains(t, err, part)
	require.Nil(t, req)
}

func TestGGUFDirectoryBrokenShard(t *testing.T) {
	root := t.TempDir()
	dir := filepath.Join(root, "base")
	require.NoError(t, os.Mkdir(dir, 0700))
	const part = "model-00001-of-00002.gguf"
	if err := os.Symlink(filepath.Join(dir, "missing"), filepath.Join(dir, part)); err != nil {
		t.Skipf("symbolic links unavailable: %v", err)
	}
	mf, err := ParseFile(strings.NewReader("FROM base\n"))
	require.NoError(t, err)
	req, err := mf.CreateRequest(root)
	require.ErrorIs(t, err, os.ErrNotExist)
	require.ErrorContains(t, err, part)
	require.Nil(t, req)
}

func TestGGUFDirectoryAndDraftMustHaveDisjointWeights(t *testing.T) {
	dir := t.TempDir()
	main := filepath.Join(dir, "base", "model.gguf")
	draft := filepath.Join(dir, "draft", "aux.gguf")
	require.NoError(t, os.Mkdir(filepath.Dir(main), 0700))
	require.NoError(t, os.Mkdir(filepath.Dir(draft), 0700))
	require.NoError(t, os.WriteFile(main, make([]byte, 512), 0600))
	reject := func(t *testing.T, src string) {
		t.Helper()
		mf, err := ParseFile(strings.NewReader(src))
		require.NoError(t, err)
		req, err := mf.CreateRequest(dir)
		require.Nil(t, req)
		require.ErrorContains(t, err, "same local path")
	}
	t.Run("directory then file", func(t *testing.T) { reject(t, "FROM base\nDRAFT base/model.gguf") })
	t.Run("file then directory", func(t *testing.T) { reject(t, "DRAFT base/*.gguf\nFROM base") })
	t.Run("hard linked directory members", func(t *testing.T) {
		if err := os.Link(main, draft); err != nil {
			t.Skipf("hard links unavailable: %v", err)
		}
		reject(t, "FROM base\nDRAFT draft")
	})
}

func TestDirectorySourcesMayShareTokenizer(t *testing.T) {
	dir := t.TempDir()
	for _, name := range []string{"base", "draft"} {
		path := filepath.Join(dir, name)
		require.NoError(t, os.Mkdir(path, 0700))
		require.NoError(t, os.WriteFile(filepath.Join(path, "model.safetensors"), []byte(name), 0600))
	}
	sidecar := filepath.Join(dir, "base", "tokenizer.json")
	require.NoError(t, os.WriteFile(sidecar, []byte("{}"), 0600))
	if err := os.Link(sidecar, filepath.Join(dir, "draft", "tokenizer.json")); err != nil {
		t.Skipf("hard links unavailable: %v", err)
	}
	mf, err := ParseFile(strings.NewReader("FROM base\nDRAFT draft"))
	require.NoError(t, err)
	req, err := mf.CreateRequest(dir)
	require.NoError(t, err)
	require.Len(t, req.Files, 2)
	require.Len(t, req.DraftFiles, 2)
}

func TestGGUFDirectoryAlias(t *testing.T) {
	dir := t.TempDir()
	base := filepath.Join(dir, "base")
	require.NoError(t, os.Mkdir(base, 0700))
	require.NoError(t, os.WriteFile(filepath.Join(base, "model.gguf"), make([]byte, 512), 0600))
	alias := filepath.Join(dir, "alias")
	if runtime.GOOS == "windows" {
		cmd := exec.Command("powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command",
			"New-Item -ItemType Junction -Path $env:TEST_LINK -Target $env:TEST_TARGET -ErrorAction Stop | Out-Null")
		cmd.Env = append(os.Environ(), "TEST_LINK="+alias, "TEST_TARGET="+base)
		if output, err := cmd.CombinedOutput(); err != nil {
			t.Skipf("directory junction unavailable: %v: %s", err, output)
		}
		t.Cleanup(func() { require.NoError(t, os.Remove(alias)) })
	} else if err := os.Symlink(base, alias); err != nil {
		t.Skipf("symbolic links unavailable: %v", err)
	}
	for _, src := range []string{"FROM alias", "FROM alias/model.gguf"} {
		mf, err := ParseFile(strings.NewReader(src))
		require.NoError(t, err)
		req, err := mf.CreateRequest(dir)
		require.NoError(t, err)
		require.Len(t, req.Files, 1)
	}
}

func TestCreateRequestRejectsBlankPaths(t *testing.T) {
	dir := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(dir, "model.gguf"), make([]byte, 512), 0600))
	for _, name := range []string{"model", "adapter", "draft"} {
		mf := Modelfile{Commands: []Command{{Name: name}}}
		_, err := mf.CreateRequest(dir)
		require.ErrorContains(t, err, "non-empty source")
	}
}

func TestNestedGGUFGlobKeepsLiteralParent(t *testing.T) {
	root := t.TempDir()
	for _, name := range []string{"base[1]", "base1"} {
		dir := filepath.Join(root, name, "parts")
		require.NoError(t, os.MkdirAll(dir, 0700))
		require.NoError(t, os.WriteFile(filepath.Join(dir, "model.gguf"), []byte(name), 0600))
	}
	paths, err := expandPaths("base[1]/*/*.gguf", root)
	require.NoError(t, err)
	require.Equal(t, []string{filepath.Join(root, "base[1]", "parts", "model.gguf")}, paths)
}
