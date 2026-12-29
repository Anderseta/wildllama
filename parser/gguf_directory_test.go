package parser

import (
	"fmt"
	"os"
	"path/filepath"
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
