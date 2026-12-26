package gguf_test

import (
	"testing"

	"github.com/ollama/ollama/fs/gguf"
	gguftest "github.com/ollama/ollama/internal/testutil/gguf"
	"github.com/stretchr/testify/require"
)

func TestGGUFSinglePartTensorCount(t *testing.T) {
	for _, total := range []any{int32(-1), "1", uint32(2), uint64(1) << 33, uint16(1)} {
		path := writeMetadataFixture(t, gguftest.KV{
			"general.architecture": "llama", "split.count": uint16(1), "split.no": uint16(0), "split.tensors.count": total,
		}, []*gguftest.Tensor{{Name: "blk.0.weight", Type: gguf.TensorTypeF32, Shape: []uint64{1}}})
		_, err := gguf.ReadModel(path, 1)
		if total == uint16(1) {
			require.NoError(t, err)
		} else {
			require.ErrorIs(t, err, gguf.ErrUnsupported, "declared total %v", total)
			require.ErrorContains(t, err, "split.tensors.count")
		}
	}

	// Legacy multi-file callers may pass files without split metadata.
	// An explicit single-part declaration cannot describe such a set.
	first := writeMetadataFixture(t, gguftest.KV{"general.architecture": "llama", "split.count": uint16(1)}, nil)
	other := writeMetadataFixture(t, gguftest.KV{"general.architecture": "llama"}, nil)
	for _, pair := range [][2]string{{first, other}, {other, first}} {
		_, err := gguf.ReadModel(pair[0], 1, pair[1])
		require.ErrorIs(t, err, gguf.ErrUnsupported)
	}
}

func TestGGUFInvalidMetadataNames(t *testing.T) {
	for _, tc := range []struct{ key, tensor string }{
		{"general.name\x00other", "weight"},
		{"llama.\xff", "weight"},
		{"general.name", "weight\xff"},
		{"general.name", "weight\x00alias"},
	} {
		path := writeMetadataFixture(t, gguftest.KV{
			"general.architecture": "llama", tc.key: "fixture",
		}, []*gguftest.Tensor{{Name: tc.tensor, Type: gguf.TensorTypeF32, Shape: []uint64{1}}})
		_, err := gguf.ReadFileMetadata(path, 1)
		require.ErrorIs(t, err, gguf.ErrUnsupported, "key %q, tensor %q", tc.key, tc.tensor)
		f, err := gguf.Open(path)
		require.NoError(t, err)
		_, err = f.CheckedTensorDataOffset()
		require.NoError(t, f.Close())
		require.ErrorIs(t, err, gguf.ErrUnsupported)
	}

	// Only identifiers cross a C string boundary. Preserve opaque token
	// bytes and allow non-ASCII UTF-8 names.
	tokens := []string{"\x00", "\xff"}
	path := writeMetadataFixture(t, gguftest.KV{
		"general.architecture": "llama", "tokenizer.ggml.tokens": tokens, "llama.á": "ok",
	}, []*gguftest.Tensor{{Name: "camada.á", Type: gguf.TensorTypeF32, Shape: []uint64{1}}})
	md, err := gguf.ReadFileMetadata(path, -1)
	require.NoError(t, err)
	require.Equal(t, tokens, md.KeyValue("tokenizer.ggml.tokens").Strings())
	require.Equal(t, "ok", md.String("á"))
}
