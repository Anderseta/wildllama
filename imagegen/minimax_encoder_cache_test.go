package imagegen

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ollama/ollama/internal/filesnapshot"
	"github.com/stretchr/testify/require"
)

func TestMiniMaxManagedEncoderLocations(t *testing.T) {
	root := t.TempDir()
	encoder := miniMaxVideoEncoder()
	for _, path := range []string{
		VideoComponentPath(root, MiniMaxVideoPackageID, encoder),
		VideoComponentPath(root, MiniMaxTinyPackageID, encoder),
		SharedMiniMaxEncoder(root),
	} {
		c := conditioningLibrary(root).component(path, encoder.Size)
		require.NotNil(t, c)
		require.Equal(t, encoder, c.Component)
		require.Equal(t, path, c.Path)
		require.Nil(t, conditioningLibrary(filepath.Join(root, "other")).component(path, encoder.Size))
	}
	require.Nil(t, conditioningLibrary(root).component(filepath.Join(root, filepath.Base(encoder.Filename)), encoder.Size))
	require.Nil(t, conditioningLibrary("").component(SharedMiniMaxEncoder(root), encoder.Size))
}

func TestMiniMaxEncoderReceiptColdCache(t *testing.T) {
	root := t.TempDir()
	// Exercise the same binding as the managed encoder with a tiny local fixture.
	c := conditioningLibrary(root).component(SharedMiniMaxEncoder(root), miniMaxVideoEncoder().Size)
	require.NotNil(t, c)
	data := modelBytes()
	c.Size, c.SHA256 = int64(len(data)), conditioningDigestString(data)
	putModel(t, c.Path, data)
	f, err := os.Open(c.Path)
	require.NoError(t, err)
	info, err := f.Stat()
	require.NoError(t, err)
	stamp, reliable := conditioningFileStamp(f, info)
	require.NoError(t, f.Close())
	if !reliable {
		t.Skip("no stable file identity")
	}
	require.NoError(t, writeReceipt(*c, info))
	require.Equal(t, c.SHA256, c.verifiedConditioningDigest(info, stamp))
	// Windows deliberately distrusts the current change-time tick.
	require.Eventually(t, func() bool { return conditioningStampCanReuse(stamp) }, 3*time.Second, 10*time.Millisecond)
	ctx := t.Context()
	memo := &conditioningDigestMemo{directory: root, managed: func(string, int64) *InstalledComponent { return c }}
	defer memo.close(ctx)
	calls := 0
	digest, err := memo.fileIdentity(ctx, c.Path, true, func(int64, int64) { calls++ })
	require.NoError(t, err)
	require.Equal(t, c.SHA256, digest)
	require.Zero(t, calls)
	require.Nil(t, memo.scratch)
	require.Empty(t, (*conditioningDigestMemo)(nil).cachedDigest(c.Path, stamp))

	// Even a same-size replacement with restored mtime must be reread.
	require.NoError(t, os.Rename(c.Path, c.Path+".old"))
	data[100] ^= 1
	putModel(t, c.Path, data)
	require.NoError(t, os.Chtimes(c.Path, info.ModTime(), info.ModTime()))
	require.Empty(t, c.verifiedConditioningDigest(info, stamp))
	digest, err = memo.fileIdentity(ctx, c.Path, true, func(int64, int64) { calls++ })
	require.NoError(t, err)
	require.Positive(t, calls)
	require.Equal(t, conditioningDigestString(data), digest)
	require.NotEqual(t, c.SHA256, digest)
}

func TestMiniMaxEncoderReceiptRejectsUnverifiedIdentity(t *testing.T) {
	data := modelBytes()
	c := tinyDownload(t, data)
	putModel(t, c.Path, data)
	info, err := filesnapshot.Stat(c.Path)
	require.NoError(t, err)
	require.Empty(t, c.verifiedConditioningDigest(info, "current"))
	for _, r := range []receipt{
		{SHA256: c.SHA256, Size: c.Size, Modified: info.ModTime().UnixNano()},
		{SHA256: c.SHA256, Size: c.Size, Modified: info.ModTime().UnixNano(), Stamp: "previous"},
		{SHA256: "different", Size: c.Size, Modified: info.ModTime().UnixNano(), Stamp: "current"},
	} {
		meta, err := json.Marshal(r)
		require.NoError(t, err)
		require.NoError(t, os.WriteFile(c.Path+".verified.json", meta, 0600))
		require.Empty(t, c.verifiedConditioningDigest(info, "current"))
	}
}
