package imagegen

import (
	"context"
	"errors"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestImageDiskBudgetAccountsRemainingBytesAndReserve(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "not-yet-created", "output.png")
	probe := func(actual string) (uint64, error) { require.Equal(t, root, actual); return 200, nil }
	require.NoError(t, checkDiskSpace(path, 100, 100, probe))
	file := filepath.Join(root, "partial.part")
	require.NoError(t, os.WriteFile(file, []byte("partial"), 0600))
	require.NoError(t, checkDiskSpace(file, 100, 100, probe))
	require.ErrorContains(t, checkDiskSpace(path, 101, 100, probe), "insufficient free disk space")
	require.Error(t, checkDiskSpace(path, math.MaxInt64, 1, probe))
	require.Error(t, checkDiskSpace(path, 1, 1, func(string) (uint64, error) { return 0, errors.New("unavailable") }))
	require.NoError(t, CheckDiskSpace(WithDiskReserve(context.Background(), 0), "missing", math.MaxInt64))
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	for _, reserve := range []int{0, 1} {
		require.ErrorIs(t, CheckDiskSpace(WithDiskReserve(ctx, reserve), root, 0), context.Canceled)
	}
}

func TestImageDiskBudgetChecksIncludedVideoBeforeGeneration(t *testing.T) {
	root := t.TempDir()
	out, work := filepath.Join(root, "out"), filepath.Join(root, "work")
	profile := Profile{Width: 64, Height: 64}
	request := Request{Video: &VideoOptions{Frames: 5, History: &VideoHistory{Include: true}},
		HistoryFile: filepath.Join(root, "clip.webm")}
	check := func() error { return CheckGenerationSpace(t.Context(), out, work, profile, request) }
	require.ErrorIs(t, check(), os.ErrNotExist)
	request.Video.History.Include = false
	require.NoError(t, check())
	request.Video.History.Include = true
	require.NoError(t, os.WriteFile(request.HistoryFile, []byte("clip"), 0600))
	require.NoError(t, check())
	require.NoDirExists(t, out)
	require.NoDirExists(t, work)
}
