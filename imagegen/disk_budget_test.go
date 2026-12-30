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

func TestImageDiskBudgetAccountsForSharedAndSeparateVolumes(t *testing.T) {
	out, work := t.TempDir(), t.TempDir()
	volume := func(path string) (string, error) { return path, nil }
	available := func(string) (uint64, error) { return 100, nil }
	check := func(output, scratch int64) error {
		return checkGenerationVolumes(out, work, output, scratch, 10, volume, available)
	}
	require.NoError(t, check(80, 40))
	require.ErrorIs(t, check(80, 91), ErrInsufficientDiskSpace)
	require.ErrorIs(t, check(91, 40), ErrInsufficientDiskSpace)
	volume = DiskFilesystem
	require.NoError(t, check(50, 40))
	require.ErrorIs(t, check(51, 40), ErrInsufficientDiskSpace)
	require.Error(t, check(math.MaxInt64, 1))
}

func TestMiniMaxVideoDiskWatchKeepsSeparateVolumes(t *testing.T) {
	paths := []string{"scratch", "render"}
	for _, test := range []struct {
		first, second string
		want          int
	}{
		{"F", "F", 1}, {"F", "G", 2}, {"", "", 2}, {"F", "error", 2}, {"error", "F", 2},
	} {
		watched := imageDiskWatchPaths(paths, func(path string) (string, error) {
			vol := test.first
			if path == "render" {
				vol = test.second
			}
			if vol == "error" {
				return "", os.ErrPermission
			}
			return vol, nil
		})
		require.Equal(t, paths[:test.want], watched)
	}
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	select {
	case _, open := <-monitorImageDisks(ctx, cancel, paths):
		require.False(t, open)
	default:
		t.Fatal("started a disk monitor with no configured reserve")
	}
	require.NoError(t, ctx.Err())
}

func TestImageDiskBudgetChecksIncludedVideoBeforeGeneration(t *testing.T) {
	root := t.TempDir()
	out, work := filepath.Join(root, "out"), filepath.Join(root, "work")
	profile := Profile{Width: 64, Height: 64}
	request := Request{Video: &VideoOptions{Frames: 5, History: &VideoHistory{Include: true}},
		HistoryFile: filepath.Join(root, "clip.webm")}
	check := func() error { return CheckGenerationSpace(t.Context(), out, work, profile, request) }
	require.ErrorIs(t, check(), os.ErrNotExist)
	request.HistoryFile = root
	require.Error(t, check(), "the imported video must be a regular file")
	request.HistoryFile = filepath.Join(root, "clip.webm")
	request.Video.History.Include = false
	require.NoError(t, check())
	request.Video.History.Include = true
	require.NoError(t, os.WriteFile(request.HistoryFile, nil, 0600))
	require.Error(t, check(), "the imported video must not be empty")
	require.NoError(t, os.WriteFile(request.HistoryFile, []byte("clip"), 0600))
	require.NoError(t, check())
	request.Video.History.Prefix = 22
	require.Equal(t, int64(22*960*960*3+37*800*8), request.Video.History.scratchBytes(960, 960))
	require.NoDirExists(t, out)
	require.NoDirExists(t, work)
}
