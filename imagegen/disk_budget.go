package imagegen

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"time"
)

type diskReserveKey struct{}

var ErrInsufficientDiskSpace = errors.New("insufficient free disk space")

func IsDiskSpaceError(err error) bool {
	return errors.Is(err, ErrInsufficientDiskSpace) || isDiskFullError(err)
}

func WithDiskReserve(ctx context.Context, mib int) context.Context {
	return context.WithValue(ctx, diskReserveKey{}, mib)
}

// CheckGenerationSpace runs before suspending resident text and again in
// the engine. An included source also occupies space in the final mux.
func CheckGenerationSpace(ctx context.Context, outputDir, workDir string, p Profile, r Request) error {
	return (RunnerStatus{}).CheckGenerationSpace(ctx, outputDir, workDir, p, r)
}

// CheckGenerationSpace discounts the raw tail only when the selected runner
// can actually restore the history from a published motion checkpoint.
func (s RunnerStatus) CheckGenerationSpace(ctx context.Context, outputDir, workDir string, p Profile, r Request) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	for _, dir := range []string{outputDir, workDir} {
		if info, err := os.Stat(dir); err == nil {
			if !info.IsDir() {
				return fmt.Errorf("image storage path is not a directory: %s", dir)
			}
		} else if !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	outputBytes := OutputSpaceBudget(p.Width, p.Height, r.Video)
	if r.Video != nil && r.Video.History != nil && r.Video.History.Include {
		src, err := os.Stat(r.HistoryFile)
		if err != nil {
			return err
		}
		if !src.Mode().IsRegular() || src.Size() <= 0 {
			return errors.New("prepared video must be a nonempty regular file")
		}
		outputBytes += src.Size()
	}
	mib, _ := ctx.Value(diskReserveKey{}).(int)
	if mib <= 0 {
		return ctx.Err()
	}
	workBytes := int64(16 << 20)
	workBytes += s.historyScratchBytes(p, r)
	if err := checkGenerationVolumes(outputDir, workDir, outputBytes, workBytes, int64(mib)<<20, DiskFilesystem, availableDiskSpace); err != nil {
		return err
	}
	return ctx.Err()
}

func (s RunnerStatus) historyScratchBytes(p Profile, r Request) int64 {
	if r.Video == nil || r.Video.History == nil || r.resumeHasHistory(s) {
		return 0
	}
	return r.Video.History.scratchBytes(p.Width, p.Height)
}

// When both directories share a volume the writes coexist and only the
// headroom is shared. Separate checks can otherwise spend the same bytes twice.
func checkGenerationVolumes(outputDir, workDir string, outputBytes, workBytes, reserve int64, volume func(string) (string, error), available func(string) (uint64, error)) error {
	if outputBytes < 0 || workBytes < 0 {
		return errors.New("invalid combined disk space reservation")
	}
	outputVolume, err := volume(outputDir)
	if err != nil {
		return err
	}
	workVolume, err := volume(workDir)
	if err != nil {
		return err
	}
	if outputVolume == workVolume {
		if outputBytes > math.MaxInt64-workBytes {
			return errors.New("invalid combined disk space reservation")
		}
		outputBytes += workBytes
	} else if err := checkDiskSpace(workDir, workBytes, reserve, available); err != nil {
		return err
	}
	return checkDiskSpace(outputDir, outputBytes, reserve, available)
}

// CheckDiskSpace checks the target filesystem, including an as-yet nonexistent
// destination. It reserves space for known remaining bytes plus free headroom;
// it is a preflight, not a filesystem quota against other applications.
func CheckDiskSpace(ctx context.Context, path string, incoming int64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	mib, _ := ctx.Value(diskReserveKey{}).(int)
	if mib <= 0 {
		return nil
	}
	return checkDiskSpace(path, incoming, int64(mib)<<20, availableDiskSpace)
}

func diskDirectory(path string) (string, error) {
	ancestor := filepath.Clean(path)
	for {
		if info, err := os.Stat(ancestor); err == nil {
			if info.IsDir() {
				break
			}
		} else if !errors.Is(err, os.ErrNotExist) {
			return "", err
		}
		parent := filepath.Dir(ancestor)
		if parent == ancestor {
			return "", errors.New("destination filesystem is unavailable")
		}
		ancestor = parent
	}
	return ancestor, nil
}

func DiskFilesystem(path string) (string, error) {
	directory, err := diskDirectory(path)
	if err != nil {
		return "", err
	}
	return diskFilesystem(directory)
}

func checkDiskSpace(path string, incoming, reserve int64, available func(string) (uint64, error)) error {
	if incoming < 0 || reserve < 0 || incoming > math.MaxInt64-reserve {
		return errors.New("invalid disk space reservation")
	}
	ancestor, err := diskDirectory(path)
	if err != nil {
		return err
	}
	free, err := available(ancestor)
	if err != nil {
		return fmt.Errorf("check image disk space: %w", err)
	}
	if free < uint64(incoming+reserve) {
		return fmt.Errorf("%w: need %d MiB for remaining data and %d MiB free headroom; available %d MiB", ErrInsufficientDiskSpace, (incoming+(1<<20)-1)>>20, reserve>>20, free>>20)
	}
	return nil
}

// A long H3 run normally uses two directories on one volume. Keep the
// free-space sampling interval, but issue just one query per tick there.
// If mount identity is unavailable keep probing both paths.
func imageDiskWatchPaths(paths []string, volume func(string) (string, error)) []string {
	if len(paths) != 2 {
		return paths
	}
	if paths[0] == paths[1] {
		return paths[:1]
	}
	a, err := volume(paths[0])
	if err != nil || a == "" {
		return paths
	}
	if b, err := volume(paths[1]); err == nil && a == b {
		return paths[:1]
	}
	return paths
}

// monitorImageDisks stops the child before it can continue writing after free
// headroom disappears. OS allocation and concurrent programs can race polling;
// this intentionally does not claim to be a hard disk quota.
func monitorImageDisks(ctx context.Context, cancel context.CancelFunc, paths []string) <-chan error {
	result := make(chan error, 1)
	if mib, _ := ctx.Value(diskReserveKey{}).(int); mib <= 0 || ctx.Err() != nil {
		close(result)
		return result
	}
	go func() {
		defer close(result)
		ticker := time.NewTicker(time.Second)
		defer ticker.Stop()
		watched := imageDiskWatchPaths(paths, DiskFilesystem)
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				for _, path := range watched {
					if err := CheckDiskSpace(ctx, path, 0); err != nil && ctx.Err() == nil {
						result <- err
						cancel()
						return
					}
				}
			}
		}
	}()
	return result
}
