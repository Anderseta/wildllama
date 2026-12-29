package imagegen

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/require"
)

func TestMiniMaxManifestRechecksBytesAndOwnsSlices(t *testing.T) {
	cfg, _ := cudaImageFixture(t)
	path := filepath.Join(filepath.Dir(cfg.RunnerPath), "wildimage-runtime.json")
	before, err := os.Stat(path)
	require.NoError(t, err)
	first, err := readRuntimeManifest(path)
	require.NoError(t, err)
	first.Build.Inputs[0].Name = "mutated"
	first.Files[0].Name = "mutated"
	current, err := readRuntimeManifest(path)
	require.NoError(t, err)
	require.NotEqual(t, "mutated", current.Build.Inputs[0].Name)
	require.Equal(t, "sd-cli.exe", current.Files[0].Name)
	current.Revision = "edited"
	writeImageFixtureManifest(t, filepath.Dir(path), current)
	require.NoError(t, os.Chtimes(path, before.ModTime(), before.ModTime()))
	after, err := os.Stat(path)
	require.NoError(t, err)
	require.Equal(t, before.Size(), after.Size())
	refreshed, err := readRuntimeManifest(path)
	require.NoError(t, err)
	require.Equal(t, current, refreshed)
	require.NoError(t, os.WriteFile(path, []byte("{"), 0600))
	_, err = readRuntimeManifest(path)
	require.Error(t, err)
}

func TestMiniMaxPreflightStopsBeforeIO(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	e := &Engine{config: Config{RunnerPath: "missing"}}
	s := e.StatusContext(ctx)
	require.False(t, s.Ready)
	require.Equal(t, context.Canceled.Error(), s.Error)
}
