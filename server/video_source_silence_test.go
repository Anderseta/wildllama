package server

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestMiniMaxPreparedSourceSilence(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	meta := imagegen.VideoSource{ID: "silent", Width: 64, Height: 64, Frames: 48}
	file := v.sourcePath(meta.ID)
	require.NoError(t, os.MkdirAll(filepath.Dir(file), 0700))
	require.NoError(t, os.WriteFile(file, []byte("prepared"), 0600))
	require.NoError(t, v.publishVideoSource(t.Context(), meta, func(response gin.H) error {
		require.Equal(t, meta, response["source"])
		return nil
	}))
	read := func() bool {
		t.Helper()
		src, err := v.openVideoSource(meta.ID, false)
		require.NoError(t, err)
		require.NoError(t, src.file.Close())
		return src.syntheticAudio
	}
	var stored storedVideoSource
	data, err := os.ReadFile(file + ".json")
	require.NoError(t, err)
	require.NoError(t, json.Unmarshal(data, &stored))
	require.True(t, stored.SyntheticAudio)
	require.Equal(t, stored.Stamp != "", read())
	stored.Audio = true
	require.NoError(t, writeImageJSON(file+".json", stored))
	require.False(t, read())
	stored.Audio = false
	stored.SyntheticAudio = false
	require.NoError(t, writeImageJSON(file+".json", stored))
	require.False(t, read())
	stored.SyntheticAudio = true
	stored.Stamp = ""
	require.NoError(t, writeImageJSON(file+".json", stored))
	require.False(t, read())
}
