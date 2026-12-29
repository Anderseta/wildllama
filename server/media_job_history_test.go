package server

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestVideoHistoryStreamRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "jobs.json")
	jobs := []*imageJob{{ID: "paused", Kind: "video", Status: "paused", CheckpointStep: 3, Video: &imagegen.VideoOptions{
		WindowPrompts: []string{strings.Repeat("floresta ", 10000), "Sol <nascente>\nárvores", "Última janela"},
		Long:          &imagegen.LongVideoOptions{Enabled: true, Resume: true},
		History:       &imagegen.VideoHistory{ID: "source", Prefix: 22},
	}, voiceReference: []byte("private")}, nil, {ID: "second", Kind: "generate", Status: "completed"}}
	old, err := json.MarshalIndent(jobs, "", "  ")
	require.NoError(t, err)
	require.NoError(t, writeMediaJobs(path, jobs))
	current, err := os.ReadFile(path)
	require.NoError(t, err)
	require.Less(t, len(current), len(old))
	require.NotContains(t, string(current), "cHJpdmF0ZQ==")
	require.JSONEq(t, string(old), string(current))
	for _, input := range [][]byte{old, current, []byte("null"), []byte("[]")} {
		var standard []*imageJob
		require.NoError(t, json.Unmarshal(input, &standard))
		read, err := decodeMediaJobs(bytes.NewReader(input))
		require.NoError(t, err)
		require.Equal(t, standard, read)
	}
	// Trigger a late failure after the first record is already on disk.
	jobs[2].PriorVideoSeconds = math.NaN()
	require.Error(t, writeMediaJobs(path, jobs))
	after, err := os.ReadFile(path)
	require.NoError(t, err)
	require.Equal(t, current, after)
	files, err := os.ReadDir(filepath.Dir(path))
	require.NoError(t, err)
	require.Len(t, files, 1)
}

func TestVideoHistoryStreamRejectsPartialQueue(t *testing.T) {
	for _, input := range []string{"", "{}", "null {}", "[1]", "[null,", "[{},]", "[null]true", "[]]", "[{},null]null", "[{},{}] {", "[{} {", "[{},{}"} {
		jobs, err := decodeMediaJobs(strings.NewReader(input))
		require.Error(t, err, input)
		require.Nil(t, jobs, input)
	}
}
