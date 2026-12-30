package server

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestMiniMaxShutdownRetriesIndependentJobRecords(t *testing.T) {
	for _, scenario := range []string{"voice-failure", "blocked-record"} {
		t.Run(scenario, func(t *testing.T) {
			v := &imageService{root: t.TempDir()}
			first := pausedVideoFixture(v.root, "first", "")
			second := pausedVideoFixture(v.root, "second", "")
			v.jobs = []*imageJob{first, second}
			history := filepath.Join(v.root, "jobs.json")
			record := func(job *imageJob) string {
				return filepath.Join(v.root, "job-state", job.ID+".json")
			}
			// Both attempts paused before any windows were saved. The second
			// was requeued and cancelled, leaving its sample owned by the last
			// durable request until either cancellation record succeeds.
			now := time.Now().UTC()
			for _, job := range v.jobs {
				job.Video.History = nil
				job.FinishedAt, job.ResumeFromStart = &now, true
				job.voiceReference = []byte(job.ID)
				job.VoiceDigest = videoVoiceDigest(job.voiceReference)
				require.NoError(t, job.saveResumeVoice())
			}
			second.Status, second.Phase = "cancelled", "cancelled"
			voice := second.videoCheckpointPath() + ".voice"
			require.NoError(t, os.Mkdir(history, 0700))
			for _, job := range v.jobs {
				require.NoError(t, os.MkdirAll(record(job), 0700))
				v.persistImageJobStateLocked(job)
				require.True(t, job.historyPending)
			}
			require.FileExists(t, voice)
			require.NoError(t, os.Remove(record(second)))

			if scenario == "voice-failure" {
				require.NoError(t, os.Remove(history))
				require.NoError(t, os.Remove(first.videoCheckpointPath()+".voice"))
				first.Config.MinFreeDiskMiB = 1 << 30
				require.ErrorIs(t, v.saveVideoCheckpoints(), imagegen.ErrInsufficientDiskSpace)
				require.False(t, first.historyPending)
				require.Equal(t, []byte(first.ID), first.voiceReference)
				data, err := os.ReadFile(history)
				require.NoError(t, err)
				var saved []imageJob
				require.NoError(t, json.Unmarshal(data, &saved))
				require.Len(t, saved, 2)
				require.Contains(t, saved[0].PersistenceError, "voz")
				require.Equal(t, "cancelled", saved[1].Status)
				require.Empty(t, saved[1].PersistenceError)
				first.Config.MinFreeDiskMiB = 0
				require.NoError(t, v.saveVideoCheckpoints())
				require.Empty(t, first.PersistenceError)
				require.FileExists(t, first.videoCheckpointPath()+".voice")
				data, err = os.ReadFile(history)
				require.NoError(t, err)
				require.NotContains(t, string(data), "persistence_error")
			} else {
				require.ErrorContains(t, v.saveVideoCheckpoints(), first.ID)
				require.True(t, first.historyPending)
				data, err := os.ReadFile(record(second))
				require.NoError(t, err)
				var saved imageJob
				require.NoError(t, json.Unmarshal(data, &saved))
				require.Equal(t, "cancelled", saved.Status)
				require.Empty(t, saved.PersistenceError)
				require.NoError(t, os.Remove(record(first)))
				require.NoError(t, v.saveVideoCheckpoints())
				require.False(t, first.historyPending)
				require.FileExists(t, record(first))
			}
			require.False(t, second.historyPending)
			require.NoFileExists(t, voice)
		})
	}
}
