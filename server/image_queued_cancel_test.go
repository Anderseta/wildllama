package server

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestImageQueuedCancelRecoversAfterHistoryWriteFailure(t *testing.T) {
	_, service, router, _, _ := newImageTestService(t)
	service.workerStarted = true // Hold the job in the queue.
	job, err := service.enqueue(imageLifecycleJob(service, ""))
	require.NoError(t, err)
	history := filepath.Join(service.root, "jobs.json")
	original := filepath.Join(service.root, "queued.json")
	require.NoError(t, os.Rename(history, original))
	require.NoError(t, os.Mkdir(history, 0700))
	url := "/api/images/jobs/" + job.ID + "/cancel"
	response := imageTestHTTP(router, "POST", url, nil, "")
	require.Equal(t, 500, response.Code, response.Body.String())
	require.Empty(t, service.queue)
	require.Equal(t, "cancelled", job.Status)
	require.NotNil(t, job.FinishedAt)
	finished := *job.FinishedAt
	require.NoError(t, os.Remove(history))
	require.NoError(t, os.Rename(original, history))

	// A restart sees the old queued history and the independent cancellation.
	t.Setenv("WILDLLAMA_IMAGES_DIR", service.root)
	restarted := &Server{}
	t.Cleanup(restarted.stopImageJobs)
	recovered := restarted.imageService()
	require.Len(t, recovered.jobs, 1)
	require.Equal(t, "cancelled", recovered.jobs[0].Status)
	require.Equal(t, &finished, recovered.jobs[0].FinishedAt)

	// A retry in the original process must repair the main history as well.
	response = imageTestHTTP(router, "POST", url, nil, "")
	require.Equal(t, 200, response.Code, response.Body.String())
	require.Empty(t, job.PersistenceError)
	require.NoFileExists(t, filepath.Join(service.root, "job-state", job.ID+".json"))
	data, err := os.ReadFile(history)
	require.NoError(t, err)
	var saved []imageJob
	require.NoError(t, json.Unmarshal(data, &saved))
	require.Len(t, saved, 1)
	require.Equal(t, "cancelled", saved[0].Status)
	require.Equal(t, &finished, saved[0].FinishedAt)
}

func TestImageCancelRetriesLostWorkerHistoryWithCompactAck(t *testing.T) {
	_, service, router, _, _ := newImageTestService(t)
	service.workerStarted = true
	job, err := service.enqueue(imageLifecycleJob(service, ""))
	require.NoError(t, err)
	require.Same(t, job, <-service.queue)
	started := time.Now().UTC()
	job.StartedAt, job.Status, job.executing = &started, "running", true
	for i := range 64 {
		job.Results = append(job.Results, imageAsset{JobID: job.ID, BatchIndex: i + 1, Path: strings.Repeat("x", 1024)})
	}
	require.NoError(t, service.persistJobsLocked())
	url := "/api/images/jobs/" + job.ID + "/cancel?compact=true"
	require.Equal(t, 200, imageTestHTTP(router, "POST", url, nil, "").Code)
	require.Equal(t, "cancelling", job.Phase)

	// Simulate the worker's terminal write, losing both the main snapshot
	// and its recovery record after the cancellation was acknowledged.
	history := filepath.Join(service.root, "jobs.json")
	recovery := filepath.Join(service.root, "job-state", job.ID+".json")
	require.NoError(t, os.Rename(history, history+".old"))
	require.NoError(t, os.Mkdir(history, 0700))
	require.NoError(t, os.MkdirAll(recovery, 0700))
	finished := time.Now().UTC()
	job.FinishedAt, job.executing = &finished, false
	job.finishVideoInterruption(false)
	service.persistImageJobStateLocked(job)
	require.True(t, job.historyPending)
	failed := imageTestHTTP(router, "POST", url, nil, "")
	require.Equal(t, 500, failed.Code)
	require.Less(t, failed.Body.Len(), 8192)
	var ack struct{ Job imageJob }
	require.NoError(t, json.Unmarshal(failed.Body.Bytes(), &ack))
	require.Equal(t, 64, ack.Job.ResultCount)
	require.Empty(t, ack.Job.Results)
	require.NotEmpty(t, ack.Job.PersistenceError)

	require.NoError(t, os.Remove(history))
	require.NoError(t, os.Rename(history+".old", history))
	require.NoError(t, os.Remove(recovery))
	require.Equal(t, 200, imageTestHTTP(router, "POST", url, nil, "").Code)
	require.False(t, job.historyPending)
	require.Empty(t, job.PersistenceError)
	data, err := os.ReadFile(history)
	require.NoError(t, err)
	var saved []imageJob
	require.NoError(t, json.Unmarshal(data, &saved))
	require.Len(t, saved, 1)
	require.Equal(t, "cancelled", saved[0].Status)
	require.Equal(t, &finished, saved[0].FinishedAt)
	require.Len(t, saved[0].Results, 64)
}

func TestImageQueuedCancelPublishesTerminalBeforeActiveJobFinishes(t *testing.T) {
	for _, byRequest := range []bool{false, true} {
		t.Run(map[bool]string{false: "job-id", true: "request-id"}[byRequest], func(t *testing.T) {
			_, service, router, events, runner := newImageBatchTestService(t)
			runner.blockAt, runner.blocked = 1, make(chan struct{})
			release := make(chan struct{})
			runner.release = release
			first, err := service.enqueue(imageLifecycleJob(service, ""))
			require.NoError(t, err)
			select {
			case <-runner.blocked:
			case <-time.After(time.Second):
				t.Fatal("first image did not begin")
			}
			queued := imageLifecycleJob(service, "")
			queued.RequestID = "cancel-queued-request"
			queued, err = service.enqueue(queued)
			require.NoError(t, err)
			url := "/api/images/jobs/" + queued.ID + "/cancel"
			if byRequest {
				url = "/api/images/jobs/by-request/" + queued.RequestID + "/cancel"
			}
			response := imageTestHTTP(router, "POST", url, nil, "")
			require.Equal(t, 200, response.Code, response.Body.String())
			var result struct {
				Job imageJob `json:"job"`
			}
			require.NoError(t, json.Unmarshal(response.Body.Bytes(), &result))
			require.Equal(t, "cancelled", result.Job.Status)
			require.NotNil(t, result.Job.FinishedAt)
			require.Nil(t, result.Job.StartedAt)
			data, err := os.ReadFile(filepath.Join(service.root, "jobs.json"))
			require.NoError(t, err)
			var saved []imageJob
			require.NoError(t, json.Unmarshal(data, &saved))
			require.Len(t, saved, 2)
			require.Equal(t, "running", saved[0].Status)
			require.Equal(t, "cancelled", saved[1].Status)
			require.Equal(t, result.Job.FinishedAt, saved[1].FinishedAt)
			following, err := service.enqueue(imageLifecycleJob(service, ""))
			require.NoError(t, err)
			close(release)
			waitImageBatchTerminal(t, service, first)
			waitImageBatchTerminal(t, service, following)
			runner.mu.Lock()
			calls := append([]imagegen.Request(nil), runner.calls...)
			runner.mu.Unlock()
			require.Len(t, calls, 2)
			require.Contains(t, calls[0].OutputPath, first.ID)
			require.Contains(t, calls[1].OutputPath, following.ID)
			require.Equal(t, 2, countImageEvent(events, "suspend_text"))
			require.Equal(t, 2, countImageEvent(events, "restore_text"))
			service.mu.Lock()
			status, finishedAt, startedAt := queued.Status, queued.FinishedAt, queued.StartedAt
			service.mu.Unlock()
			require.Equal(t, "cancelled", status)
			require.Equal(t, result.Job.FinishedAt, finishedAt)
			require.Nil(t, startedAt)
		})
	}
}

func TestImageQueuedCancelReclaimsFullQueueWithoutReorderingSurvivors(t *testing.T) {
	_, service, router, events, runner := newImageBatchTestService(t)
	runner.blockAt, runner.blocked = 1, make(chan struct{})
	release := make(chan struct{})
	runner.release = release
	first, err := service.enqueue(imageLifecycleJob(service, ""))
	require.NoError(t, err)
	select {
	case <-runner.blocked:
	case <-time.After(time.Second):
		t.Fatal("first image did not begin")
	}
	queued := make([]*imageJob, cap(service.queue))
	for i := range queued {
		queued[i], err = service.enqueue(imageLifecycleJob(service, ""))
		require.NoError(t, err)
	}
	_, err = service.enqueue(imageLifecycleJob(service, ""))
	require.ErrorIs(t, err, errImageGPUQueueFull)
	cancelled := len(queued) / 2
	response := imageTestHTTP(router, "POST", "/api/images/jobs/"+queued[cancelled].ID+"/cancel", nil, "")
	require.Equal(t, 200, response.Code, response.Body.String())
	replacement, err := service.enqueue(imageLifecycleJob(service, ""))
	require.NoError(t, err, "canceling a queued request must reclaim capacity before the active image finishes")
	close(release)
	// Apply the existing per-job deadline to each survivor. Persisting a
	// full queue can take longer than one job on a busy disk.
	waitImageBatchTerminal(t, service, first)
	expected := []string{first.ID}
	for i, job := range queued {
		if i != cancelled {
			waitImageBatchTerminal(t, service, job)
			expected = append(expected, job.ID)
		}
	}
	waitImageBatchTerminal(t, service, replacement)
	expected = append(expected, replacement.ID)
	runner.mu.Lock()
	actual := make([]string, len(runner.calls))
	for i, call := range runner.calls {
		actual[i] = filepath.Base(filepath.Dir(call.OutputPath))
	}
	runner.mu.Unlock()
	require.Equal(t, expected, actual)
	require.Equal(t, len(expected), countImageEvent(events, "suspend_text"))
	require.Equal(t, len(expected), countImageEvent(events, "restore_text"))
}
