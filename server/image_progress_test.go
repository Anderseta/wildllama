package server

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestImageQueueActiveOutsideHistoryBudget(t *testing.T) {
	_, service, router, _, _ := newImageBatchTestService(t)
	service.jobs = []*imageJob{
		{ID: "running", Kind: "generate", Status: "running"},
		{ID: "waiting", Kind: "generate", Status: "queued"},
	}
	for n := range 25 {
		service.jobs = append(service.jobs, &imageJob{ID: fmt.Sprint(n), Kind: "import", Status: "completed"})
	}
	service.jobs = append(service.jobs, &imageJob{ID: "cleared", Status: "completed", HistoryCleared: true}, &imageJob{ID: "video", Kind: "video", Status: "running"})
	const path = "/api/images/jobs?summary=true&compact=true&paged=true&history_limit="
	get := func(query string) []imageJob {
		t.Helper()
		r := imageTestHTTP(router, "GET", path+query, nil, "")
		require.Equal(t, 200, r.Code)
		var result struct{ Jobs []imageJob }
		require.NoError(t, json.Unmarshal(r.Body.Bytes(), &result))
		return result.Jobs
	}
	page := get("20")
	require.Len(t, page, 22)
	require.Equal(t, "24", page[0].ID)
	require.Equal(t, "5", page[19].ID)
	require.Equal(t, "waiting", page[20].ID)
	require.Equal(t, "running", page[21].ID)
	require.Equal(t, page[20:], get("20&before=5"))
	require.Equal(t, 400, imageTestHTTP(router, "GET", path+"0", nil, "").Code)
}

func TestImageQueueCancelWithoutSessionIsCompactAndSticky(t *testing.T) {
	_, service, router, _, _ := newImageBatchTestService(t)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	job := &imageJob{ID: "batch", Kind: "generate", Status: "running", Phase: "sampling", cancel: cancel,
		Progress: imageProgress{Current: 3, Total: 8, SamplingCurrent: 3, SamplingTotal: 8}}
	for i := range 998 {
		job.Results = append(job.Results, imageAsset{JobID: job.ID, BatchIndex: i + 1, Path: strings.Repeat("x", 2400)})
	}
	job.Result = &job.Results[0]
	service.jobs = []*imageJob{job}
	reply := imageTestHTTP(router, "POST", "/api/images/jobs/batch/cancel?compact=true", nil, "")
	require.Equal(t, 200, reply.Code)
	require.ErrorIs(t, ctx.Err(), context.Canceled)
	require.Less(t, reply.Body.Len(), 4096)
	var ack struct{ Job imageJob }
	require.NoError(t, json.Unmarshal(reply.Body.Bytes(), &ack))
	require.Equal(t, "cancelling", ack.Job.Phase)
	require.Equal(t, 998, ack.Job.ResultCount)
	require.Empty(t, ack.Job.Results)
	require.Nil(t, ack.Job.Result)
	require.Len(t, job.Results, 998)
	require.NotNil(t, job.Result)
	service.update(job, "sampling", "late", 4, 8)
	service.updateDownload(job, imagegen.DownloadProgress{Phase: "late"})
	require.Equal(t, "cancelling", job.Phase)
	require.Zero(t, job.Progress.SamplingCurrent)
	require.Zero(t, job.Progress.Total)
}

func TestImageQueueCompactAndChatPagination(t *testing.T) {
	_, v, router, _, _ := newImageBatchTestService(t)
	for i := 0; i < 6; i++ {
		job := &imageJob{ID: fmt.Sprint(i), SessionID: "chat", Status: "completed", Generation: &imageGenerationSummary{Count: 1000}}
		for j := 0; j < 1000; j++ {
			job.Results = append(job.Results, imageAsset{JobID: job.ID, BatchIndex: j + 1, Path: strings.Repeat("x", 300)})
		}
		job.Result = &job.Results[0]
		v.jobs = append(v.jobs, job)
	}
	type response struct {
		Jobs   []imageJob
		Before string `json:"next_before"`
	}
	get := func(url string) response {
		t.Helper()
		reply := imageTestHTTP(router, "GET", "/api/images/jobs?paged=true&"+url, nil, "")
		require.Equal(t, 200, reply.Code)
		require.Less(t, reply.Body.Len(), 2<<20)
		var page response
		require.NoError(t, json.Unmarshal(reply.Body.Bytes(), &page))
		return page
	}
	summary := get("summary=true&compact=true&limit=20")
	require.Len(t, summary.Jobs, 6)
	require.Empty(t, summary.Jobs[0].Results)
	require.Equal(t, 1000, summary.Jobs[0].Result.BatchIndex)
	require.Equal(t, 1000, summary.Jobs[0].ResultCount)
	require.Equal(t, 1000, summary.Jobs[0].BatchCount)
	require.Equal(t, 1, v.jobs[5].Result.BatchIndex)
	for cursor, index := "", 5; index >= 0; index-- {
		page := get("summary=true&compact=true&limit=1&before=" + cursor)
		require.Len(t, page.Jobs, 1)
		require.Equal(t, fmt.Sprint(index), page.Jobs[0].ID)
		cursor = page.Before
		require.Equal(t, index > 0, cursor != "")
	}
	for cursor, index := "", 5; index >= 0; {
		page := get("session_id=chat&before=" + cursor)
		require.NotEmpty(t, page.Jobs)
		for _, job := range page.Jobs {
			require.Equal(t, fmt.Sprint(index), job.ID)
			require.Len(t, job.Results, 1000)
			index--
		}
		cursor = page.Before
		require.Equal(t, index >= 0, cursor != "")
	}
	for i := range v.jobs[5].Results {
		v.jobs[5].Results[i].Path = strings.Repeat("y", 2600)
	}
	oversize := get("session_id=chat&limit=1")
	require.Equal(t, 1000, oversize.Jobs[0].ResultCount)
	require.Nil(t, oversize.Jobs[0].Result)
	meta := imageTestHTTP(router, "GET", "/api/images/jobs/5?metadata_only=true", nil, "")
	require.Equal(t, 200, meta.Code)
	require.Contains(t, meta.Body.String(), `"result_count":1000`)
	require.NotContains(t, meta.Body.String(), `"results"`)
	reply := imageTestHTTP(router, "GET", "/api/images/jobs/5?results_from=992", nil, "")
	var tail struct{ Images []imageAsset }
	require.NoError(t, json.Unmarshal(reply.Body.Bytes(), &tail))
	require.Len(t, tail.Images, 8)
	require.Equal(t, 1000, tail.Images[7].BatchIndex)
	require.Equal(t, 409, imageTestHTTP(router, "GET", "/api/images/jobs?paged=true&session_id=chat&before=missing", nil, "").Code)
}

func TestImageSamplingCountersSurviveComponentTransitions(t *testing.T) {
	v := &imageService{}
	job := &imageJob{}
	v.setImageBatchProgress(job, 1, 2)
	v.update(job, "sampling", "", 2, 6)
	for _, phase := range []string{"loading_diffusion", "encoding", "decoding", "saving"} {
		v.update(job, phase, "", 128, 128)
		require.Equal(t, int64(2), job.Progress.SamplingCurrent)
		require.Equal(t, int64(6), job.Progress.SamplingTotal)
	}
	v.update(job, "starting", "retry", 0, 0)
	require.Zero(t, job.Progress.SamplingTotal)
	v.update(job, "sampling", "", 6, 6)
	v.setImageBatchProgress(job, 2, 2)
	require.Zero(t, job.Progress.SamplingTotal)
}

func TestImageJobSummaryIsBoundedAndDoesNotMutateHistory(t *testing.T) {
	_, service, router, _, _ := newImageBatchTestService(t)
	service.jobs = []*imageJob{
		{ID: "older", SessionID: "a", Status: "completed"},
		{ID: "other-chat", SessionID: "b", Status: "completed"},
		{ID: "latest", SessionID: "a", Status: "running", Generation: &imageGenerationSummary{Prompt: "preserve"}, Progress: imageProgress{SamplingCurrent: 2, SamplingTotal: 6}},
	}
	r := imageTestHTTP(router, "GET", "/api/images/jobs?summary=true&limit=1&session_id=a", nil, "")
	require.Equal(t, 200, r.Code)
	var result struct {
		Jobs []imageJob `json:"jobs"`
	}
	require.NoError(t, json.Unmarshal(r.Body.Bytes(), &result))
	require.Len(t, result.Jobs, 1)
	require.Equal(t, "latest", result.Jobs[0].ID)
	require.Nil(t, result.Jobs[0].Generation)
	require.Equal(t, int64(2), result.Jobs[0].Progress.SamplingCurrent)
	require.Equal(t, "preserve", service.jobs[2].Generation.Prompt)
	for _, invalid := range []string{"-1", "0", "201", "invalid"} {
		r = imageTestHTTP(router, "GET", "/api/images/jobs?limit="+invalid, nil, "")
		require.Equal(t, 400, r.Code)
	}
}
