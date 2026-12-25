package server

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"hash/crc32"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestMediaQueueHistoryKeepsRecentResultsAlongsidePausedVideos(t *testing.T) {
	_, svc, router, _, _ := newImageTestService(t)
	p := defaultVideoProfile()
	for range 200 {
		svc.jobs = append(svc.jobs, &imageJob{ID: newImageID(), Kind: "video", Status: "paused", Video: &p.VideoOptions,
			Generation: &imageGenerationSummary{Profile: p.runtimeProfile("i2v")}, VideoWorkDir: svc.root})
	}
	for range 201 {
		svc.jobs = append(svc.jobs, &imageJob{ID: newImageID(), Kind: "generate", Status: "completed"})
	}
	first, oldest, latest := svc.jobs[0], svc.jobs[200], svc.jobs[400]
	require.NoError(t, svc.persistJobsLocked())
	fetch := func(job *imageJob) int { return imageTestHTTP(router, "GET", "/api/images/jobs/"+job.ID, nil, "").Code }
	require.Equal(t, 200, fetch(latest))
	require.Equal(t, 404, fetch(oldest))
	require.Len(t, svc.jobs, 400)
	require.Same(t, first, svc.jobs[0])
	data, err := os.ReadFile(filepath.Join(svc.root, "jobs.json"))
	require.NoError(t, err)
	var jobs []imageJob
	require.NoError(t, json.Unmarshal(data, &jobs))
	require.Len(t, jobs, len(svc.jobs))
	require.Equal(t, latest.ID, jobs[len(jobs)-1].ID)
}

func TestMediaQueueHistoryDiscoversSavedStepsBeforePruning(t *testing.T) {
	root := t.TempDir()
	t.Setenv("WILDLLAMA_IMAGES_DIR", root)
	p := defaultVideoProfile()
	p.Width, p.Height, p.Frames = 64, 64, 5
	job := &imageJob{ID: "resumable", Kind: "video", Status: "running", Video: &p.VideoOptions,
		Generation: &imageGenerationSummary{Profile: p.runtimeProfile("i2v")}, VideoWorkDir: root}
	path := job.videoCheckpointPath()
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
	buf := make([]byte, 32+job.latentSize())
	copy(buf, "WANSTEP1")
	binary.LittleEndian.PutUint32(buf[16:], 1)
	binary.LittleEndian.PutUint32(buf[24:], uint32(job.latentSize()))
	binary.LittleEndian.PutUint32(buf[28:], crc32.ChecksumIEEE(buf))
	require.NoError(t, os.WriteFile(path, buf, 0600))
	jobs := []*imageJob{job}
	for range 200 {
		jobs = append(jobs, &imageJob{ID: newImageID(), Kind: "generate", Status: "completed"})
	}
	require.NoError(t, writeImageJSON(filepath.Join(root, "jobs.json"), jobs))
	// Recovery of an unrelated committed deletion also saves the queue.
	require.NoError(t, writeImageJSON(filepath.Join(root, "video-delete.json"), videoDeletion{
		Token: "commit", IDs: []string{"deleted"}, Committed: true}))
	s := &Server{}
	t.Cleanup(s.stopImageJobs)
	svc := s.imageService()
	require.NoError(t, svc.persistJobsLocked())
	require.Equal(t, job.ID, svc.jobs[0].ID)
	require.True(t, svc.jobs[0].canResumeVideo())
	require.Equal(t, 1, svc.jobs[0].diskStep)
}

func TestMediaQueueHistoryImageAPILeavesVideosAlone(t *testing.T) {
	_, svc, router, _, _ := newImageTestService(t)
	svc.workerStarted = true
	job, err := svc.enqueue(&imageJob{Kind: "video", RequestID: "clip"})
	require.NoError(t, err)
	require.Equal(t, 404, imageTestHTTP(router, "GET", "/api/images/jobs/"+job.ID, nil, "").Code)
	for _, part := range []string{job.ID, "by-request/" + job.RequestID} {
		require.Equal(t, 404, imageTestHTTP(router, "POST", "/api/images/jobs/"+part+"/cancel", nil, "").Code)
	}
	require.NoError(t, job.ctx.Err())
	require.Equal(t, "queued", job.Status)
	require.Empty(t, svc.cancelledRequests)
	require.Equal(t, 200, imageTestHTTP(router, "POST", "/api/videos/jobs/"+job.ID+"/cancel", nil, "").Code)
	require.ErrorIs(t, job.ctx.Err(), context.Canceled)
	require.Equal(t, "cancelled", job.Status)
	require.Equal(t, 200, imageTestHTTP(router, "POST", "/api/images/jobs/by-request/future/cancel", nil, "").Code)
	_, err = svc.enqueue(&imageJob{Kind: "video", RequestID: "future"})
	require.NoError(t, err, "pre-submission image cancellations cannot cross into the video queue")
}

func TestMediaQueueHistoryPausePersistsVoiceBeforeFirstWindow(t *testing.T) {
	_, svc, router, _, _ := newImageTestService(t)
	svc.workerStarted = true
	p := defaultMiniMaxVideoProfile()
	p.Long = &imagegen.LongVideoOptions{Enabled: true, Method: "motion", Seconds: 3, Window: 39, Overlap: 22, Resume: true}
	sample := []byte("synthetic voice fixture")
	job, err := svc.enqueue(&imageJob{Kind: "video", RequestID: "pause", Video: &p.VideoOptions,
		Generation: &imageGenerationSummary{Profile: p.runtimeProfile("t2v")}, VideoWorkDir: svc.root,
		VoiceDigest: videoVoiceDigest(sample), voiceReference: sample})
	require.NoError(t, err)
	path := filepath.Join(svc.root, "jobs.json")
	original := filepath.Join(svc.root, "queued.json")
	require.NoError(t, os.Rename(path, original))
	require.NoError(t, os.Mkdir(path, 0700))
	pause := func() int { return imageTestHTTP(router, "POST", "/api/videos/jobs/"+job.ID+"/pause", nil, "").Code }
	require.Equal(t, 500, pause())
	require.Empty(t, svc.queue)
	require.Equal(t, "paused", job.Status)
	require.NotEmpty(t, job.PersistenceError)
	require.NoError(t, os.Remove(path))
	require.NoError(t, os.Rename(original, path))
	voicePath := job.videoCheckpointPath() + ".voice"
	require.FileExists(t, voicePath)
	require.NoError(t, os.Remove(voicePath))
	require.NoError(t, os.Mkdir(voicePath, 0700))
	require.Equal(t, 500, pause())
	require.Contains(t, job.PersistenceError, "voz")
	require.NoError(t, os.Remove(voicePath))
	require.Equal(t, 202, pause())
	require.Empty(t, job.PersistenceError)
	require.NoFileExists(t, filepath.Join(svc.root, "job-state", job.ID+".json"))
	// Read the saved pause before orderly shutdown has a chance to save voice data.
	data, err := os.ReadFile(path)
	require.NoError(t, err)
	var saved []imageJob
	require.NoError(t, json.Unmarshal(data, &saved))
	require.Len(t, saved, 1)
	require.True(t, saved[0].canResumeVideo())
	voice, err := saved[0].resumeVoice()
	require.NoError(t, err)
	require.Equal(t, sample, voice)
}

func TestMediaQueueHistoryRepairedMainRecordWinsOverStaleFallback(t *testing.T) {
	now := time.Now().UTC()
	job := &imageJob{ID: "repaired", Kind: "generate", Status: "cancelled", FinishedAt: &now}
	svc := &imageService{root: t.TempDir(), jobs: []*imageJob{job}}
	stale := *job
	stale.PersistenceError = "previous write failed"
	require.NoError(t, writeImageJSON(filepath.Join(svc.root, "job-state", job.ID+".json"), stale))
	svc.recoverImageJobStates()
	require.Empty(t, job.PersistenceError)
}
