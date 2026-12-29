package server

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"hash/crc32"
	"os"
	"path/filepath"
	"strconv"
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

func writeQueueHistoryStep(t *testing.T, job *imageJob) {
	t.Helper()
	path := job.videoCheckpointPath()
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
	buf := make([]byte, 32+job.latentSize())
	copy(buf, "WANSTEP1")
	binary.LittleEndian.PutUint32(buf[16:], 1)
	binary.LittleEndian.PutUint32(buf[24:], uint32(job.latentSize()))
	binary.LittleEndian.PutUint32(buf[28:], crc32.ChecksumIEEE(buf))
	require.NoError(t, os.WriteFile(path, buf, 0600))
}

func TestMediaQueueHistoryDiscoversSavedStepsBeforePruning(t *testing.T) {
	root := t.TempDir()
	t.Setenv("WILDLLAMA_IMAGES_DIR", root)
	p := defaultVideoProfile()
	p.Width, p.Height, p.Frames = 64, 64, 5
	job := &imageJob{ID: "resumable", Kind: "video", Status: "running", Video: &p.VideoOptions,
		Generation: &imageGenerationSummary{Profile: p.runtimeProfile("i2v")}, VideoWorkDir: root}
	writeQueueHistoryStep(t, job)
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

func TestMediaQueueHistoryInterruptedResumeKeepsPausedInputs(t *testing.T) {
	for _, phase := range []string{"queued", "running"} {
		t.Run(phase, func(t *testing.T) {
			_, svc, _, _, _ := newImageTestService(t)
			svc.workerStarted = true
			job := pausedVideoFixture(svc.root, "paused", "source")
			seed := int64(19)
			job.Generation.Profile.Seed = &seed
			svc.jobs = []*imageJob{job}
			path := preparedVideoFixture(t, svc.root, "source")
			require.NoError(t, writeImageJSON(path+".json", imagegen.VideoSource{
				ID: "source", Frames: job.Video.History.Frames,
				Width: job.Generation.Profile.Width, Height: job.Generation.Profile.Height,
			}))
			require.NoError(t, svc.detachVideoSource("source"))
			code, response := svc.resumeVideo(job.ID)
			require.Equal(t, 202, code, response)
			if phase == "running" {
				current := <-svc.queue
				now := time.Now().UTC()
				current.StartedAt, current.Status = &now, "running"
				require.NoError(t, svc.persistJobsLocked())
			}
			// No first window exists yet. Simulate power loss without shutdown.
			t.Setenv("WILDLLAMA_IMAGES_DIR", svc.root)
			restarted := &Server{}
			t.Cleanup(restarted.stopImageJobs)
			recovered := restarted.imageService()
			require.Empty(t, recovered.queue)
			require.FileExists(t, path)
			require.FileExists(t, path+".detached")
			require.Len(t, recovered.jobs, 1)
			require.Equal(t, "paused", recovered.jobs[0].Status)
			require.Zero(t, recovered.jobs[0].resumableStep())
			recovered.workerStarted = true
			code, response = recovered.resumeVideo(job.ID)
			require.Equal(t, 202, code, response)
			require.Equal(t, &seed, recovered.jobs[0].Generation.Profile.Seed)
		})
	}
}

func TestMediaQueueHistoryVideoCancellationStopsLiveControls(t *testing.T) {
	_, svc, router, _, _ := newImageTestService(t)
	job := pausedVideoFixture(svc.root, "active", "clip")
	job.ctx, job.cancel = context.WithCancel(svc.ctx)
	job.Status, job.Phase = "running", "sampling"
	job.projection = &imagegen.VideoProjection{}
	job.Progress = imageProgress{VideoPercent: 37, VideoETASeconds: 50}
	svc.jobs = []*imageJob{job}
	require.True(t, cloneImageJobLocked(job).CanPause)
	require.True(t, cloneImageJobLocked(job).CanProject)
	response := imageTestHTTP(router, "POST", "/api/videos/jobs/active/cancel", nil, "")
	require.Equal(t, 200, response.Code)
	require.ErrorIs(t, job.ctx.Err(), context.Canceled)
	var ack struct{ Job imageJob }
	require.NoError(t, json.Unmarshal(response.Body.Bytes(), &ack))
	svc.updateImageProgress(job, imagegen.Progress{Phase: "sampling", VideoPercent: 38, VideoETASeconds: 49})
	poll := imageTestHTTP(router, "GET", "/api/videos/jobs?queue=true", nil, "")
	var summary struct{ Jobs []imageJob }
	require.NoError(t, json.Unmarshal(poll.Body.Bytes(), &summary))
	require.Len(t, summary.Jobs, 1)
	for _, snapshot := range []imageJob{ack.Job, summary.Jobs[0]} {
		require.Equal(t, "running", snapshot.Status)
		require.Equal(t, "cancelling", snapshot.Phase)
		require.False(t, snapshot.CanPause)
		require.False(t, snapshot.CanProject)
		require.Zero(t, snapshot.Progress.VideoETASeconds)
		require.Equal(t, 37, snapshot.Progress.VideoPercent)
	}
}

func TestMediaQueueHistoryDuplicateCancellationPreservesOtherRequests(t *testing.T) {
	_, svc, router, _, _ := newImageTestService(t)
	svc.workerStarted = true
	expires := time.Now().Add(time.Minute)
	for n := range 128 {
		svc.cancelledRequests[strconv.Itoa(n)] = expires.Add(time.Duration(n) * time.Second)
	}
	reply := imageTestHTTP(router, "POST", "/api/images/jobs/by-request/127/cancel", nil, "")
	require.Equal(t, 200, reply.Code)
	job := imageLifecycleJob(svc, "")
	job.RequestID = "0"
	_, err := svc.enqueue(job)
	require.ErrorContains(t, err, "cancelled before submission")
	require.Empty(t, svc.queue)
}

func TestMediaQueueHistoryIgnoresForeignTerminalRecord(t *testing.T) {
	now := time.Now().UTC()
	job := &imageJob{ID: "attempt", Kind: "generate", RequestID: "a", Fingerprint: "original", Status: "interrupted"}
	svc := &imageService{root: t.TempDir(), jobs: []*imageJob{job}}
	other := *job
	other.Status, other.FinishedAt, other.Fingerprint = "completed", &now, "different"
	require.NoError(t, writeImageJSON(filepath.Join(svc.root, "job-state", job.ID+".json"), other))
	svc.recoverImageJobStates()
	require.Equal(t, "interrupted", job.Status)
	require.Equal(t, "original", job.Fingerprint)
}

func TestMediaQueueHistoryDamagedPauseDoesNotStartOver(t *testing.T) {
	_, svc, _, _, _ := newImageTestService(t)
	svc.workerStarted = true
	job := pausedVideoFixture(svc.root, "paused", "unused")
	job.Video.History = nil
	job.Generation.Profile.Width, job.Generation.Profile.Height = 64, 64
	svc.jobs = []*imageJob{job}
	path := job.videoCheckpointPath()
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
	require.NoError(t, os.WriteFile(path, []byte("corrupt checkpoint"), 0600))
	job.discoverSavedStep()
	require.NotEmpty(t, job.PersistenceError)
	code, _ := svc.resumeVideo(job.ID)
	require.Equal(t, 409, code)
	require.Same(t, job, svc.jobs[0])
	require.Empty(t, svc.queue)
	require.FileExists(t, path)
	writeQueueHistoryStep(t, job)
	code, response := svc.resumeVideo(job.ID)
	require.Equal(t, 202, code, response)
	require.Equal(t, 1, svc.jobs[0].diskStep)
	require.False(t, svc.jobs[0].ResumeFromStart)
	require.Nil(t, svc.jobs[0].checkpoint)
}

func TestMediaQueueHistoryMissingStepDoesNotStartOver(t *testing.T) {
	_, svc, _, _, _ := newImageTestService(t)
	svc.workerStarted = true
	job := pausedVideoFixture(svc.root, "paused", "unused")
	job.Video.History = nil
	job.Generation.Profile.Width, job.Generation.Profile.Height = 64, 64
	svc.jobs = []*imageJob{job}
	writeQueueHistoryStep(t, job)
	job.discoverSavedStep()
	require.Equal(t, 1, job.diskStep)
	svc.persistImageJobStateLocked(job)
	require.NoError(t, os.Remove(job.videoCheckpointPath()))
	data, err := os.ReadFile(filepath.Join(svc.root, "jobs.json"))
	require.NoError(t, err)
	var jobs []*imageJob
	require.NoError(t, json.Unmarshal(data, &jobs))
	svc.jobs, job = jobs, jobs[0]
	job.discoverSavedStep()
	require.NotEmpty(t, job.PersistenceError)
	require.Zero(t, cloneImageJobLocked(job).CheckpointStep)
	code, _ := svc.resumeVideo(job.ID)
	require.Equal(t, 409, code)
	require.Empty(t, svc.queue)
	writeQueueHistoryStep(t, job)
	code, response := svc.resumeVideo(job.ID)
	require.Equal(t, 202, code, response)
	require.Equal(t, 1, svc.jobs[0].diskStep)
}

func TestMediaQueueHistoryPreservesUnavailableStepUntilRepair(t *testing.T) {
	for _, status := range []string{"failed", "cancelled", "interrupted"} {
		t.Run(status, func(t *testing.T) {
			_, svc, router, _, _ := newImageTestService(t)
			svc.workerStarted = true
			job := pausedVideoFixture(svc.root, "recoverable", "clip")
			job.Generation.Profile.Width, job.Generation.Profile.Height = 64, 64
			job.Status, job.Phase, job.CheckpointStep = status, status, 1
			svc.jobs = []*imageJob{job}
			path := preparedVideoFixture(t, svc.root, "clip")
			require.NoError(t, writeImageJSON(path+".json", imagegen.VideoSource{
				ID: "clip", Width: 64, Height: 64, Frames: job.Video.History.Frames,
			}))
			job.discoverSavedStep()
			if status == "interrupted" {
				require.Equal(t, "paused", job.Status)
			} else if status == "cancelled" {
				diagnostic := job.PersistenceError
				require.NotEmpty(t, diagnostic)
				require.Equal(t, 200, imageTestHTTP(router, "POST", "/api/videos/jobs/"+job.ID+"/cancel", nil, "").Code)
				require.Equal(t, diagnostic, job.PersistenceError)
			}
			require.NoError(t, svc.detachVideoSource("clip"))
			require.FileExists(t, path)
			code, _ := svc.resumeVideo(job.ID)
			require.Equal(t, 409, code)
			require.Empty(t, svc.queue)
			require.Zero(t, cloneImageJobLocked(job).ResumeStep)

			// History pressure must not orphan a checkpoint during a storage outage.
			for range 200 {
				svc.jobs = append(svc.jobs, &imageJob{ID: newImageID(), Kind: "generate", Status: "completed", CreatedAt: time.Now()})
			}
			require.NoError(t, svc.persistJobsLocked())
			require.Same(t, job, svc.jobs[0])
			require.Len(t, svc.jobs, 201)
			writeQueueHistoryStep(t, job)
			code, response := svc.resumeVideo(job.ID)
			require.Equal(t, 202, code, response)
			require.Equal(t, 1, svc.jobs[0].diskStep)
			require.False(t, svc.jobs[0].ResumeFromStart)
			require.FileExists(t, path)
		})
	}
}

func TestMediaQueueHistoryClearedVideoStillDeduplicatesRecentRequest(t *testing.T) {
	_, svc, _, _, _ := newImageTestService(t)
	svc.workerStarted = true
	now := time.Now().UTC()
	for range 199 {
		svc.jobs = append(svc.jobs, &imageJob{ID: newImageID(), Kind: "generate", Status: "completed", CreatedAt: now.Add(-time.Hour)})
	}
	latest := &imageJob{ID: "latest", RequestID: "retry", Fingerprint: "unique", Kind: "video", Status: "cancelled",
		CreatedAt: now.Add(-2 * time.Hour), FinishedAt: &now, Video: &imagegen.VideoOptions{Story: "private"}}
	svc.jobs = append(svc.jobs, latest)
	code, response := svc.clearVideoHistory(latest.ID)
	require.Equal(t, 200, code, response)
	_, err := svc.enqueue(&imageJob{Kind: "generate", RequestID: "next"})
	require.NoError(t, err)
	replay, err := svc.enqueue(&imageJob{Kind: "video", RequestID: latest.RequestID, Fingerprint: latest.Fingerprint})
	require.NoError(t, err)
	require.Equal(t, latest.ID, replay.ID)
	require.True(t, replay.HistoryCleared)
	require.Nil(t, replay.Video)
	require.Len(t, svc.queue, 1)
}

func TestMediaQueueHistoryCancelledResumeKeepsSourceUntilDurable(t *testing.T) {
	_, svc, router, _, _ := newImageTestService(t)
	svc.workerStarted = true
	job := pausedVideoFixture(svc.root, "retry", "private-clip")
	svc.jobs = []*imageJob{job}
	clip := preparedVideoFixture(t, svc.root, job.Video.History.ID)
	require.NoError(t, writeImageJSON(clip+".json", imagegen.VideoSource{
		ID: job.Video.History.ID, Width: job.Generation.Profile.Width, Height: job.Generation.Profile.Height, Frames: job.Video.History.Frames,
	}))
	require.NoError(t, svc.detachVideoSource(job.Video.History.ID))
	code, response := svc.resumeVideo(job.ID)
	require.Equal(t, 202, code, response)

	// A failed cancellation must leave the last durable attempt usable.
	history := filepath.Join(svc.root, "jobs.json")
	recovery := filepath.Join(svc.root, "job-state", job.ID+".json")
	require.NoError(t, os.Rename(history, history+".old"))
	require.NoError(t, os.Mkdir(history, 0700))
	require.NoError(t, os.MkdirAll(recovery, 0700))
	cancel := func() int {
		return imageTestHTTP(router, "POST", "/api/videos/jobs/"+job.ID+"/cancel", nil, "").Code
	}
	require.Equal(t, 500, cancel())
	require.True(t, svc.jobs[0].historyPending)
	for _, suffix := range []string{"", ".json", ".detached"} {
		require.FileExists(t, clip+suffix)
	}
	require.NoError(t, os.Remove(history))
	require.NoError(t, os.Rename(history+".old", history))
	require.NoError(t, os.Remove(recovery))
	require.Equal(t, 200, cancel())
	require.False(t, svc.jobs[0].historyPending)
	for _, suffix := range []string{"", ".json", ".detached"} {
		require.NoFileExists(t, clip+suffix)
	}
}

func TestMediaQueueHistoryRecoveredFallbackDiagnostics(t *testing.T) {
	for _, scenario := range []string{"cancelled", "missing-checkpoint", "voice"} {
		t.Run(scenario, func(t *testing.T) {
			_, svc, router, _, _ := newImageTestService(t)
			svc.workerStarted = true
			job := pausedVideoFixture(svc.root, "retry", "private-clip")
			job.ctx, job.cancel = context.WithCancel(svc.ctx)
			job.Status, job.Phase, job.ResumeFromStart = "queued", "queued", true
			action, wantStatus := "cancel", "cancelled"
			switch scenario {
			case "missing-checkpoint":
				job.CheckpointStep, job.ResumeFromStart = 1, false
			case "voice":
				action, wantStatus = "pause", "paused"
				job.voiceReference = []byte("synthetic voice")
				job.VoiceDigest = videoVoiceDigest(job.voiceReference)
				require.NoError(t, os.MkdirAll(job.videoCheckpointPath()+".voice", 0700))
			}
			svc.jobs = []*imageJob{job}
			clip := preparedVideoFixture(t, svc.root, job.Video.History.ID)
			require.NoError(t, svc.detachVideoSource(job.Video.History.ID))
			require.NoError(t, svc.persistJobsLocked())

			// Only the independent recovery record can be written before restart.
			history := filepath.Join(svc.root, "jobs.json")
			require.NoError(t, os.Rename(history, history+".old"))
			require.NoError(t, os.Mkdir(history, 0700))
			response := imageTestHTTP(router, "POST", "/api/videos/jobs/"+job.ID+"/"+action, nil, "")
			require.Equal(t, 500, response.Code)
			require.NotEmpty(t, job.PersistenceError)
			require.False(t, job.historyPending)
			require.NoError(t, os.Remove(history))
			require.NoError(t, os.Rename(history+".old", history))

			t.Setenv("WILDLLAMA_IMAGES_DIR", svc.root)
			restarted := &Server{}
			t.Cleanup(restarted.stopImageJobs)
			recovered := restarted.imageService()
			require.Len(t, recovered.jobs, 1)
			saved := recovered.jobs[0]
			require.Equal(t, wantStatus, saved.Status)
			recovered.jobs = append(recovered.jobs, &imageJob{ID: "next", Kind: "generate", Status: "completed"})
			require.NoError(t, recovered.persistJobsLocked())
			switch scenario {
			case "cancelled":
				require.Empty(t, saved.PersistenceError)
				for _, suffix := range []string{"", ".json", ".detached"} {
					require.NoFileExists(t, clip+suffix)
				}
			case "missing-checkpoint":
				require.True(t, saved.unreadableStep)
				require.NotEmpty(t, saved.PersistenceError)
				require.FileExists(t, clip)
			case "voice":
				require.Contains(t, saved.PersistenceError, "voz")
				require.FileExists(t, clip)
				require.NoError(t, os.Remove(job.videoCheckpointPath()+".voice"))
			}
		})
	}
}

func TestMediaQueueHistoryCrossJobRepair(t *testing.T) {
	for _, resume := range []bool{false, true} {
		t.Run("resume-"+strconv.FormatBool(resume), func(t *testing.T) {
			_, svc, _, _, _ := newImageTestService(t)
			job := pausedVideoFixture(svc.root, "first", "private-clip")
			job.Status = "queued"
			job.ResumeFromStart = resume
			clip := preparedVideoFixture(t, svc.root, job.Video.History.ID)
			if !resume {
				job.Video.Long.Resume = false
				require.Empty(t, job.videoCheckpointPath())
			}
			other := &imageJob{ID: "second", Kind: "generate", Status: "queued"}
			svc.jobs = []*imageJob{job, other}
			history := filepath.Join(svc.root, "jobs.json")
			recovery := filepath.Join(svc.root, "job-state", job.ID+".json")
			require.NoError(t, os.Mkdir(history, 0700))
			require.NoError(t, os.MkdirAll(recovery, 0700))
			job.finishVideoInterruption(false)
			svc.persistImageJobStateLocked(job)
			require.True(t, job.historyPending)
			diagnostic := job.PersistenceError
			require.NotEmpty(t, diagnostic)
			require.NoError(t, svc.detachVideoSource(job.Video.History.ID))
			require.FileExists(t, clip)
			require.Error(t, svc.persistJobsLocked())
			require.Equal(t, diagnostic, job.PersistenceError)
			require.True(t, job.historyPending)

			// The next change to *any* entry commits the whole queue.
			require.NoError(t, os.Remove(history))
			require.NoError(t, os.Remove(recovery))
			other.Status = "completed"
			other.PersistenceError = "unrelated error saving another asset"
			require.NoError(t, svc.persistJobsLocked())
			require.False(t, job.historyPending)
			require.Empty(t, job.PersistenceError)
			require.NoFileExists(t, clip)
			saved, err := os.ReadFile(history)
			require.NoError(t, err)
			var records []imageJob
			require.NoError(t, json.Unmarshal(saved, &records))
			require.Len(t, records, 2)
			require.Empty(t, records[0].PersistenceError)
			require.Equal(t, other.PersistenceError, records[1].PersistenceError)
		})
	}
}

func TestMediaQueueHistoryCancelledResumeReleasesUnusedVoice(t *testing.T) {
	_, svc, router, _, _ := newImageTestService(t)
	svc.workerStarted = true
	job := pausedVideoFixture(svc.root, "voice", "")
	job.Video.History = nil
	job.Generation.Profile = defaultMiniMaxVideoProfile().runtimeProfile("i2v")
	frame := deletionFixture(t, svc, "original", "image.png", false)
	frame.MIMEType = "image/png"
	svc.assets[frame.AssetID] = frame
	require.NoError(t, os.WriteFile(frame.Path, imageUploadFixture(t, 22), 0600))
	job.ParentAssetID = frame.AssetID
	removeFrame := func() int {
		return imageTestHTTP(router, "DELETE", "/api/images/assets/"+frame.AssetID, nil, "").Code
	}
	job.voiceReference = []byte("private sample")
	job.VoiceDigest = videoVoiceDigest(job.voiceReference)
	svc.jobs = []*imageJob{job}
	svc.persistImageJobStateLocked(job)
	voice := job.videoCheckpointPath() + ".voice"
	require.FileExists(t, voice)
	code, response := svc.resumeVideo(job.ID)
	require.Equal(t, 202, code, response)
	require.FileExists(t, voice)
	// A failed cancellation write leaves a durable queued retry that still
	// needs its voice and original frame after a restart.
	history := filepath.Join(svc.root, "jobs.json")
	recovery := filepath.Join(svc.root, "job-state", job.ID+".json")
	require.NoError(t, os.Rename(history, history+".old"))
	require.NoError(t, os.Mkdir(history, 0700))
	require.NoError(t, os.MkdirAll(recovery, 0700))
	cancel := func() int {
		return imageTestHTTP(router, "POST", "/api/videos/jobs/"+job.ID+"/cancel", nil, "").Code
	}
	require.Equal(t, 500, cancel())
	require.FileExists(t, voice)
	require.Equal(t, 409, removeFrame())
	require.FileExists(t, frame.Path)
	require.NoError(t, os.Remove(history))
	require.NoError(t, os.Rename(history+".old", history))
	require.NoError(t, os.Remove(recovery))
	require.Equal(t, 200, cancel())
	require.False(t, svc.jobs[0].canResumeVideo())
	require.Empty(t, svc.jobs[0].VoiceDigest)
	require.Nil(t, svc.jobs[0].voiceReference)
	require.NoFileExists(t, voice)
	require.Equal(t, 200, removeFrame())
}
