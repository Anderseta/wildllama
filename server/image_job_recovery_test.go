package server

import (
	"bytes"
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestImageProfileRevisionProtectsNewJobsAndPreservesReplay(t *testing.T) {
	_, svc, router, _, _ := newImageTestService(t)
	svc.workerStarted = true // Keep accepted jobs in the queue without inference.
	getRevision := func(method, body string) string {
		t.Helper()
		res := imageTestHTTP(router, method, "/api/images/config", []byte(body), "application/json")
		require.Equal(t, 200, res.Code, res.Body.String())
		var conf struct {
			Revision string `json:"profile_revision"`
		}
		require.NoError(t, json.Unmarshal(res.Body.Bytes(), &conf))
		require.Equal(t, imageFingerprint(cloneImageConfig(svc.config)), conf.Revision)
		return conf.Revision
	}
	start := func(id string, revisions ...string) *httptest.ResponseRecorder {
		req := httptest.NewRequest("POST", "/api/images/jobs", bytes.NewBufferString(`{"request_id":"`+id+`","prompt":"fixture"}`))
		for _, rev := range revisions {
			req.Header.Add("X-Wildgoose-Image-Revision", rev)
		}
		res := httptest.NewRecorder()
		router.ServeHTTP(res, req)
		return res
	}
	conflict := func(res *httptest.ResponseRecorder) {
		t.Helper()
		require.Equal(t, 409, res.Code, res.Body.String())
		require.Contains(t, res.Body.String(), `"code":"image_profile_changed"`)
	}
	initial := getRevision("GET", "")
	current := getRevision("PATCH", `{"restore_text_models":false}`)
	require.NotEqual(t, initial, current)
	require.Equal(t, current, getRevision("GET", ""))
	conflict(start("stale", initial))
	conflict(start("duplicate", current, current))
	conflict(start("empty", ""))
	require.Empty(t, svc.jobs)
	res := start("accepted", current)
	require.Equal(t, 202, res.Code, res.Body.String())
	accepted := svc.jobs[0]
	prefix := accepted.Profile.PromptPrefix
	svc.config.Profiles[0].PromptPrefix = "changed"
	svc.config.Revision++
	conflict(start("second", current))
	replay := start("accepted", current)
	require.Equal(t, 202, replay.Code)
	require.Contains(t, replay.Body.String(), accepted.ID)
	require.Len(t, svc.jobs, 1)
	require.Equal(t, prefix, accepted.Profile.PromptPrefix)
	legacy := start("legacy")
	require.Equal(t, 202, legacy.Code, legacy.Body.String())
	require.Equal(t, "changed", svc.jobs[1].Profile.PromptPrefix)
}

func TestImageProfileRevisionChangesDuringAdmission(t *testing.T) {
	_, svc, router, _, runner := newImageTestService(t)
	svc.workerStarted = true
	req := httptest.NewRequest("POST", "/api/images/jobs", bytes.NewBufferString(`{"prompt":"fixture"}`))
	req.Header.Set("X-Wildgoose-Image-Revision", imageFingerprint(cloneImageConfig(svc.config)))
	svc.newEngine = func(imagegen.Config) (imagegen.Runner, error) {
		svc.mu.Lock()
		svc.config.Revision++
		svc.mu.Unlock()
		return runner, nil
	}
	res := httptest.NewRecorder()
	router.ServeHTTP(res, req)
	require.Equal(t, 409, res.Code, res.Body.String())
	require.Contains(t, res.Body.String(), `"code":"image_profile_changed"`)
	require.Empty(t, svc.jobs)
}

func TestImageRestartDropsStaleCountersForNewerCatalogImage(t *testing.T) {
	_, svc, _, _, _ := newImageTestService(t)
	job := &imageJob{ID: "batch", Kind: "generate", Status: "interrupted",
		Progress: imageProgress{BatchIndex: 1, BatchCount: 3, Current: 8, Total: 8,
			SamplingCurrent: 8, SamplingTotal: 8, Message: "first image"}}
	svc.jobs = []*imageJob{job}
	// Only the first output reached jobs.json. The second was committed to
	// the catalog just before the service stopped, without a progress record.
	first := imageAsset{JobID: job.ID, AssetID: "first", BatchIndex: 1, BatchCount: 3}
	second := imageAsset{JobID: job.ID, AssetID: "second", BatchIndex: 2, BatchCount: 3}
	job.Results = []imageAsset{first}
	svc.assets[second.AssetID] = imageAssetRecord{imageAsset: second}
	svc.recoverImageJobStates()
	require.Equal(t, []imageAsset{first, second}, job.Results)
	require.Equal(t, imageProgress{BatchIndex: 2, BatchCount: 3}, job.Progress)
}

func TestVideoRestartPreservesInputWhenFallbackIsUnreadable(t *testing.T) {
	root := t.TempDir()
	t.Setenv("WILDLLAMA_IMAGES_DIR", root)
	job := pausedVideoFixture(root, "waiting", "original")
	job.Status = "queued"
	clip := preparedVideoFixture(t, root, job.Video.History.ID)
	require.NoError(t, os.WriteFile(clip+".detached", nil, 0600))
	require.NoError(t, writeImageJSON(filepath.Join(root, "jobs.json"), []*imageJob{job}))
	// The independent record may be the only durable pause. A temporary
	// I/O failure must not turn it into a free-standing source during startup.
	state := filepath.Join(root, "job-state", job.ID+".json")
	require.NoError(t, os.MkdirAll(state, 0700))
	s := &Server{}
	t.Cleanup(s.stopImageJobs)
	v := s.imageService()
	require.FileExists(t, clip)
	require.NotEmpty(t, cloneImageJobLocked(v.jobs[0]).PersistenceError)
	for range 201 {
		v.jobs = append(v.jobs, &imageJob{ID: newImageID(), Kind: "generate", Status: "completed", CreatedAt: time.Now().UTC()})
	}
	require.NoError(t, v.persistJobsLocked())
	require.Equal(t, job.ID, v.jobs[0].ID)
	require.NoError(t, os.Remove(state))
	now := time.Now().UTC()
	job.Status, job.Phase, job.FinishedAt = "paused", "paused", &now
	require.NoError(t, writeImageJSON(state, job))
	restored := &Server{}
	t.Cleanup(restored.stopImageJobs)
	recovered := restored.imageService().jobs[0]
	require.Equal(t, job.ID, recovered.ID)
	require.True(t, recovered.canResumeVideo())
	require.Empty(t, recovered.PersistenceError)
	require.FileExists(t, clip)
}

func TestVideoHistoryKeepsFailedCleanupUntilRestart(t *testing.T) {
	_, svc, _, _, _ := newImageTestService(t)
	job := pausedVideoFixture(svc.root, "oldest", "source")
	svc.jobs = []*imageJob{job}
	for range 200 {
		svc.jobs = append(svc.jobs, &imageJob{ID: newImageID(), Kind: "generate", Status: "completed", CreatedAt: time.Now().UTC()})
	}
	path := job.videoCheckpointPath()
	require.NoError(t, os.MkdirAll(path, 0700))
	blocked := filepath.Join(path, "busy")
	require.NoError(t, os.WriteFile(blocked, []byte("fixture"), 0600))
	code, _ := svc.clearVideoHistory(job.ID)
	require.Equal(t, 500, code)
	require.NoError(t, os.Remove(blocked))
	require.NoError(t, os.Remove(path))
	require.NoError(t, os.WriteFile(path, []byte("recovered step"), 0600))
	t.Setenv("WILDLLAMA_IMAGES_DIR", svc.root)
	restarted := &Server{}
	t.Cleanup(restarted.stopImageJobs)
	_ = restarted.imageService()
	require.NoFileExists(t, path)
}

func TestImagePublishedOutputKeepsIdentityAcrossRestart(t *testing.T) {
	_, svc, _, _, _ := newImageTestService(t)
	job := &imageJob{ID: "published", Kind: "generate", Status: "completed", Config: svc.config}
	svc.jobs = []*imageJob{job}
	path := filepath.Join(job.Config.OutputDir, job.ID, "image.png")
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
	require.NoError(t, os.WriteFile(path, imageUploadFixture(t, 7), 0600))
	result := imagegen.Result{Path: path, Width: 64, Height: 32}
	require.NoError(t, svc.registerImageResult(nil, job, result, "image.png", 0, 1, 1))
	t.Setenv("WILDLLAMA_IMAGES_DIR", svc.root)
	s := &Server{}
	t.Cleanup(s.stopImageJobs)
	router := gin.New()
	s.registerImageRoutes(router)
	url := "/api/images/assets/" + job.Result.AssetID
	require.Equal(t, 200, imageTestHTTP(router, "GET", url, nil, "").Code)
	// A different but decodable PNG with the same dimensions is not the
	// image this generation published. It must also survive deletion.
	replacement := imageUploadFixture(t, 9)
	require.NoError(t, os.WriteFile(path, replacement, 0600))
	require.NoError(t, os.Chtimes(path, time.Unix(1, 0), time.Unix(1, 0)))
	require.Equal(t, 404, imageTestHTTP(router, "GET", url, nil, "").Code)
	require.Equal(t, 409, imageTestHTTP(router, "DELETE", url, nil, "").Code)
	got, err := os.ReadFile(path)
	require.NoError(t, err)
	require.Equal(t, replacement, got)
	require.Empty(t, s.imageService().assetDeletions)
}

func TestImagePublicationRejectsMismatchedDimensions(t *testing.T) {
	_, svc, _, _, _ := newImageTestService(t)
	job := &imageJob{ID: "wrong-size", Kind: "generate", Config: svc.config}
	path := filepath.Join(job.Config.OutputDir, job.ID, "image.png")
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
	require.NoError(t, os.WriteFile(path, imageUploadFixture(t, 7), 0600))
	result := imagegen.Result{Path: path, Width: 64, Height: 64}
	require.Error(t, svc.registerImageResult(nil, job, result, "image.png", 0, 1, 1))
	require.Empty(t, svc.assets)
	require.Empty(t, job.Results)
}

func TestImageDeletionRecoveryPreservesReplacedReference(t *testing.T) {
	_, svc, router, _, _ := newImageTestService(t)
	res := imageTestHTTP(router, "POST", imageUploadURI("reference", ""), imageUploadFixture(t, 1), "image/png")
	require.Equal(t, 201, res.Code, res.Body.String())
	upload, _ := imageUploadedResponse(t, res)
	asset := svc.assets[upload.AssetID]
	journal := map[string]imageAssetRecord{upload.AssetID: asset}
	require.NoError(t, writeImageJSON(filepath.Join(svc.root, "deleted-assets.json"), journal))
	replacement := imageUploadFixture(t, 2)
	require.NoError(t, os.WriteFile(upload.Path, replacement, 0600))
	require.NoError(t, os.Chtimes(upload.Path, time.Unix(1, 0), time.Unix(1, 0)))
	t.Setenv("WILDLLAMA_IMAGES_DIR", svc.root)
	restarted := &Server{}
	t.Cleanup(restarted.stopImageJobs)
	recovered := restarted.imageService()
	require.ErrorIs(t, recovered.assetDeleteErr, errImageAssetChanged)
	got, err := os.ReadFile(upload.Path)
	require.NoError(t, err)
	require.Equal(t, replacement, got)
	require.False(t, recovered.assetDeletions[upload.AssetID].DeletionCompleted)
}
