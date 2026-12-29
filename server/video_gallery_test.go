package server

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http/httptest"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestVideoRestartRecoversResultPublishedBeforeHistory(t *testing.T) {
	root := t.TempDir()
	t.Setenv("WILDLLAMA_IMAGES_DIR", root)
	job := &imageJob{
		ID: "published-video", Kind: "video", Status: "running", Phase: "restoring_text",
		Video: &imagegen.VideoOptions{Frames: 5, FPS: 16}, Generation: &imageGenerationSummary{},
	}
	pending := &imageJob{ID: "unpublished-video", Kind: "video", Status: "running", Video: job.Video, Generation: job.Generation}
	require.NoError(t, writeImageJSON(filepath.Join(root, "jobs.json"), []*imageJob{job, pending}))
	v := &imageService{root: root}
	path := filepath.Join(root, "outputs", "videos", job.ID, "video.webm")
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0700))
	require.NoError(t, os.WriteFile(path, []byte("test clip"), 0600))
	require.NoError(t, v.registerVideoResult(job, imagegen.Result{Path: path, Seed: 81934}))

	server := &Server{}
	router := gin.New()
	server.registerVideoRoutes(router)
	t.Cleanup(server.stopImageJobs)
	res := imageTestHTTP(router, "GET", "/api/videos/jobs", nil, "")
	require.Equal(t, 200, res.Code)
	var list struct{ Jobs []imageJob }
	require.NoError(t, json.Unmarshal(res.Body.Bytes(), &list))
	require.Len(t, list.Jobs, 2)
	for _, j := range list.Jobs {
		require.Equal(t, "interrupted", j.Status, "restoration still had to finish")
		if j.ID == job.ID {
			require.NotNil(t, j.VideoFile)
			require.Equal(t, path, j.VideoFile.Path)
			require.Equal(t, int64(81934), j.VideoFile.Seed)
		} else {
			require.Nil(t, j.VideoFile)
			require.False(t, j.HistoryCleared)
		}
	}
}

type videoGalleryTestWriter struct {
	*httptest.ResponseRecorder
	beforeWrite func()
}

func TestVideoGalleryPageKeepsTiesAcrossDeletedCursor(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	v.videoArchive = make(map[string]videoRecord)
	// The first local instant on this date in São Paulo was 01:00.
	start := time.Date(2018, 11, 4, 3, 0, 0, 0, time.UTC)
	v.videoArchive["yesterday"] = videoRecord{ID: "yesterday", Created: start.Add(-time.Nanosecond)}
	v.videoArchive["tomorrow"] = videoRecord{ID: "tomorrow", Created: start.Add(23 * time.Hour)}
	for i := range 2 * imageGalleryPageSize {
		id := fmt.Sprintf("clip%02d", i)
		v.videoArchive[id] = videoRecord{ID: id, Created: start}
	}
	endpoint := "/api/videos/gallery?tz=America%2FSao_Paulo&day=2018-11-04"
	for page := range 2 {
		var result struct {
			Videos []videoRecord
			Next   string
		}
		res := imageTestHTTP(router, "GET", endpoint, nil, "")
		require.Equal(t, 200, res.Code)
		require.NoError(t, json.Unmarshal(res.Body.Bytes(), &result))
		require.Len(t, result.Videos, imageGalleryPageSize)
		for i, clip := range result.Videos {
			require.Equal(t, fmt.Sprintf("clip%02d", (2-page)*imageGalleryPageSize-1-i), clip.ID)
		}
		if page == 0 {
			require.NotEmpty(t, result.Next)
			delete(v.videoArchive, result.Videos[imageGalleryPageSize-1].ID)
			endpoint += "&before=" + url.QueryEscape(result.Next)
		} else {
			require.Empty(t, result.Next)
		}
	}
}

func TestVideoPublicationRequiresOwnedFileAndRepairsLostRecord(t *testing.T) {
	_, v, _, _, _ := newImageTestService(t)
	job := &imageJob{ID: "clip", Kind: "video", Status: "completed",
		Generation: &imageGenerationSummary{Prompt: "waterfall"}, Video: &imagegen.VideoOptions{Frames: 5, FPS: 16}}
	job.Config.OutputDir = filepath.Join(v.root, "gallery")
	v.jobs = []*imageJob{job}
	clip := filepath.Join(job.Config.OutputDir, job.ID, "video.webm")
	result := imagegen.Result{Path: clip, Seed: 193}
	require.Error(t, v.registerVideoResult(job, result))
	require.NoError(t, os.MkdirAll(filepath.Dir(clip), 0700))
	require.NoError(t, os.WriteFile(clip, nil, 0600))
	require.Error(t, v.registerVideoResult(job, result))
	require.NoError(t, os.WriteFile(clip, []byte("fixture"), 0600))
	require.Error(t, v.registerVideoResult(job, imagegen.Result{Path: filepath.Join(v.root, job.ID, "video.webm")}))
	require.Nil(t, job.VideoFile)
	require.NoFileExists(t, v.videoRecordPath(job.ID))
	require.NoError(t, v.registerVideoResult(job, result))
	require.NoError(t, os.Remove(v.videoRecordPath(job.ID)))
	v.preserveVideoDetails()
	stored, err := v.readVideo(job.ID)
	require.NoError(t, err)
	require.Equal(t, "waterfall", stored.Details.Prompt)
	require.Equal(t, result.Seed, stored.Seed)
	require.False(t, job.HistoryCleared)

	// A crash before the queue was updated leaves the inverse case.
	job.VideoFile, job.Status = nil, "interrupted"
	require.NoError(t, os.Remove(clip))
	v.preserveVideoDetails()
	require.Nil(t, job.VideoFile)
	require.NotEmpty(t, job.PersistenceError)
}

func (w videoGalleryTestWriter) WriteHeader(status int) {
	w.beforeWrite()
	w.ResponseRecorder.WriteHeader(status)
}

func TestVideoGalleryPosterReleasesClipBeforeResponse(t *testing.T) {
	_, v, router, _, _ := newImageTestService(t)
	r := videoRecord{ID: "thumb", Frames: 5, Path: filepath.Join(v.root, "out", "thumb", "video.webm")}
	require.NoError(t, os.MkdirAll(filepath.Dir(r.Path), 0700))
	fixture, err := os.ReadFile(filepath.Join("..", "imagegen", "testdata", "wan-five-frames.webm"))
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(r.Path, fixture, 0600))
	require.NoError(t, writeImageJSON(v.videoRecordPath(r.ID), r))
	const url = "/api/videos/posters/thumb"
	head := imageTestHTTP(router, "HEAD", url, nil, "")
	require.Equal(t, 200, head.Code)
	require.Empty(t, head.Body.Bytes())

	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	stopped := httptest.NewRecorder()
	router.ServeHTTP(stopped, httptest.NewRequestWithContext(ctx, "GET", url, nil))
	require.Empty(t, stopped.Body.Bytes())

	w := videoGalleryTestWriter{httptest.NewRecorder(), func() {
		require.NoError(t, os.Rename(r.Path, r.Path+".moved"))
	}}
	router.ServeHTTP(w, httptest.NewRequest("GET", url, nil))
	require.Equal(t, 200, w.Code)
	require.Equal(t, "image/webp", w.Header().Get("Content-Type"))
	require.Equal(t, strconv.Itoa(w.Body.Len()), head.Header().Get("Content-Length"))
	require.Contains(t, w.Body.String(), "WEBPVP8 ")
}

func TestVideoGallerySurvivesHistoryPruningAndDeletesOnlyManagedClips(t *testing.T) {
	s, v, _, _, _ := newImageTestService(t)
	router := gin.New()
	s.registerVideoRoutes(router)
	start := time.Date(2026, 11, 23, 1, 20, 0, 0, time.UTC)
	records := make([]videoRecord, 22)
	for i := range records {
		id := fmt.Sprintf("v%02d", i)
		r := videoRecord{ID: id, Created: start.Add(time.Duration(i) * time.Minute), Frames: 5, FPS: 16, Path: filepath.Join(v.root, "output", id, "video.webm")}
		require.NoError(t, os.MkdirAll(filepath.Dir(r.Path), 0700))
		require.NoError(t, os.WriteFile(r.Path, []byte("owned clip"), 0600))
		require.NoError(t, writeImageJSON(v.videoRecordPath(id), storedVideo{videoRecord: r, Details: &videoDetails{Prompt: "test"}}))
		records[i] = r
	}
	day := "/api/videos/gallery?tz=America%2FSao_Paulo"
	get := func(method, path string) []byte {
		resp := videoGalleryTestWriter{httptest.NewRecorder(), func() {
			require.True(t, v.mu.TryLock(), "a slow gallery client would block the generation queue")
			v.mu.Unlock()
		}}
		router.ServeHTTP(resp, httptest.NewRequest(method, path, nil))
		require.Equal(t, 200, resp.Code, resp.Body.String())
		return resp.Body.Bytes()
	}
	var dates struct{ Days []imageGalleryDay }
	require.NoError(t, json.Unmarshal(get("GET", day), &dates))
	require.Len(t, dates.Days, 1)
	d := dates.Days[0]
	require.Equal(t, "2026-11-22", d.Day)
	day += "&day=" + d.Day
	var page struct {
		Videos []videoRecord
		Next   string
	}
	require.NoError(t, json.Unmarshal(get("GET", day), &page))
	require.Len(t, page.Videos, 20)
	require.Equal(t, "v21", page.Videos[0].ID)
	require.NoError(t, json.Unmarshal(get("GET", day+"&before="+url.QueryEscape(page.Next)), &page))
	require.Len(t, page.Videos, 2)
	side := filepath.Join(filepath.Dir(records[0].Path), "kept.txt")
	require.NoError(t, os.WriteFile(side, []byte("user"), 0600))
	get("DELETE", "/api/videos/records/v00")
	require.FileExists(t, side)
	require.NoFileExists(t, records[0].Path)
	require.Equal(t, 409, imageTestHTTP(router, "DELETE", day+"&token="+d.DeleteToken, nil, "").Code)
	require.NoError(t, json.Unmarshal(get("GET", "/api/videos/gallery?tz=America%2FSao_Paulo"), &dates))
	get("DELETE", day+"&token="+dates.Days[0].DeleteToken)
	require.NoFileExists(t, records[21].Path)
	require.Empty(t, v.videoArchive)
}
