package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
)

type videoDetails struct {
	WindowPrompts       []string                   `json:"window_prompts,omitempty"`
	ImportedFrames      int                        `json:"imported_frames,omitempty"`
	PrefixFrames        int                        `json:"prefix_frames,omitempty"`
	IncludeSource       bool                       `json:"include_source,omitempty"`
	Timeline            *imagegen.LongVideoOptions `json:"long_video,omitempty"`
	Story               string                     `json:"story,omitempty"`
	Windows             int                        `json:"window_count,omitempty"`
	Prompt              string                     `json:"prompt"`
	Negative            string                     `json:"negative_prompt"`
	Model               string                     `json:"model"`
	Width               int                        `json:"width"`
	Height              int                        `json:"height"`
	Steps               int                        `json:"steps"`
	CFG                 float64                    `json:"cfg_scale"`
	Sampler             string                     `json:"sampler"`
	Scheduler           string                     `json:"scheduler"`
	Backend             string                     `json:"backend,omitempty"`
	AttentionPreference string                     `json:"attention_preference,omitempty"`
	Timings             *imageJobTimings           `json:"timings,omitempty"`
}
type storedVideo struct {
	videoRecord
	Details *videoDetails `json:"details,omitempty"`
}

func (r *storedVideo) fromJob(j *imageJob) {
	if j.Generation == nil {
		return
	}
	g := j.Generation
	p := g.Profile
	r.Details = &videoDetails{Prompt: g.Prompt, Negative: g.NegativePrompt, Model: filepath.Base(p.DiffusionModel), Width: p.Width, Height: p.Height, Steps: p.Steps, CFG: p.CFGScale, Sampler: p.Sampler, Scheduler: p.Scheduler, Backend: j.ComputeBackend, Timings: j.imageTimingSnapshot(time.Now())}
	if j.Video != nil {
		r.Details.AttentionPreference = j.Video.AttentionPreferenceFor(p.Profile)
		r.Details.addTimeline(j.Video)
	}
	if r.GenerationSeconds <= 0 && r.Details.Timings != nil {
		r.GenerationSeconds = r.Details.Timings.RunSeconds
	}
}

func (d *videoDetails) addTimeline(video *imagegen.VideoOptions) {
	if !video.LongEnabled() {
		return
	}
	if h := video.History; h != nil {
		d.ImportedFrames, d.PrefixFrames, d.IncludeSource = h.Frames, h.Prefix, h.Include
	}
	timeline := *video.Long
	d.Timeline = &timeline
	d.Story = video.Story
	d.WindowPrompts = append([]string(nil), video.WindowPrompts...)
	d.Windows = video.Windows()
}

func (v *imageService) videoRecordPath(id string) string {
	return filepath.Join(v.root, "video-records", id+".json")
}

func (v *imageService) readVideo(id string) (storedVideo, error) {
	return v.readVideoFile(id, v.videoRecordPath(id))
}

func (v *imageService) readVideoFile(id, path string) (storedVideo, error) {
	var r storedVideo
	if !imageSafeID(id) {
		return r, fs.ErrNotExist
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return r, err
	}
	if err = json.Unmarshal(b, &r); err != nil {
		return r, err
	}
	if !validVideoPath(id, r.videoRecord) {
		return r, errors.New("registro de vídeo inválido")
	}
	return r, nil
}

func validVideoPath(id string, r videoRecord) bool {
	return imageSafeID(id) && r.ID == id && filepath.IsAbs(r.Path) && filepath.Base(r.Path) == "video.webm" && filepath.Base(filepath.Dir(r.Path)) == id
}

// A record must never claim successful publication for an empty, missing or
// unrelated file. Check the managed output without decoding a second time.
func checkVideoOutput(id string, r videoRecord) error {
	if !validVideoPath(id, r) {
		return errors.New("registro de vídeo inválido")
	}
	root, err := openVideoRoot(r)
	if err != nil {
		return err
	}
	defer root.Close()
	info, err := root.Lstat(filepath.Join(id, "video.webm"))
	if err != nil {
		return err
	}
	if !info.Mode().IsRegular() || info.Size() == 0 {
		return errors.New("arquivo de vídeo inválido ou vazio")
	}
	return nil
}

// A clip's record is committed before the job history. On restart, reconnect
// published clips and copy details that older records kept only in the job.
func (v *imageService) preserveVideoDetails() {
	if v.videoDeleteOpen {
		return
	}
	for _, j := range v.jobs {
		recoverOutput := j.VideoFile == nil && j.Status == "interrupted" && j.Kind == "video" && j.Video != nil && !j.HistoryCleared
		preserveDetails := j.VideoFile != nil && j.Generation != nil && !j.HistoryCleared
		if !(recoverOutput || preserveDetails) || !imageSafeID(j.ID) {
			continue
		}
		r, err := v.readVideo(j.ID)
		if errors.Is(err, fs.ErrNotExist) {
			if j.VideoFile == nil {
				continue
			}
			// Missing metadata alone does not mean a clip was deleted. The
			// deletion journal has already been recovered before this scan.
			if err = checkVideoOutput(j.ID, *j.VideoFile); errors.Is(err, fs.ErrNotExist) {
				j.VideoFile = nil
				j.HistoryCleared = true
				continue
			}
			r.videoRecord = *j.VideoFile
		}
		if err != nil {
			j.PersistenceError = err.Error()
			continue
		}
		if recoverOutput {
			if err := checkVideoOutput(j.ID, r.videoRecord); err != nil {
				// A stale catalog entry must not cause discoverSavedStep to
				// discard a valid checkpoint or its original voice sample.
				j.PersistenceError = err.Error()
				continue
			}
			j.VideoFile = &r.videoRecord
		}
		if (r.Details == nil && j.Generation != nil) || (r.Details != nil && r.Details.Timeline == nil && j.Video.LongEnabled()) {
			if r.Details == nil {
				r.fromJob(j)
			} else {
				r.Details.addTimeline(j.Video)
			}
			if err := writeImageJSON(v.videoRecordPath(j.ID), r); err != nil {
				j.PersistenceError = err.Error()
			}
		}
	}
}

func (v *imageService) loadVideoGalleryLocked() error {
	if err := v.recoverVideoDeletionLocked(); err != nil {
		return err
	}
	if v.videoArchive != nil {
		return nil
	}
	entries, err := os.ReadDir(filepath.Join(v.root, "video-records"))
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	archive := make(map[string]videoRecord, len(entries))
	v.badVideoRecords = false
	for _, e := range entries {
		if id, pending := strings.CutSuffix(e.Name(), ".removing"); pending && imageSafeID(id) && !e.IsDir() {
			path := filepath.Join(v.root, "video-records", e.Name())
			record, readErr := v.readVideoFile(id, path)
			if readErr == nil {
				readErr = removeVideoOutput(record.videoRecord)
			}
			if readErr == nil {
				readErr = os.Remove(path)
			}
			if readErr != nil {
				return fmt.Errorf("finalizar exclusão do vídeo: %w", readErr)
			}
			continue
		}
		id, ok := strings.CutSuffix(e.Name(), ".json")
		if !ok || e.IsDir() || !imageSafeID(id) {
			continue
		}
		r, err := v.readVideo(id)
		if err != nil {
			slog.Warn("unreadable video gallery entry", "id", id, "error", err)
			v.badVideoRecords = true
			continue
		}
		archive[id] = r.videoRecord
	}
	v.videoArchive = archive
	return nil
}

func (v *imageService) dayVideosLocked(day string, loc *time.Location) []videoRecord {
	var results []videoRecord
	for _, r := range v.videoArchive {
		if r.Created.In(loc).Format(imageGalleryDate) == day {
			results = append(results, r)
		}
	}
	sort.Slice(results, func(i, j int) bool {
		a, b := results[i], results[j]
		if a.Created.Equal(b.Created) {
			return a.ID > b.ID
		}
		return a.Created.After(b.Created)
	})
	return results
}
func videoDayToken(day, zone string, clips []videoRecord) string {
	ids := make([]string, 0, len(clips))
	for _, r := range clips {
		ids = append(ids, r.ID)
	}
	return imageGalleryDeleteToken(day, zone, ids)
}

func (s *Server) videoGalleryHandler(c *gin.Context) {
	day, zone := c.Query("day"), c.DefaultQuery("tz", "UTC")
	loc, err := imageGalleryLocation(zone)
	if err != nil {
		c.JSON(400, gin.H{"error": err.Error()})
		return
	}
	status, result := s.imageService().videoGallery(c, day, zone, loc)
	c.JSON(status, result)
}

// Build a detached response before writing to clients. The queue also uses mu
// for cancellation, progress and publishing completed images and videos.
func (v *imageService) videoGallery(c *gin.Context, day, zone string, loc *time.Location) (int, gin.H) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if err := v.loadVideoGalleryLocked(); err != nil {
		return 500, gin.H{"error": err.Error()}
	}
	if day == "" {
		groups := map[string][]string{}
		for _, r := range v.videoArchive {
			key := r.Created.In(loc).Format(imageGalleryDate)
			groups[key] = append(groups[key], r.ID)
		}
		days := make([]imageGalleryDay, 0, len(groups))
		for key, ids := range groups {
			days = append(days, imageGalleryDay{Day: key, Count: len(ids), DeleteToken: imageGalleryDeleteToken(key, zone, ids)})
		}
		sort.Slice(days, func(i, j int) bool { return days[i].Day > days[j].Day })
		return 200, gin.H{"days": days, "today": time.Now().In(loc).Format(imageGalleryDate)}
	}
	if _, err := time.Parse(imageGalleryDate, day); err != nil {
		return 400, gin.H{"error": "dia inválido"}
	}
	clips := v.dayVideosLocked(day, loc)
	if c.Request.Method == "DELETE" {
		if len(clips) == 0 || c.Query("token") != videoDayToken(day, zone, clips) {
			return 409, gin.H{"error": "Os vídeos do dia mudaram. Atualize e confirme novamente."}
		}
		// Publication can precede text restoration. Check the entire
		// selection under the same lock before unlinking the first clip.
		for _, r := range clips {
			if err := v.canDeleteVideoLocked(r); err != nil {
				return 409, gin.H{"error": err.Error()}
			}
		}
		if err := v.deleteVideosLocked(clips); err != nil {
			return 409, gin.H{"error": err.Error()}
		}
		return 200, gin.H{"deleted": len(clips)}
	}
	if before := c.Query("before"); before != "" {
		// The timestamp + ID cursor stays valid if an earlier page is deleted.
		stamp, id, ok := strings.Cut(before, "|")
		when, err := time.Parse(time.RFC3339Nano, stamp)
		if !ok || err != nil || !imageSafeID(id) {
			return 400, gin.H{"error": "cursor inválido"}
		}
		start := sort.Search(len(clips), func(i int) bool {
			return clips[i].Created.Before(when) || clips[i].Created.Equal(when) && clips[i].ID < id
		})
		clips = clips[start:]
	}
	next := ""
	if len(clips) > imageGalleryPageSize {
		clips = clips[:imageGalleryPageSize]
		last := clips[len(clips)-1]
		next = last.Created.Format(time.RFC3339Nano) + "|" + last.ID
	}
	if clips == nil {
		clips = []videoRecord{}
	}
	return 200, gin.H{"videos": clips, "next": next}
}

func openVideoRoot(r videoRecord) (*os.Root, error) {
	root, err := os.OpenRoot(filepath.Dir(filepath.Dir(r.Path)))
	if err != nil {
		return nil, err
	}
	info, err := root.Lstat(r.ID)
	if err == nil && (!info.IsDir() || info.Mode()&os.ModeSymlink != 0) {
		err = errors.New("pasta de vídeo inválida")
	}
	if err != nil {
		root.Close()
		return nil, err
	}
	return root, nil
}
func (v *imageService) canDeleteVideoLocked(r videoRecord) error {
	if v.jobHistoryError != nil {
		return v.jobHistoryError
	}
	for _, j := range v.jobs {
		if j.ID == r.ID && (j.executing || !imageTerminal(j.Status)) {
			return errors.New("aguarde o encerramento da geração")
		}
	}
	return nil
}

func removeVideoOutput(r videoRecord) error {
	root, err := openVideoRoot(r)
	if err == nil {
		// Remove only the generated file. Other files placed here by the user survive.
		rel := filepath.Join(r.ID, "video.webm")
		err = root.Remove(rel)
		if err == nil || errors.Is(err, fs.ErrNotExist) {
			_ = root.Remove(r.ID)
			err = nil
		}
		root.Close()
	}
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("excluir vídeo: %w", err)
	}
	return nil
}
func (s *Server) videoDetailHandler(c *gin.Context) {
	status, result := s.imageService().videoDetail(c.Param("id"), c.Request.Method == "DELETE")
	if result == nil {
		c.Status(status)
		return
	}
	c.JSON(status, result)
}

func (v *imageService) videoDetail(id string, remove bool) (int, any) {
	if remove {
		v.mu.Lock()
		defer v.mu.Unlock()
		if err := v.recoverVideoDeletionLocked(); err != nil {
			return 500, gin.H{"error": err.Error()}
		}
	}
	r, err := v.readVideo(id)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return 404, nil
		}
		return 500, gin.H{"error": err.Error()}
	}
	if remove {
		if err := v.canDeleteVideoLocked(r.videoRecord); err != nil {
			return 409, gin.H{"error": err.Error()}
		}
		if err := v.deleteVideosLocked([]videoRecord{r.videoRecord}); err != nil {
			return 409, gin.H{"error": err.Error()}
		}
		return 200, gin.H{"deleted": true}
	}
	if r.Details == nil {
		r.Details = legacyVideoDetails(r.videoRecord)
	}
	return 200, r
}
func (s *Server) videoPosterHandler(c *gin.Context) {
	v := s.imageService()
	r, err := v.readVideo(c.Param("id"))
	if err != nil {
		c.Status(404)
		return
	}
	root, err := openVideoRoot(r.videoRecord)
	if err != nil {
		c.Status(404)
		return
	}
	defer root.Close()
	f, err := root.Open(filepath.Join(r.ID, "video.webm"))
	if err != nil {
		c.Status(404)
		return
	}
	defer f.Close()
	data, err := imagegen.MiddleVideoWebP(f, r.Frames)
	if err != nil {
		c.JSON(422, gin.H{"error": err.Error()})
		return
	}
	c.Header("Cache-Control", "private, max-age=86400, immutable")
	c.Data(http.StatusOK, "image/webp", data)
}

func legacyVideoDetails(r videoRecord) *videoDetails {
	root, err := openVideoRoot(r)
	if err != nil {
		return nil
	}
	defer root.Close()
	f, err := root.Open(filepath.Join(r.ID, "video.webm"))
	if err != nil {
		return nil
	}
	defer f.Close()
	b, err := imagegen.EmbeddedVideoParameters(f, r.Frames)
	if err != nil {
		return nil
	}
	var old struct {
		Prompt   string `json:"prompt"`
		Negative string `json:"negative_prompt"`
		Width    int    `json:"width"`
		Height   int    `json:"height"`
		Models   struct {
			Diffusion string `json:"diffusion_model"`
		} `json:"models"`
		Sample struct {
			Steps     int    `json:"sample_steps"`
			Method    string `json:"sample_method"`
			Scheduler string `json:"scheduler"`
			Guidance  struct {
				CFG float64 `json:"txt_cfg"`
			} `json:"guidance"`
		} `json:"sample_params"`
	}
	if json.Unmarshal(b, &old) != nil || old.Width <= 0 || old.Height <= 0 {
		return nil
	}
	return &videoDetails{Prompt: old.Prompt, Negative: old.Negative, Width: old.Width, Height: old.Height, Model: filepath.Base(old.Models.Diffusion), Steps: old.Sample.Steps, CFG: old.Sample.Guidance.CFG, Sampler: old.Sample.Method, Scheduler: old.Sample.Scheduler}
}
