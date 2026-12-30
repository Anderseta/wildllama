package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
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
		r.GenerationSeconds = j.cumulativeVideoSeconds()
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
	return v.decodeVideoFile(id, v.videoRecordPath(id), true, nil)
}

// Playback, gallery lists and deletion only need the file record. Avoid
// allocating the window scripts and prompts on every HTTP range request.
func (v *imageService) readVideoFile(id, path string) (storedVideo, error) {
	return v.decodeVideoFile(id, path, false, nil)
}

// A player often asks for several ranges of one clip. Keep just its validated
// summary and a scrubbed read buffer. Concurrent requests can always fall back
// to an independent read without waiting for disk I/O or the generation queue.
type videoPlaybackCache struct {
	mu      sync.Mutex
	scratch []byte
	digest  [sha256.Size]byte
	record  videoRecord
}

func (v *imageService) readVideoPlayback(id string) (storedVideo, error) {
	return v.decodeVideoFile(id, v.videoRecordPath(id), false, &v.videoPlayback)
}

func (v *imageService) decodeVideoFile(id, path string, details bool, cache *videoPlaybackCache) (storedVideo, error) {
	var r storedVideo
	if !imageSafeID(id) {
		return r, fs.ErrNotExist
	}
	f, err := os.Open(path)
	if err != nil {
		return r, err
	}
	defer f.Close()
	// Range requests can repeatedly read the same escaped 256 KiB script.
	// Size one buffer from the open file, leaving room for a growth probe.
	// Never accept just a valid prefix, including during deletion recovery.
	info, err := f.Stat()
	if err != nil {
		return r, err
	}
	if !info.Mode().IsRegular() || info.Size() <= 0 || info.Size() > 4<<20 {
		return r, errors.New("tamanho de registro de vídeo inválido")
	}
	var data []byte
	size := int(info.Size()) + 1
	if cache != nil && info.Size() >= 16<<10 && cache.mu.TryLock() {
		defer cache.mu.Unlock()
		if cap(cache.scratch) < size {
			cache.scratch = make([]byte, size)
		}
		data = cache.scratch[:size]
		defer clear(data)
	} else {
		cache = nil
		data = make([]byte, size)
	}
	n, err := f.ReadAt(data, 0)
	if err != nil && err != io.EOF {
		return r, err
	}
	if int64(n) != info.Size() {
		return r, errors.New("o registro de vídeo mudou durante a leitura")
	}
	var digest [sha256.Size]byte
	if cache != nil {
		// A replacement can have the same size and modification time. Check
		// every byte, including any trailing garbage, and bind to this ID.
		digest = sha256.Sum256(data[:n])
		if cache.record.ID == id && cache.digest == digest {
			return storedVideo{videoRecord: cache.record}, nil
		}
	}
	var target any = &r.videoRecord
	if details {
		target = &r
	}
	if err = json.Unmarshal(data[:n], target); err != nil {
		return r, err
	}
	if !validVideoPath(id, r.videoRecord) {
		return r, errors.New("registro de vídeo inválido")
	}
	// A malformed summary can itself contain megabytes of strings.
	if cache != nil && len(r.Path)+len(r.FrameAssetID)+len(r.AttentionUsed) <= 16<<10 {
		cache.record, cache.digest = r.videoRecord, digest
	}
	return r, nil
}

func validVideoPath(id string, r videoRecord) bool {
	return imageSafeID(id) && r.ID == id && filepath.IsAbs(r.Path) && filepath.Base(r.Path) == "video.webm" && filepath.Base(filepath.Dir(r.Path)) == id
}

// A record must never claim successful publication for an empty, missing or
// unrelated file. Check the managed output without decoding a second time.
func checkVideoOutput(id string, r videoRecord) error {
	_, err := videoOutputInfo(id, r)
	return err
}

func videoOutputInfo(id string, r videoRecord) (os.FileInfo, error) {
	if !validVideoPath(id, r) {
		return nil, errors.New("registro de vídeo inválido")
	}
	root, err := openVideoRoot(r)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	return r.checkOutput(root, filepath.Join(id, "video.webm"))
}

// Older records only describe the path. New clips also carry the size and
// modification time at publication, so a replacement cannot silently take
// the place of a finished output or cause loss of its saved checkpoint.
func (r videoRecord) checkOutput(root *os.Root, name string) (os.FileInfo, error) {
	info, err := root.Lstat(name)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() == 0 {
		return nil, errors.New("arquivo de vídeo inválido ou vazio")
	}
	if r.Bytes != 0 && info.Size() != r.Bytes || r.ModifiedNS != 0 && info.ModTime().UnixNano() != r.ModifiedNS {
		return nil, errors.New("o arquivo do vídeo mudou desde a geração")
	}
	return info, nil
}

func openVideoOutput(r videoRecord) (*os.File, os.FileInfo, error) {
	root, err := openVideoRoot(r)
	if err != nil {
		return nil, nil, err
	}
	defer root.Close()
	name := filepath.Join(r.ID, "video.webm")
	before, err := r.checkOutput(root, name)
	if err != nil {
		return nil, nil, err
	}
	file, err := root.Open(name)
	if err != nil {
		return nil, nil, err
	}
	info, err := file.Stat()
	if err != nil || !os.SameFile(before, info) || before.Size() != info.Size() || !before.ModTime().Equal(info.ModTime()) {
		file.Close()
		return nil, nil, errors.New("o arquivo do vídeo mudou ao abrir")
	}
	return file, info, nil
}

// A failure to refresh timings is harmless if a matching published record
// already exists. Without either record, retain the checkpoint and its voice.
func (v *imageService) finalizeVideoRecordLocked(job *imageJob) {
	stored := storedVideo{videoRecord: *job.VideoFile}
	if err := checkVideoOutput(job.ID, stored.videoRecord); err != nil {
		job.VideoRecordPending = true
		job.CheckpointError = "Não foi possível confirmar o vídeo na finalização. " + err.Error()
		return
	}
	stored.fromJob(job)
	if err := v.writeVideoRecordLocked(stored); err != nil {
		slog.Warn("save final video timings", "id", job.ID, "error", err)
		// A matching file alone cannot confirm the storyboard or duration.
		// Apply the same checks as restart before releasing the saved step.
		existing, readErr := v.readVideo(job.ID)
		if readErr == nil {
			readErr = job.checkGalleryPublication(existing)
		}
		if readErr != nil {
			job.VideoRecordPending = true
			job.CheckpointError = "Registro do vídeo pendente. O ponto de retomada foi preservado. " + errors.Join(err, readErr).Error()
			return
		}
	}
	job.VideoRecordPending = false
	if err := job.dropVideoCheckpoint(); err != nil {
		job.CheckpointError = err.Error()
		slog.Warn("remove video checkpoint", "error", err)
	}
}

// Check the request as well as the file before treating an interrupted
// generation as published. Older records may lack timing or a resolved seed.
func (j *imageJob) checkRecoveredVideo(r videoRecord) error {
	if r.FrameAssetID != "" && j.ParentAssetID != "" && r.FrameAssetID != j.ParentAssetID {
		return errors.New("A imagem inicial do vídeo salvo não corresponde à geração original.")
	}
	if j.Video != nil && (r.Frames != 0 && r.Frames != j.Video.PublishedFrames() || r.FPS != 0 && r.FPS != j.Video.FPS) {
		return errors.New("A duração ou a taxa de quadros do vídeo salvo não corresponde à geração original.")
	}
	if j.Generation != nil {
		if seed := j.Generation.Profile.Seed; seed != nil && *seed >= 0 && r.Seed != *seed {
			return errors.New("A seed do vídeo salvo não corresponde à geração original.")
		}
	}
	return checkVideoOutput(j.ID, r)
}

// Resumes reuse a job ID. Before attaching a clip or copying a private
// storyboard into an older record, check the available publication and
// generation metadata. Old records may have only the file summary.
func (j *imageJob) checkGalleryPublication(r storedVideo) error {
	if j.VideoFile != nil && videoDeletionKey(*j.VideoFile) != videoDeletionKey(r.videoRecord) {
		return errors.New("O registro pertence a outro vídeo.")
	}
	d := r.Details
	if g := j.Generation; g != nil && d != nil {
		p := &g.Profile
		if d.Width != 0 && p.Width != 0 && d.Width != p.Width ||
			d.Height != 0 && p.Height != 0 && d.Height != p.Height ||
			d.Steps != 0 && p.Steps != 0 && d.Steps != p.Steps ||
			d.CFG != 0 && p.CFGScale != 0 && d.CFG != p.CFGScale ||
			d.Sampler != "" && p.Sampler != "" && d.Sampler != p.Sampler ||
			d.Scheduler != "" && p.Scheduler != "" && d.Scheduler != p.Scheduler ||
			d.Prompt != "" && g.Prompt != "" && d.Prompt != g.Prompt ||
			d.Negative != "" && g.NegativePrompt != "" && d.Negative != g.NegativePrompt ||
			d.Model != "" && p.DiffusionModel != "" && d.Model != filepath.Base(p.DiffusionModel) {
			return errors.New("Os dados do vídeo salvo não correspondem à geração original.")
		}
	}
	if video := j.Video; video != nil && d != nil {
		if d.Timeline != nil && d.Timeline.Enabled && (!video.LongEnabled() || *d.Timeline != *video.Long) ||
			d.Windows != 0 && d.Windows != video.Windows() ||
			d.Story != "" && d.Story != video.Story ||
			len(d.WindowPrompts) != 0 && !slices.Equal(d.WindowPrompts, video.WindowPrompts) {
			return errors.New("O roteiro do vídeo salvo não corresponde à geração original.")
		}
		h := video.History
		if d.ImportedFrames != 0 && (h == nil || d.ImportedFrames != h.Frames || d.PrefixFrames != h.Prefix || d.IncludeSource != h.Include) {
			return errors.New("A continuação do vídeo salvo não corresponde à geração original.")
		}
	}
	return j.checkRecoveredVideo(r.videoRecord)
}

// A clip's record is committed before the job history. On restart, reconnect
// published clips and copy details that older records kept only in the job.
func (v *imageService) preserveVideoDetails() {
	for _, j := range v.jobs {
		if j.recoveryReadError != nil {
			continue
		}
		interrupted := j.Status == "interrupted" && j.Kind == "video" && j.Video != nil && !j.HistoryCleared
		// A concurrent history write can capture the output while the worker
		// is still restoring text. Keep the checkpoint until we can verify
		// both this file and the matching gallery record.
		if interrupted && j.VideoFile != nil {
			j.VideoRecordPending = true
		}
		if v.videoDeleteOpen {
			if j.VideoRecordPending {
				j.CheckpointError = "Registro do vídeo pendente até a recuperação da galeria. O ponto de retomada foi preservado."
			}
			continue
		}
		if j.VideoRecordPending && j.VideoFile != nil {
			if err := j.checkRecoveredVideo(*j.VideoFile); err != nil {
				j.VideoFile = nil
				j.VideoRecordPending = false
				j.Status, j.Phase = "interrupted", "interrupted"
				j.PersistenceError = err.Error()
				continue
			}
		}
		recoverOutput := j.VideoFile == nil && interrupted
		preserveDetails := j.VideoFile != nil && (j.Generation != nil || j.VideoRecordPending) && !j.HistoryCleared
		if !(recoverOutput || preserveDetails) || !imageSafeID(j.ID) {
			continue
		}
		r, err := v.readVideo(j.ID)
		if errors.Is(err, fs.ErrNotExist) {
			if j.VideoFile == nil {
				continue
			}
			if j.VideoRecordPending {
				v.finalizeVideoRecordLocked(j)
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
			if j.VideoRecordPending {
				j.CheckpointError = err.Error()
			} else {
				j.PersistenceError = err.Error()
			}
			continue
		}
		fillDetails := r.Details == nil && j.Generation != nil
		fillTimeline := r.Details != nil && r.Details.Timeline == nil && j.Video.LongEnabled()
		if recoverOutput || j.VideoRecordPending || fillDetails || fillTimeline {
			// A stale catalog entry must not cause discoverSavedStep to
			// discard a valid checkpoint or its original voice sample.
			if err := j.checkGalleryPublication(r); err != nil {
				if j.VideoRecordPending {
					j.CheckpointError = err.Error() + " O ponto de retomada foi preservado."
				} else {
					j.PersistenceError = err.Error()
				}
				continue
			}
		}
		if recoverOutput {
			j.VideoFile = &r.videoRecord
		}
		if j.VideoRecordPending && j.VideoFile != nil {
			// Interrupted history only has partial timings. Preserve details
			// that already reached the gallery before the process stopped.
			if !interrupted || r.Details == nil {
				v.finalizeVideoRecordLocked(j)
				continue
			}
			j.VideoRecordPending, j.CheckpointError = false, ""
		}
		if fillDetails || fillTimeline {
			if r.Details == nil {
				r.fromJob(j)
			} else {
				r.Details.addTimeline(j.Video)
			}
			if err := v.writeVideoRecordLocked(r); err != nil {
				j.PersistenceError = err.Error()
			}
		}
	}
}

func (v *imageService) loadVideoGalleryLocked() error {
	return v.loadVideoGalleryContextLocked(context.Background())
}

func (v *imageService) loadVideoGalleryContextLocked(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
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
	badRecords := false
	for _, e := range entries {
		if err := ctx.Err(); err != nil {
			return err
		}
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
		r, err := v.readVideoFile(id, v.videoRecordPath(id))
		if err != nil {
			slog.Warn("unreadable video gallery entry", "id", id, "error", err)
			badRecords = true
			continue
		}
		archive[id] = r.videoRecord
	}
	// Frame cleanup must never rely on an interrupted, partial scan.
	v.videoArchive, v.badVideoRecords = archive, badRecords
	return nil
}

func compareGalleryVideos(a, b videoRecord) int {
	if order := b.Created.Compare(a.Created); order != 0 {
		return order
	}
	return strings.Compare(b.ID, a.ID)
}

func (v *imageService) dayVideosLocked(day string, loc *time.Location) []videoRecord {
	var results []videoRecord
	for _, r := range v.videoArchive {
		if r.Created.In(loc).Format(imageGalleryDate) == day {
			results = append(results, r)
		}
	}
	slices.SortFunc(results, compareGalleryVideos)
	return results
}

// Only a day deletion needs every clip. While holding the queue lock, keep
// one page plus the extra record that tells the client another page exists.
func (v *imageService) videoPageLocked(day time.Time, loc *time.Location, before videoRecord) []videoRecord {
	const limit = imageGalleryPageSize + 1
	page := make([]videoRecord, 0, limit)
	year, month, date := day.Date()
	for _, r := range v.videoArchive {
		if y, m, d := r.Created.In(loc).Date(); y != year || m != month || d != date {
			continue
		}
		if before.ID != "" && compareGalleryVideos(r, before) <= 0 {
			continue
		}
		if len(page) == limit {
			if compareGalleryVideos(r, page[limit-1]) >= 0 {
				continue
			}
			page = page[:limit-1]
		}
		i, _ := slices.BinarySearchFunc(page, r, compareGalleryVideos)
		page = slices.Insert(page, i, r)
	}
	return page
}

func videoDayToken(day, zone string, clips []videoRecord) string {
	ids := make([]string, 0, len(clips))
	for _, r := range clips {
		ids = append(ids, videoDeletionKey(r))
	}
	return imageGalleryDeleteToken(day, zone, ids)
}

// A replacement under the same job ID needs a fresh confirmation. Final
// timing updates do not change the identity of an already published clip.
func videoDeletionKey(r videoRecord) string {
	return fmt.Sprintf("%s|%d|%d|%d|%d|%s|%s", r.ID, r.Created.UnixNano(), r.Seed, r.Bytes, r.ModifiedNS, r.FrameAssetID, r.Path)
}

func (s *Server) videoGalleryHandler(c *gin.Context) {
	day, zone := c.Query("day"), c.DefaultQuery("tz", "UTC")
	loc, err := imageGalleryLocation(zone)
	if err != nil {
		c.JSON(400, gin.H{"error": err.Error()})
		return
	}
	status, result := s.imageService().videoGallery(c, day, zone, loc)
	if c.Request.Context().Err() == nil {
		c.JSON(status, result)
	}
}

// Build a detached response before writing to clients. The queue also uses mu
// for cancellation, progress and publishing completed images and videos.
func (v *imageService) videoGallery(c *gin.Context, day, zone string, loc *time.Location) (int, gin.H) {
	ctx := c.Request.Context()
	v.mu.Lock()
	if err := v.loadVideoGalleryContextLocked(ctx); err != nil {
		v.mu.Unlock()
		return 500, gin.H{"error": err.Error()}
	}
	if day == "" {
		groups := map[string][]string{}
		for _, r := range v.videoArchive {
			if ctx.Err() != nil {
				v.mu.Unlock()
				return http.StatusRequestTimeout, nil
			}
			key := r.Created.In(loc).Format(imageGalleryDate)
			groups[key] = append(groups[key], videoDeletionKey(r))
		}
		// The keys are detached. Sorting and hashing whole days no longer
		// needs to block job progress, pause or cancellation.
		v.mu.Unlock()
		days := make([]imageGalleryDay, 0, len(groups))
		for key, ids := range groups {
			if ctx.Err() != nil {
				return http.StatusRequestTimeout, nil
			}
			days = append(days, imageGalleryDay{Day: key, Count: len(ids), DeleteToken: imageGalleryDeleteToken(key, zone, ids)})
		}
		sort.Slice(days, func(i, j int) bool { return days[i].Day > days[j].Day })
		return 200, gin.H{"days": days, "today": time.Now().In(loc).Format(imageGalleryDate)}
	}
	defer v.mu.Unlock()
	date, err := time.Parse(imageGalleryDate, day)
	if err != nil {
		return 400, gin.H{"error": "dia inválido"}
	}
	if c.Request.Method == "DELETE" {
		clips := v.dayVideosLocked(day, loc)
		if len(clips) == 0 || c.Query("token") != videoDayToken(day, zone, clips) {
			return 409, gin.H{"error": "Os vídeos do dia mudaram. Atualize e confirme novamente."}
		}
		if err := v.deleteVideosContextLocked(ctx, clips); err != nil {
			return 409, gin.H{"error": err.Error()}
		}
		return 200, gin.H{"deleted": len(clips)}
	}
	var cursor videoRecord
	if before := c.Query("before"); before != "" {
		// The timestamp + ID cursor stays valid if an earlier page is deleted.
		stamp, id, ok := strings.Cut(before, "|")
		when, err := time.Parse(time.RFC3339Nano, stamp)
		if !ok || err != nil || !imageSafeID(id) {
			return 400, gin.H{"error": "cursor inválido"}
		}
		cursor.Created, cursor.ID = when, id
	}
	clips := v.videoPageLocked(date, loc, cursor)
	next := ""
	if len(clips) > imageGalleryPageSize {
		clips = clips[:imageGalleryPageSize]
		last := clips[len(clips)-1]
		next = last.Created.Format(time.RFC3339Nano) + "|" + last.ID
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

// Publication can precede text restoration. Check the full selection under
// the queue lock, scanning the unbounded set of paused jobs only once.
func (v *imageService) canDeleteVideoLocked(clips ...videoRecord) error {
	if v.jobHistoryError != nil {
		return v.jobHistoryError
	}
	selected := make(map[string]bool, len(clips))
	for _, r := range clips {
		if cached, ok := v.videoArchive[r.ID]; ok && cached != r && videoDeletionKey(cached) != videoDeletionKey(r) {
			v.videoArchive = nil
			v.videoRevision++
			return errors.New("O registro do vídeo mudou. Atualize e confirme novamente.")
		}
		selected[r.ID] = true
	}
	for _, j := range v.jobs {
		if !selected[j.ID] {
			continue
		}
		if j.canResumeVideo() {
			return errors.New("Há uma tentativa retomável com este identificador. Conclua ou descarte a tentativa antes de excluir o vídeo.")
		}
		if j.VideoRecordPending || j.recoveryReadError != nil {
			return errors.New("Aguarde a recuperação do registro do vídeo antes de excluí-lo.")
		}
		if j.executing || !imageTerminal(j.Status) {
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
		if _, err = r.checkOutput(root, rel); err == nil {
			err = root.Remove(rel)
		}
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
	ctx := c.Request.Context()
	status, result := s.imageService().videoDetail(ctx, c.Param("id"), c.Request.Method == "DELETE")
	if ctx.Err() != nil {
		return
	}
	if result == nil {
		c.Status(status)
		return
	}
	c.JSON(status, result)
}

func (v *imageService) videoDetail(ctx context.Context, id string, remove bool) (int, any) {
	if remove {
		v.mu.Lock()
		defer v.mu.Unlock()
		if ctx.Err() != nil {
			return http.StatusRequestTimeout, nil
		}
		if err := v.recoverVideoDeletionLocked(); err != nil {
			return 500, gin.H{"error": err.Error()}
		}
	}
	// A legacy storyboard may use a different schema. Deleting an owned
	// clip, like playback, needs only its validated file record.
	r, err := v.decodeVideoFile(id, v.videoRecordPath(id), !remove, nil)
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) {
			return 404, nil
		}
		return 500, gin.H{"error": err.Error()}
	}
	if remove {
		if err := v.deleteVideosContextLocked(ctx, []videoRecord{r.videoRecord}); err != nil {
			return 409, gin.H{"error": err.Error()}
		}
		return 200, gin.H{"deleted": true}
	}
	if r.Details == nil {
		r.Details = legacyVideoDetails(ctx, r.videoRecord)
	}
	return 200, r
}

// Only the metadata can be reused. Reopen and verify the actual output even
// on a cache hit, including HEAD and range requests.
func (s *Server) openVideoPlayback(c *gin.Context) (videoRecord, *os.File, os.FileInfo) {
	ctx := c.Request.Context()
	if ctx.Err() != nil {
		return videoRecord{}, nil, nil
	}
	r, err := s.imageService().readVideoPlayback(c.Param("id"))
	if ctx.Err() != nil {
		return videoRecord{}, nil, nil
	}
	if err != nil {
		c.Status(404)
		return videoRecord{}, nil, nil
	}
	f, info, err := openVideoOutput(r.videoRecord)
	if err != nil {
		c.Status(404)
		return videoRecord{}, nil, nil
	}
	return r.videoRecord, f, info
}

func (s *Server) videoPosterHandler(c *gin.Context) {
	r, f, info := s.openVideoPlayback(c)
	if f == nil {
		return
	}
	ctx := c.Request.Context()
	var content io.ReadSeeker
	var err error
	if c.Request.Method == http.MethodHead {
		// With an explicit MIME type, ServeContent only seeks to compute
		// the response length and ranges for HEAD. No payload is needed.
		var size int64
		size, err = imagegen.MiddleVideoWebPSizeContext(ctx, f, r.Frames)
		content = io.NewSectionReader(bytes.NewReader(nil), 0, size)
	} else {
		var data []byte
		data, err = imagegen.MiddleVideoWebPContext(ctx, f, r.Frames)
		content = bytes.NewReader(data)
	}
	// The WebP owns its bytes. A slow viewer must not keep the original
	// clip locked against deletion after extraction on Windows.
	f.Close()
	if ctx.Err() != nil {
		return
	}
	if err != nil {
		c.JSON(422, gin.H{"error": err.Error()})
		return
	}
	c.Header("Cache-Control", "private, max-age=86400, immutable")
	c.Header("Content-Type", "image/webp")
	http.ServeContent(c.Writer, c.Request, "poster.webp", info.ModTime(), content)
}

func legacyVideoDetails(ctx context.Context, r videoRecord) *videoDetails {
	f, _, err := openVideoOutput(r)
	if err != nil {
		return nil
	}
	defer f.Close()
	b, err := imagegen.EmbeddedVideoParametersContext(ctx, f, r.Frames)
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
