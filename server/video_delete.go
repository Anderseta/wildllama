package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"log/slog"
	"os"
	"path/filepath"
)

// One writer under imageService.mu. Journal only IDs. Stage each file by
// renaming it on its own volume, then publish a single durable commit.
type videoDeletion struct {
	Token     string
	IDs       []string
	FrameIDs  []string `json:",omitempty"`
	Committed bool
}

func (v *imageService) videoDeletionPath() string {
	return filepath.Join(v.root, "video-delete.json")
}

func (v *imageService) deleteVideosLocked(clips []videoRecord) error {
	return v.deleteVideosContextLocked(context.Background(), clips)
}

func (v *imageService) deleteVideosContextLocked(ctx context.Context, clips []videoRecord) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := v.canDeleteVideoLocked(clips...); err != nil {
		return err
	}
	tx := videoDeletion{Token: newImageID(), IDs: make([]string, 0, len(clips))}
	for _, clip := range clips {
		if err := ctx.Err(); err != nil {
			return err
		}
		// The day view caches records. Never stage a path from that cache if
		// the record that recovery would use has since changed or vanished.
		current, err := v.readVideoFile(clip.ID, v.videoRecordPath(clip.ID))
		if err != nil || videoDeletionKey(clip) != videoDeletionKey(current.videoRecord) {
			v.videoArchive = nil
			v.videoRevision++
			return errors.New("Os registros de vídeo mudaram. Atualize e confirme novamente.")
		}
		tx.IDs = append(tx.IDs, clip.ID)
		if clip.FrameAssetID != "" {
			tx.FrameIDs = append(tx.FrameIDs, clip.FrameAssetID)
		}
	}
	// Once the journal is started, finish the commit or rollback even if
	// the client goes away. Before then no file has moved.
	if err := ctx.Err(); err != nil {
		return err
	}
	if err := writeImageJSON(v.videoDeletionPath(), tx); err != nil {
		return err
	}
	v.videoDeleteOpen = true
	rollback := func(err error) error {
		tx.Committed = false
		return errors.Join(fmt.Errorf("não foi possível preparar a exclusão dos vídeos: %w", err), v.finishVideoDeletionLocked(tx))
	}
	for _, clip := range clips {
		record := v.videoRecordPath(clip.ID)
		if err := os.Rename(record, record+"."+tx.Token); err != nil {
			return rollback(err)
		}
		if err := tx.moveOutput(clip, true); err != nil {
			return rollback(err)
		}
	}
	tx.Committed = true
	if err := writeImageJSON(v.videoDeletionPath(), tx); err != nil {
		return rollback(err)
	}
	if err := v.finishVideoDeletionLocked(tx); err != nil {
		return err
	}
	if len(tx.FrameIDs) > 0 {
		v.releaseVideoFramesLocked(tx.FrameIDs...)
	}
	return nil
}

func (tx videoDeletion) moveOutput(clip videoRecord, stage bool) error {
	root, err := openVideoRoot(clip)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	defer root.Close()
	name := filepath.Join(clip.ID, "video.webm")
	staged := name + "." + tx.Token
	if tx.Committed {
		if _, err := clip.checkOutput(root, staged); err != nil && !errors.Is(err, fs.ErrNotExist) {
			return err
		}
		if err := root.Remove(staged); err != nil && !errors.Is(err, fs.ErrNotExist) {
			return err
		}
		_ = root.Remove(clip.ID) // only if empty
		return nil
	}
	if !stage {
		name, staged = staged, name
	}
	_, err = clip.checkOutput(root, name)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	if _, err := root.Lstat(staged); !errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("destino já existe ou está inacessível: %s", clip.ID)
	}
	return root.Rename(name, staged)
}

func (v *imageService) recoverVideoDeletionLocked() error {
	if !v.videoDeleteOpen {
		return nil
	}
	frames, err := v.recoverVideoDeletionJournalLocked()
	if err != nil {
		return err
	}
	if len(frames) != 0 {
		v.releaseVideoFramesLocked(frames...)
	}
	// If the journal was blocked at startup, both cleanup passes were
	// deferred. The next successful gallery access can now finish them.
	v.scrubDeletedVideoHistory()
	v.recoverDetachedVideoSources()
	return nil
}

// During startup, wait until the image deletion journals and all resumable
// jobs are loaded before releasing frames from a committed video deletion.
func (v *imageService) recoverVideoDeletionJournalLocked() ([]string, error) {
	if !v.videoDeleteOpen {
		return nil, nil
	}
	data, err := os.ReadFile(v.videoDeletionPath())
	if errors.Is(err, fs.ErrNotExist) {
		v.videoDeleteOpen = false
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var tx videoDeletion
	if err := json.Unmarshal(data, &tx); err != nil {
		return nil, err
	}
	if !imageSafeID(tx.Token) || len(tx.IDs) == 0 {
		return nil, errors.New("registro de exclusão inválido")
	}
	var frames []string
	if tx.Committed {
		// Records for earlier clips may already be gone if a later cleanup
		// failed. Retain their private frame IDs through the entire commit.
		frames = tx.FrameIDs
	}
	for _, id := range tx.IDs {
		if !imageSafeID(id) {
			return nil, errors.New("identificador de vídeo inválido")
		}
		if tx.Committed && len(tx.FrameIDs) == 0 {
			// Collect the private frame ID before finishVideoFile removes
			// its last record. A rollback retains the clip and its frame.
			clip, err := v.readVideoFile(id, v.videoRecordPath(id)+"."+tx.Token)
			if err != nil && !errors.Is(err, fs.ErrNotExist) {
				return nil, err
			}
			if err == nil && clip.FrameAssetID != "" {
				frames = append(frames, clip.FrameAssetID)
			}
		}
	}
	// Upgrade a legacy commit before removing any staged records. A second
	// interruption must not lose the frames of already cleaned clips.
	if len(tx.FrameIDs) == 0 && len(frames) > 0 {
		tx.FrameIDs = frames
		if err := writeImageJSON(v.videoDeletionPath(), tx); err != nil {
			return nil, err
		}
	}
	if err := v.finishVideoDeletionLocked(tx); err != nil {
		return nil, err
	}
	return frames, nil
}

func (v *imageService) finishVideoDeletionLocked(tx videoDeletion) error {
	if tx.Committed {
		ids := make(map[string]bool, len(tx.IDs))
		for _, id := range tx.IDs {
			ids[id] = true
			delete(v.videoArchive, id)
		}
		v.videoRevision++
		for i, j := range v.jobs {
			if ids[j.ID] && j.Kind == "video" {
				if err := j.dropVideoCheckpoint(); err != nil {
					return err
				}
				v.jobs[i] = videoTombstone(j)
			}
		}
		if err := v.persistJobsLocked(); err != nil {
			return err
		}
	}
	var failures error
	for _, id := range tx.IDs {
		if err := v.finishVideoFile(tx, id); err != nil {
			failures = errors.Join(failures, err)
		}
	}
	if failures != nil {
		if tx.Committed {
			return fmt.Errorf("vídeos excluídos, limpeza de arquivos pendente: %w", failures)
		}
		return fmt.Errorf("restauração de vídeos pendente: %w", failures)
	}
	if err := os.Remove(v.videoDeletionPath()); err != nil {
		return err
	}
	v.videoDeleteOpen = false
	return nil
}

func (v *imageService) finishVideoFile(tx videoDeletion, id string) error {
	record := v.videoRecordPath(id)
	pending := record + "." + tx.Token
	clip, err := v.readVideoFile(id, pending)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	if err = tx.moveOutput(clip.videoRecord, false); err != nil {
		return err
	}
	if tx.Committed {
		if err = removeVideoState(v.root, id); err != nil {
			return err
		}
		return os.Remove(pending)
	}
	if _, err = os.Lstat(record); !errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("registro já existe ou está inacessível: %s", id)
	}
	return os.Rename(pending, record)
}

func removeVideoState(root, id string) error {
	err := os.Remove(filepath.Join(root, "job-state", id+".json"))
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	return err
}

// Keep the request's place in the bounded history. Without its timestamps
// even the most recent deletion is evicted first, allowing duplicate work.
func videoTombstone(j *imageJob) *imageJob {
	return &imageJob{ID: j.ID, Kind: j.Kind, RequestID: j.RequestID, Fingerprint: j.Fingerprint,
		CreatedAt: j.CreatedAt, FinishedAt: j.FinishedAt, Status: j.Status, Phase: j.Status, HistoryCleared: true}
}

// A durable history clear is also the retry record for checkpoint and
// private input cleanup. Keep it until the compact tombstone replaces it.
func (j *imageJob) pendingVideoCleanup() bool {
	return j.Kind == "video" && j.HistoryCleared && j.VideoFile == nil && (j.Generation != nil || j.Video != nil)
}

func (v *imageService) scrubDeletedVideoHistory() {
	if v.videoDeleteOpen || v.jobHistoryError != nil {
		return
	}
	changed := false
	for i, j := range v.jobs {
		if !j.pendingVideoCleanup() {
			continue
		}
		if err := j.dropVideoCheckpoint(); err != nil {
			slog.Warn("video checkpoint cleanup", "error", err)
			continue
		}
		if err := removeVideoState(v.root, j.ID); err != nil {
			slog.Warn("video state cleanup", "error", err)
			continue
		}
		v.jobs[i] = videoTombstone(j)
		changed = true
	}
	if changed {
		if err := v.persistJobsLocked(); err != nil {
			slog.Warn("video history cleanup", "error", err)
		}
	}
}
