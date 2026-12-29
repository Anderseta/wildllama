package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"slices"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/internal/filesnapshot"
)

var (
	errImageAssetInUse    = errors.New("Uma das imagens está em uso. Aguarde a geração terminar antes de excluir.")
	errImageAssetResume   = errors.New("A imagem é necessária para retomar um vídeo. Conclua o vídeo ou descarte a tentativa salva antes de excluir a imagem.")
	errImageAssetIdentity = errors.New("invalid managed image identity")
	errImageAssetChanged  = errors.New("O arquivo da imagem mudou desde o registro e não foi excluído.")
)

// Validate before recording a deletion and again when applying a pending
// journal. A replacement may have appeared while the service was stopped.
func (asset imageAssetRecord) checkRemoval() (os.FileInfo, error) {
	if asset.DeletionCompleted {
		return nil, nil
	}
	info, err := os.Lstat(asset.Path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if !asset.matchesFile(info) {
		return nil, errImageAssetChanged
	}
	if asset.ContentSHA256 == "" {
		// On Windows, an Lstat result may not resolve its file ID until
		// after the journal is committed, when a replacement could already
		// occupy the path. Pin it now, as for the hashed records below.
		checked, err := filesnapshot.Capture(asset.Path, info)
		if err != nil {
			return nil, fmt.Errorf("%w: %w", errImageAssetChanged, err)
		}
		return checked, nil
	}
	file, info, err := openImageAssetFile(asset)
	if err != nil {
		return nil, fmt.Errorf("%w: %w", errImageAssetChanged, err)
	}
	defer file.Close()
	sum, err := imageContentSHA256(file, info)
	if err != nil {
		return nil, err
	}
	if sum != asset.ContentSHA256 {
		return nil, errImageAssetChanged
	}
	return info, nil
}

func validImageDeletionAsset(asset imageAssetRecord) bool {
	name := validImageAssetFilename(asset.Filename, asset.Input)
	return imageSafeID(asset.JobID) && (asset.RequestID == "" || imageSafeID(asset.RequestID)) && name && asset.AssetID == asset.JobID+"/"+asset.Filename &&
		filepath.IsAbs(asset.OutputRoot) && filepath.Clean(asset.Path) == filepath.Clean(filepath.Join(asset.OutputRoot, asset.relativePath()))
}

// Older receipts embedded a copy of the full prompt per output. A single
// large series could exceed the old 16 MiB read cap. Decode one entry at a
// time and validate the entire journal before exposing any deletion.
func readImageDeletionJournal(r io.Reader) (map[string]imageAssetRecord, bool, error) {
	invalid := errors.New("invalid image asset deletion journal")
	decoder := json.NewDecoder(r)
	if token, err := decoder.Token(); err != nil || token != json.Delim('{') {
		return nil, false, invalid
	}
	journal := make(map[string]imageAssetRecord)
	legacy, pending := false, false
	for decoder.More() {
		key, err := decoder.Token()
		id, ok := key.(string)
		if err != nil || !ok {
			return nil, false, invalid
		}
		var asset imageAssetRecord
		if _, duplicate := journal[id]; duplicate || decoder.Decode(&asset) != nil {
			return nil, false, invalid
		}
		if id != asset.AssetID || !validImageDeletionAsset(asset) {
			return nil, false, errors.New("invalid image asset deletion identity")
		}
		if asset.Generation != nil {
			asset.Generation = nil
			legacy = true
		}
		pending = pending || !asset.DeletionCompleted
		journal[id] = asset
	}
	if token, err := decoder.Token(); err != nil || token != json.Delim('}') {
		return nil, false, invalid
	}
	if _, err := decoder.Token(); err != io.EOF {
		return nil, false, invalid
	}
	// Recovery already rewrites the journal if any deletion was pending.
	return journal, legacy && !pending, nil
}

// Keep a durable fence independently of the bounded task history. Cleanup can
// be retried after an interrupted filesystem/SQLite write or a process restart.
func (v *imageService) loadImageAssetDeletions() {
	v.assetDeletions = map[string]imageAssetRecord{}
	f, err := os.Open(filepath.Join(v.root, "deleted-assets.json"))
	if errors.Is(err, os.ErrNotExist) {
		return
	}
	if err != nil {
		v.assetDeleteErr = err
		return
	}
	journal, compact, err := readImageDeletionJournal(f)
	f.Close()
	if err != nil {
		v.assetDeleteErr = err
		return
	}
	v.assetDeletions = journal
	if len(journal) > 0 && v.finishImageAssetDeletionLocked() != nil {
		return
	}
	if compact {
		v.assetDeleteErr = writeImageJSON(filepath.Join(v.root, "deleted-assets.json"), journal)
	}
}

func (v *imageService) fenceImageAssetRequestsLocked() error {
	if v.sessionDeleteErr != nil {
		// Do not replace a damaged session journal with a partial reconstruction
		// from individual asset deletions during startup recovery.
		return v.sessionDeleteErr
	}
	if v.deletedRequests == nil {
		v.deletedRequests = map[string]bool{}
	}
	if v.deletedSessions == nil {
		v.deletedSessions = map[string]bool{}
	}
	changed := false
	for _, asset := range v.assetDeletions {
		if asset.RequestID != "" && !v.deletedRequests[asset.RequestID] {
			v.deletedRequests[asset.RequestID] = true
			changed = true
		}
	}
	// Keep the in-memory fence after a failed write, but make sure it reaches
	// disk on retry before allowing cleanup to unlink the original.
	if changed || v.assetDeleteErr != nil {
		return v.persistImageDeletionsLocked()
	}
	return nil
}

func (v *imageService) cleanupImageAssetDeletionsLocked(checked map[string]os.FileInfo) error {
	if v.jobHistoryError != nil {
		return v.jobHistoryError
	}
	// A failed catalog read looks like an empty directory to the occupancy
	// check. Leave pending deletions untouched until the catalog recovers.
	if v.assetCatalogError != nil {
		return v.assetCatalogError
	}
	if checked == nil {
		checked = make(map[string]os.FileInfo)
	}
	if v.ownedDirectories == nil {
		v.ownedDirectories = map[string]imageOwnedDirectory{}
	}
	dirs := map[string]imageAssetRecord{}
	pending := []string{}
	var stale []string
	for id, asset := range v.assetDeletions {
		if !validImageDeletionAsset(asset) {
			return errors.New("invalid image asset deletion identity")
		}
		if _, ok := checked[id]; !ok && !asset.DeletionCompleted {
			info, err := asset.checkRemoval()
			if err != nil {
				return err
			}
			checked[id] = info
		}
	}
	for id, asset := range v.assetDeletions {
		_, listed := v.assets[id]
		delete(v.assets, id)
		if asset.DeletionCompleted {
			// Restoring an older catalog can bring back a deleted row.
			// Reconcile the row without touching the file at its old path.
			if listed {
				stale = append(stale, id)
			}
			continue
		}
		pending = append(pending, id)
		if info := checked[id]; info != nil {
			if err := removeCheckedImagePath(asset.OutputRoot, asset.relativePath(), false, info); err != nil {
				return err
			}
		}
		dirs[asset.OutputRoot+"\x00"+filepath.Dir(asset.relativePath())] = asset
	}
	occupied := make(map[string]bool, len(v.assets))
	for _, asset := range v.assets {
		occupied[filepath.Clean(asset.OutputRoot)+"\x00"+filepath.Dir(asset.relativePath())] = true
	}
	for _, asset := range dirs {
		relative := filepath.Dir(asset.relativePath())
		if !occupied[filepath.Clean(asset.OutputRoot)+"\x00"+relative] {
			if err := removeImageOwnedPath(asset.OutputRoot, relative, true); err != nil {
				return err
			}
			delete(v.ownedDirectories, asset.JobID)
		}
	}
	byJob := map[string][]string{}
	for id, asset := range v.assetDeletions {
		byJob[asset.JobID] = append(byJob[asset.JobID], id)
	}
	for _, job := range v.jobs {
		ids := byJob[job.ID]
		if len(ids) == 0 {
			continue
		}
		for _, id := range ids {
			if !slices.Contains(job.DeletedAssetIDs, id) {
				job.DeletedAssetIDs = append(job.DeletedAssetIDs, id)
			}
		}
		results := slices.DeleteFunc(append([]imageAsset(nil), job.Results...), func(a imageAsset) bool { _, gone := v.assetDeletions[a.AssetID]; return gone })
		if len(job.Results) == 0 && job.Result != nil {
			if _, gone := v.assetDeletions[job.Result.AssetID]; !gone {
				results = append(results, *job.Result)
			}
		}
		job.Results, job.Result = results, nil
		if len(results) > 0 {
			first := results[0]
			job.Result = &first
		}
	}
	if err := v.persistImageAssetsLocked(nil, append(stale, pending...)); err != nil {
		return err
	}
	if err := writeImageJSON(filepath.Join(v.root, "session-directories.json"), v.ownedDirectories); err != nil {
		return err
	}
	if err := v.persistJobsLocked(); err != nil {
		return err
	}
	for _, id := range pending {
		asset := v.assetDeletions[id]
		if err := removeImageOwnedPath(v.root, filepath.Join("job-state", asset.JobID+".json"), false); err != nil {
			return err
		}
	}
	if len(pending) > 0 {
		for _, id := range pending {
			asset := v.assetDeletions[id]
			asset.DeletionCompleted = true
			v.assetDeletions[id] = asset
		}
		if err := writeImageJSON(filepath.Join(v.root, "deleted-assets.json"), v.assetDeletions); err != nil {
			for _, id := range pending {
				asset := v.assetDeletions[id]
				asset.DeletionCompleted = false
				v.assetDeletions[id] = asset
			}
			return err
		}
	}
	return nil
}

func (s *Server) imageAssetDeleteHandler(c *gin.Context) {
	id := c.Param("id") + "/" + c.Param("filename")
	if !imageSafeID(c.Param("id")) {
		c.JSON(400, gin.H{"error": "invalid image identity"})
		return
	}
	var request struct {
		SessionID string `json:"session_id"`
	}
	if c.Request.ContentLength != 0 && !imageBind(c, &request) {
		return
	}
	status, result := s.imageService().deleteImageAsset(id, request.SessionID)
	c.JSON(status, result)
}

func (v *imageService) deleteImageAsset(id, sessionID string) (int, gin.H) {
	v.mu.Lock()
	defer v.mu.Unlock()
	asset, exists := v.assets[id]
	if !exists {
		asset, exists = v.assetDeletions[id]
	}
	if !exists {
		return 404, gin.H{"error": "image asset not found"}
	}
	if sessionID != "" && asset.SessionID != "" && sessionID != asset.SessionID {
		return 403, gin.H{"error": "image belongs to another chat"}
	}
	// A replay owns only the original selection. A reference that became
	// unused since the first request must never join its deletion.
	if prior, ok := v.assetDeletions[id]; ok {
		var err error
		if !prior.DeletionCompleted {
			err = v.finishImageAssetDeletionLocked()
		}
		return imageAssetDeletionResponse([]string{id}, err)
	}
	return imageAssetDeletionResponse(v.deleteImageAssetsLocked([]imageAssetRecord{asset}, ""))
}

func imageAssetDeletionResponse(removed []string, err error) (int, gin.H) {
	if err == nil {
		return http.StatusOK, gin.H{"ok": true, "deleted_asset_ids": removed}
	}
	status := http.StatusInternalServerError
	switch {
	case errors.Is(err, errImageAssetInUse), errors.Is(err, errImageAssetResume), errors.Is(err, errImageAssetChanged):
		status = http.StatusConflict
	case errors.Is(err, errImageAssetIdentity):
		status = http.StatusBadRequest
	}
	return status, gin.H{"error": err.Error()}
}

func (v *imageService) deleteImageAssetsLocked(assets []imageAssetRecord, batch string) ([]string, error) {
	if v.assetCatalogError != nil {
		return nil, v.assetCatalogError
	}
	if v.sessionDeleteErr != nil {
		return nil, v.sessionDeleteErr
	}
	if v.jobHistoryError != nil {
		return nil, v.jobHistoryError
	}
	if v.assetDeleteErr != nil {
		// A recorded filesystem failure is retryable. Invalid journals are not.
		if len(v.assetDeletions) == 0 {
			return nil, v.assetDeleteErr
		}
		for key, entry := range v.assetDeletions {
			if key != entry.AssetID || !validImageDeletionAsset(entry) {
				return nil, errors.New("invalid image deletion journal")
			}
		}
	}
	journal := maps.Clone(v.assetDeletions)
	if journal == nil {
		journal = map[string]imageAssetRecord{}
	}
	removed := map[string]bool{}
	selectedJobs := map[string]bool{}
	var refs []string
	for _, asset := range assets {
		if !validImageDeletionAsset(asset) {
			return nil, errImageAssetIdentity
		}
		if _, exists := journal[asset.AssetID]; !exists {
			asset.DeletionBatch = batch
			asset.Generation = nil
			journal[asset.AssetID] = asset
		}
		removed[asset.AssetID] = true
		selectedJobs[asset.JobID] = true
		refs = append(refs, asset.ReferenceAssetIDs...)
		refs = append(refs, asset.ParentAssetID)
	}
	retainedJobs := map[string]bool{}
	used := map[string]bool{}
	for id, asset := range v.assets {
		if _, gone := journal[id]; gone {
			continue
		}
		if !asset.Input {
			retainedJobs[asset.JobID] = true
		}
		used[asset.ParentAssetID] = true
		for _, ref := range asset.ReferenceAssetIDs {
			used[ref] = true
		}
	}
	// Collect managed input copies only when no remaining image or other job
	// needs them. Never traverse to source files outside the registered store.
	for _, job := range v.jobs {
		jobRefs := imageJobReferences(job)
		if !imageTerminal(job.Status) || job.executing {
			if selectedJobs[job.ID] {
				return nil, errImageAssetInUse
			}
			for _, ref := range jobRefs {
				if removed[ref] {
					return nil, errImageAssetInUse
				}
			}
		} else if job.needsVideoInputs() {
			for _, ref := range jobRefs {
				if removed[ref] {
					return nil, errImageAssetResume
				}
			}
		}
		if selectedJobs[job.ID] {
			refs = append(refs, jobRefs...)
			if !retainedJobs[job.ID] {
				continue
			}
		}
		for _, ref := range jobRefs {
			used[ref] = true
		}
	}
	for _, ref := range refs {
		if _, gone := journal[ref]; gone {
			removed[ref] = true
			continue
		}
		input, ok := v.assets[ref]
		// A dedicated video frame may belong to a clip older than v.jobs.
		// Only releaseVideoFramesLocked checks the complete archive.
		if ok && input.Input && !input.VideoFrame && !used[ref] {
			if !validImageDeletionAsset(input) {
				return nil, errImageAssetIdentity
			}
			input.DeletionBatch = batch
			input.Generation = nil
			journal[ref] = input
			removed[ref] = true
		}
	}
	checked := make(map[string]os.FileInfo, len(removed))
	for id := range removed {
		info, err := journal[id].checkRemoval()
		if err != nil {
			return nil, err
		}
		checked[id] = info
	}
	if err := writeImageJSON(filepath.Join(v.root, "deleted-assets.json"), journal); err != nil {
		return nil, fmt.Errorf("cannot persist image deletion: %w", err)
	}
	v.assetDeletions = journal
	if err := v.finishCheckedImageAssetDeletionLocked(checked); err != nil {
		return nil, err
	}
	ids := slices.Sorted(maps.Keys(removed))
	return ids, nil
}

func (v *imageService) finishImageAssetDeletionLocked() error {
	return v.finishCheckedImageAssetDeletionLocked(nil)
}

func (v *imageService) finishCheckedImageAssetDeletionLocked(checked map[string]os.FileInfo) error {
	v.assetDeleteErr = v.fenceImageAssetRequestsLocked()
	if v.assetDeleteErr == nil {
		v.assetDeleteErr = v.cleanupImageAssetDeletionsLocked(checked)
	}
	return v.assetDeleteErr
}
