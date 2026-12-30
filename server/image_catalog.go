package server

import (
	"cmp"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"slices"

	_ "github.com/mattn/go-sqlite3"
)

// The old JSON snapshot is left untouched for recovery/downgrade. After
// migration commits, SQLite is authoritative, including deletions.
// The caller closes its connection after the operation or image series.
func (v *imageService) openImageCatalog() (*sql.DB, error) {
	path := filepath.Join(v.root, "assets.sqlite3")
	if err := imageWriteAllowed(path); err != nil {
		return nil, err
	}
	if info, err := os.Lstat(path); err == nil && !info.Mode().IsRegular() {
		return nil, errors.New("image catalog is not a regular file")
	} else if err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	if err := os.MkdirAll(v.root, 0700); err != nil {
		return nil, err
	}
	db, err := sql.Open("sqlite3", path+"?_busy_timeout=1000&_journal_mode=WAL&_synchronous=FULL")
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(1)
	if _, err = db.Exec(`CREATE TABLE IF NOT EXISTS reference_usage(id TEXT PRIMARY KEY, used INTEGER NOT NULL); CREATE INDEX IF NOT EXISTS reference_usage_recent ON reference_usage(used DESC,id DESC); CREATE TABLE IF NOT EXISTS assets (id TEXT PRIMARY KEY, record BLOB NOT NULL); CREATE TABLE IF NOT EXISTS catalog_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);`); err != nil {
		db.Close()
		return nil, err
	}
	return db, nil
}

func (v *imageService) loadImageCatalog() error {
	if _, err := os.Lstat(filepath.Join(v.root, "assets.sqlite3")); errors.Is(err, os.ErrNotExist) {
		return v.loadLegacyImageCatalog()
	} else if err != nil {
		return err
	}
	db, err := v.openImageCatalog()
	if err != nil {
		return err
	}
	defer db.Close()
	var migrated string
	if err := db.QueryRow(`SELECT value FROM catalog_meta WHERE key='json_migrated'`).Scan(&migrated); errors.Is(err, sql.ErrNoRows) {
		return v.loadLegacyImageCatalog()
	} else if err != nil {
		return err
	}
	rows, err := db.Query(`SELECT id, record FROM assets`)
	if err != nil {
		return err
	}
	defer rows.Close()
	assets := map[string]imageAssetRecord{}
	var lastGeneration *imageGenerationMetadata
	for rows.Next() {
		var id string
		var data sql.RawBytes
		var record imageAssetRecord
		if err = rows.Scan(&id, &data); err != nil {
			return err
		}
		if err = json.Unmarshal(data, &record); err != nil || id == "" || record.AssetID != id {
			return fmt.Errorf("invalid image catalog record %q", id)
		}
		// Outputs of one series often share the exact immutable generation
		// metadata. Avoid keeping another copy of both prompts for each row.
		if record.Generation != nil {
			if lastGeneration != nil && *record.Generation == *lastGeneration {
				record.Generation = lastGeneration
			} else {
				lastGeneration = record.Generation
			}
		}
		assets[id] = record
	}
	if err := rows.Err(); err != nil {
		return err
	}
	v.assets = assets
	v.assetCatalogError = nil
	return nil
}

func (v *imageService) loadLegacyImageCatalog() error {
	data, err := os.ReadFile(filepath.Join(v.root, "assets.json"))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	// Publish only complete records. A malformed legacy file must not leave
	// a partially decoded map available for migration.
	var assets map[string]imageAssetRecord
	if err := json.Unmarshal(data, &assets); err != nil {
		return fmt.Errorf("invalid saved image asset catalog: %w", err)
	}
	// Enforce the same identity as SQLite before publishing any legacy
	// entries. Migrating a conflicting key would break every subsequent load.
	for id, asset := range assets {
		if id == "" || asset.AssetID != id {
			return fmt.Errorf("invalid image catalog record %q", id)
		}
	}
	if assets != nil {
		v.assets = assets
	}
	return nil
}

// Called under v.mu. Transactions change only the affected records after the
// first migration, rather than re-encoding/fsyncing the entire asset history.
func (v *imageService) persistImageAssetsLocked(changed map[string]imageAssetRecord, removed []string) error {
	return v.commitImageAssetsLocked(nil, changed, removed, false)
}

func (v *imageService) syncImageAssetsLocked() error {
	return v.commitImageAssetsLocked(nil, v.assets, nil, true)
}

func (v *imageService) commitImageAssetsLocked(db *sql.DB, changed map[string]imageAssetRecord, removed []string, reconcile bool) error {
	if v.assetCatalogError != nil {
		return v.assetCatalogError
	}
	if db == nil {
		var err error
		db, err = v.openImageCatalog()
		if err != nil {
			return err
		}
		defer db.Close()
	}
	tx, err := db.Begin()
	if err != nil {
		return err
	}
	defer tx.Rollback()
	if reconcile {
		// Session deletion may already have unlinked files before an earlier
		// metadata commit failed. Reconcile persisted identities as well, so a
		// retry cannot leave stale rows simply because the map was updated.
		rows, err := tx.Query(`SELECT id FROM assets`)
		if err != nil {
			return err
		}
		for rows.Next() {
			var id string
			if err = rows.Scan(&id); err != nil {
				rows.Close()
				return err
			}
			if _, keep := v.assets[id]; !keep {
				removed = append(removed, id)
			}
		}
		if err = rows.Err(); err != nil {
			rows.Close()
			return err
		}
		rows.Close()
	}
	var migrated string
	err = tx.QueryRow(`SELECT value FROM catalog_meta WHERE key='json_migrated'`).Scan(&migrated)
	firstMigration := errors.Is(err, sql.ErrNoRows)
	if firstMigration {
		changed = v.assets
	} else if err != nil {
		return err
	}
	for id, asset := range changed {
		if id == "" || asset.AssetID != id {
			return fmt.Errorf("invalid image catalog record %q", id)
		}
		data, err := json.Marshal(asset)
		if err != nil {
			return err
		}
		if _, err = tx.Exec(`INSERT INTO assets(id,record) VALUES(?,?) ON CONFLICT(id) DO UPDATE SET record=excluded.record`, id, data); err != nil {
			return err
		}
		if asset.Input && asset.SessionID == "" && asset.RequestID == "" && asset.GeneratedAtMS > 0 {
			if _, err := tx.Exec(recordReferenceUse, id, asset.GeneratedAtMS); err != nil {
				return err
			}
		}
		if !asset.Input && asset.SessionID == "" && asset.BatchIndex <= 1 {
			for _, ref := range asset.ReferenceAssetIDs {
				if _, err := tx.Exec(recordReferenceUse, ref, asset.GeneratedAtMS); err != nil {
					return err
				}
			}
		}
	}
	for _, id := range removed {
		if _, err := tx.Exec("DELETE FROM reference_usage WHERE id=?", id); err != nil {
			return err
		}
		if _, err = tx.Exec(`DELETE FROM assets WHERE id=?`, id); err != nil {
			return err
		}
	}
	if firstMigration {
		if _, err = tx.Exec(`INSERT INTO catalog_meta(key,value) VALUES('json_migrated','1')`); err != nil {
			return err
		}
	}
	if err := tx.Commit(); err != nil {
		return err
	}
	v.galleryRevision++
	return nil
}

// Release private inputs that are never used for history, chat cleanup or
// resumption. A video resume rebuilds its request from the saved generation.
// Keep output roots, reference IDs, fingerprints and checkpoint state intact.
func (job *imageJob) releaseWorkBuffers() {
	if job.executing || !imageTerminal(job.Status) {
		return
	}
	job.Request.Items, job.Request.Inpaint = nil, nil
	job.Config.Profiles = nil
	job.Copy, job.LoRA = nil, nil
	if job.Generation != nil {
		job.Generation.items = nil
	}
}

func (v *imageService) persistImageJobStateLocked(job *imageJob) {
	job.releaseWorkBuffers()
	// Preserve evidence of a completed step across shutdown, including a
	// paused RAM checkpoint that saveVideoCheckpoints will flush on exit.
	if job.Video != nil {
		job.CheckpointStep = max(job.CheckpointStep, job.resumableStep())
	}
	if imageTerminal(job.Status) && !job.canResumeVideo() && !job.VideoRecordPending {
		job.voiceReference = nil
		job.VoiceDigest = ""
	}
	job.PersistenceError, job.historyWriteError = "", ""
	// A queued pause, or one before the first completed window, has no
	// checkpoint writer yet. Save its voice before publishing the pause so an
	// unexpected restart can still reconstruct the original request.
	if job.Status == "paused" && job.resumableStep() == 0 && job.VoiceDigest != "" {
		if err := job.saveResumeVoice(); err != nil {
			job.PersistenceError = resumeVoiceErrorPrefix + err.Error()
		}
	}
	v.finishImageJobWriteLocked(job, v.persistJobsLocked())
}

// A single history snapshot covers every pending job. Each independent
// recovery record and its input ownership still have to be settled separately.
func (v *imageService) finishImageJobWriteLocked(job *imageJob, err error) {
	path := filepath.Join(v.root, "job-state", job.ID+".json")
	if err != nil {
		// Keep the failed history write visible to the caller. The independent
		// record must retain only diagnostics that still apply after recovery,
		// such as a missing voice sample. A stale error can pin a detached clip.
		recovery := *job
		if job.PersistenceError != "" {
			job.PersistenceError += "; "
		}
		job.PersistenceError += "Image task state could not be saved to history: " + err.Error()
		// A sharing violation on the main history must not turn a completed
		// output into an interrupted job after restart. This small independent
		// recovery record is also checked; an out-of-space failure stays visible.
		if backupErr := writeImageJSON(path, &recovery); backupErr != nil {
			job.PersistenceError += "; recovery record failed: " + backupErr.Error()
			job.historyPending = true
		} else {
			job.historyPending = false
		}
		if recovery.PersistenceError == "" {
			job.historyWriteError = job.PersistenceError
		}
	} else {
		_ = os.Remove(path)
	}
	// Both writes can fail while cancelling a queued resume. The last
	// durable attempt still owns its detached clip until that state changes.
	if !job.historyPending && imageTerminal(job.Status) && !job.canResumeVideo() && !job.VideoRecordPending {
		v.releaseFinishedVideoInputsLocked(job)
	}
}

func (v *imageService) releaseFinishedVideoInputsLocked(job *imageJob) {
	if job.Video != nil && job.Video.History != nil {
		v.releaseVideoSourceLocked(job.Video.History.ID)
	}
	job.releaseAbandonedResumeVoice()
}

func (v *imageService) recoverImageJobStates() {
	interrupted := make(map[string]*imageJob)
	lastSaved := make(map[string]int)
	for _, job := range v.jobs {
		if job.HistoryCleared || !imageSafeID(job.ID) {
			continue
		}
		data, err := os.ReadFile(filepath.Join(v.root, "job-state", job.ID+".json"))
		var recovered imageJob
		if err == nil {
			err = json.Unmarshal(data, &recovered)
			// null and incomplete objects decode successfully. Treat them as
			// unreadable, not absent: a lost pause could free its detached clip.
			// Running batch receipts intentionally omit request metadata.
			terminal := imageTerminal(recovered.Status)
			if err == nil && (recovered.ID != job.ID || job.Kind == "video" && recovered.Kind != "video" ||
				!terminal && recovered.Status != "running" && recovered.Status != "queued" ||
				terminal && recovered.FinishedAt == nil ||
				recovered.Status == "paused" && recovered.videoCheckpointPath() == "") {
				err = errors.New("registro de recuperação de mídia incompleto")
			}
		}
		if job.Status == "interrupted" && err != nil && !errors.Is(err, os.ErrNotExist) {
			// Keep the owner of the only durable receipt through history
			// rotation. Batch images are still recoverable from the catalog.
			job.recoveryReadError = fmt.Errorf("não foi possível ler o estado da tarefa de mídia. Restaure o acesso e reinicie o Wildllama: %w", err)
			if job.Kind == "video" {
				continue
			}
		}
		valid := err == nil
		// A resume keeps the job ID. The previous attempt's recovery file
		// can survive a crash between updating jobs.json and removing it.
		if valid && job.RequeuedAt != nil {
			valid = recovered.RequeuedAt != nil && recovered.RequeuedAt.Equal(*job.RequeuedAt)
		}
		// Only a full record for this request may replace the saved job.
		// Small running batch checkpoints below contain telemetry and an asset ID.
		sameRequest := valid && job.Kind == recovered.Kind && job.RequestID == recovered.RequestID &&
			job.SessionID == recovered.SessionID && job.Fingerprint == recovered.Fingerprint
		// A successful retry keeps the original end time. If cleanup of its
		// fallback file was interrupted, prefer the repaired main history.
		if sameRequest && imageTerminal(recovered.Status) && recovered.FinishedAt != nil && (job.Status == "interrupted" || job.FinishedAt == nil || recovered.FinishedAt.After(*job.FinishedAt)) {
			*job = recovered
		}
		// The clip can be committed while its gallery record and jobs.json
		// are both unavailable. Reconnect its independent recovery record,
		// keeping the interrupted status and checking the file before reuse.
		if sameRequest && job.Kind == "video" && job.Status == "interrupted" && job.VideoFile == nil &&
			recovered.Status == "running" && !recovered.HistoryCleared && recovered.VideoFile != nil {
			job.VideoFile = recovered.VideoFile
			job.VideoRecordPending = recovered.VideoRecordPending
			if job.Generation == nil {
				job.Generation = recovered.Generation
			}
		}
		if job.Status != "interrupted" || job.Kind != "generate" || v.assetCatalogError != nil {
			continue
		}
		lastSaved[job.ID] = -1 // Single outputs from before batch indexing use zero.
		for _, asset := range job.Results {
			lastSaved[job.ID] = max(lastSaved[job.ID], asset.BatchIndex)
		}
		interrupted[job.ID] = job
		if valid && recovered.Status == "running" && recovered.Result != nil && recovered.Result.BatchIndex > lastSaved[job.ID] {
			asset, ok := v.assets[recovered.Result.AssetID]
			if ok && asset.JobID == job.ID && asset.BatchIndex == recovered.Result.BatchIndex && !asset.Input && !asset.DeletionCompleted {
				job.Progress, job.Memory, job.Timings = recovered.Progress, recovered.Memory, recovered.Timings
				job.ComputeBackend, job.RAMOffload = recovered.ComputeBackend, recovered.RAMOffload
			}
		}
	}
	if len(interrupted) == 0 {
		return
	}
	// Assets are independently durable. This also covers losing power between
	// the catalog commit and the checkpoint or deleting the checkpoint itself.
	for _, asset := range v.assets {
		job := interrupted[asset.JobID]
		if job == nil || asset.Input || asset.DeletionCompleted || asset.BatchIndex <= lastSaved[asset.JobID] || slices.Contains(job.DeletedAssetIDs, asset.AssetID) {
			continue
		}
		job.Results = append(job.Results, asset.imageAsset)
		// A catalog commit can precede its telemetry checkpoint. Advancing to
		// a new image must not carry over the previous prompt's step counters.
		count := max(job.Progress.BatchCount, asset.BatchCount)
		if asset.BatchIndex > job.Progress.BatchIndex {
			job.Progress = imageProgress{BatchIndex: asset.BatchIndex}
		}
		job.Progress.BatchCount = count
	}
	for _, job := range interrupted {
		if len(job.Results) > 0 {
			slices.SortStableFunc(job.Results, func(a, b imageAsset) int { return cmp.Compare(a.BatchIndex, b.BatchIndex) })
			first := job.Results[0]
			job.Result = &first
		}
	}
}
