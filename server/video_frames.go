package server

import (
	"log/slog"
	"strings"
	"time"
)

// Only cropped/padded server copies explicitly marked by the uploader are
// eligible. Neither a request ID nor a missing session identifies a frame.
// The desktop draft owns the original separately. Keep unclaimed uploads for
// retries for at least a week, including when a submit acknowledgement is lost.
func (v *imageService) releaseVideoFramesLocked(released ...string) {
	if v.videoDeleteOpen || v.jobHistoryError != nil || v.assetCatalogError != nil || v.assetDeleteErr != nil {
		return
	}
	candidates := make(map[string]imageAssetRecord)
	add := func(id string, asset imageAssetRecord) {
		// A direct upload never has ancestors. The image deletion journal
		// would follow them and could collect an unrelated input if a
		// damaged catalog wrongly marked a derived asset as a private frame.
		if asset.Input && asset.VideoFrame && asset.SessionID == "" && asset.RequestID != "" &&
			asset.ParentAssetID == "" && len(asset.ReferenceAssetIDs) == 0 &&
			strings.HasPrefix(asset.JobID, "input-") && asset.AssetID == id && validImageDeletionAsset(asset) {
			candidates[id] = asset
		}
	}
	if len(released) == 0 {
		cutoff := time.Now().Add(-7 * 24 * time.Hour).UnixMilli()
		for id, asset := range v.assets {
			if asset.VideoFrame && asset.GeneratedAtMS > 0 && asset.GeneratedAtMS < cutoff {
				add(id, asset)
			}
		}
	} else {
		for _, id := range released {
			add(id, v.assets[id])
		}
	}
	if len(candidates) == 0 {
		return
	}
	for _, job := range v.jobs {
		// Publication can precede the gallery write. A recovered clip can
		// still identify its private input even without the original request.
		if job.VideoFile != nil {
			delete(candidates, job.VideoFile.FrameAssetID)
		}
		for _, ref := range imageJobReferences(job) {
			delete(candidates, ref)
		}
		if len(candidates) == 0 {
			return
		}
	}
	// Check in-memory shares before a potentially cold scan of all clips.
	for _, asset := range v.assets {
		delete(candidates, asset.ParentAssetID)
		for _, ref := range asset.ReferenceAssetIDs {
			delete(candidates, ref)
		}
		if len(candidates) == 0 {
			return
		}
	}
	// Finished clips can outlive the bounded job history.
	if err := v.loadVideoGalleryLocked(); err != nil || v.badVideoRecords {
		return
	}
	for _, clip := range v.videoArchive {
		delete(candidates, clip.FrameAssetID)
		if len(candidates) == 0 {
			return
		}
	}
	assets := make([]imageAssetRecord, 0, len(candidates))
	for _, asset := range candidates {
		assets = append(assets, asset)
	}
	// Reuse the existing durable deletion journal and rooted filesystem checks.
	if _, err := v.deleteImageAssetsLocked(assets, ""); err != nil {
		slog.Warn("video first frame cleanup pending", "error", err)
	}
}
