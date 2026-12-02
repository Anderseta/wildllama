package server

import (
	"context"
	"database/sql"
	"errors"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/gin-gonic/gin"
)

const recordReferenceUse = `INSERT INTO reference_usage(id,used) VALUES(?,?)
    ON CONFLICT(id) DO UPDATE SET used=excluded.used WHERE excluded.used>reference_usage.used`

// Historical outputs carry their reference IDs. Recover recency in one catalog-only
// transaction; older unused imports fall back to their catalog insertion order.
func (v *imageService) prepareReferenceHistory(ctx context.Context, db *sql.DB) error {
	if v.referencesIndexed {
		return nil
	}
	var version string
	err := db.QueryRowContext(ctx, "SELECT value FROM catalog_meta WHERE key='reference_history_v1'").Scan(&version)
	if errors.Is(err, sql.ErrNoRows) {
		tx, err := db.BeginTx(ctx, nil)
		if err != nil {
			return err
		}
		defer tx.Rollback()
		_, err = tx.ExecContext(ctx, `INSERT INTO reference_usage(id,used)
            SELECT id, COALESCE(NULLIF(json_extract(record,'$.generated_at_ms'),0),rowid)
            FROM assets WHERE json_extract(record,'$.input')=1
            AND COALESCE(json_extract(record,'$.session_id'),'')=''
            AND COALESCE(json_extract(record,'$.request_id'),'')=''
            AND COALESCE(json_extract(record,'$.deletion_completed'),0)=0
            ON CONFLICT(id) DO UPDATE SET used=max(used,excluded.used)`)
		if err != nil {
			return err
		}
		_, err = tx.ExecContext(ctx, `INSERT INTO reference_usage(id,used)
            SELECT ref.value,max(COALESCE(NULLIF(json_extract(a.record,'$.generated_at_ms'),0),a.rowid))
            FROM assets a JOIN json_each(a.record,'$.reference_asset_ids') ref
            JOIN assets source ON source.id=ref.value
            WHERE COALESCE(json_extract(a.record,'$.session_id'),'')=''
            AND COALESCE(json_extract(a.record,'$.deletion_completed'),0)=0
            GROUP BY ref.value
            ON CONFLICT(id) DO UPDATE SET used=max(used,excluded.used)`)
		if err != nil {
			return err
		}
		if _, err = tx.ExecContext(ctx, "INSERT INTO catalog_meta(key,value) VALUES('reference_history_v1','1')"); err != nil {
			return err
		}
		if err = tx.Commit(); err != nil {
			return err
		}
	} else if err != nil {
		return err
	}
	v.referencesIndexed = true
	return nil
}

func (v *imageService) selectableReference(id string) (imageAsset, bool) {
	a, ok := v.assets[id]
	_, pending := v.assetDeletions[id]
	return a.imageAsset, ok && !pending && !a.DeletionCompleted && !v.deletedSessions[a.SessionID] && !v.deletedRequests[a.RequestID] && (!a.Input || a.SessionID == "" && a.RequestID == "")
}

func (s *Server) imageReferencesHandler(c *gin.Context) {
	recordUse := c.Request.Method == http.MethodPost
	var req struct {
		ID string `json:"asset_id"`
	}
	if recordUse {
		if err := c.ShouldBindJSON(&req); err != nil {
			c.JSON(400, gin.H{"error": "invalid reference"})
			return
		}
	}
	status, response := s.imageService().imageReferences(c.Request.Context(), recordUse, req.ID, c.Query("before"))
	c.JSON(status, response)
}

func (v *imageService) imageReferences(ctx context.Context, recordUse bool, id, cursor string) (int, gin.H) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if v.assetCatalogError != nil {
		return 500, gin.H{"error": v.assetCatalogError.Error()}
	}
	db, err := v.openImageCatalog()
	if err != nil {
		return 500, gin.H{"error": err.Error()}
	}
	defer db.Close()
	if recordUse {
		if _, ok := v.selectableReference(id); !ok {
			return 404, gin.H{"error": "reference unavailable"}
		}
		if _, err := db.ExecContext(ctx, recordReferenceUse, id, time.Now().UnixMilli()); err != nil {
			return 500, gin.H{"error": err.Error()}
		}
		return 200, gin.H{"ok": true}
	}
	if err = v.prepareReferenceHistory(ctx, db); err != nil {
		return 500, gin.H{"error": err.Error()}
	}
	query := "SELECT id,used FROM reference_usage"
	var args []any
	if cursor != "" {
		stamp, id, ok := strings.Cut(cursor, ":")
		n, e := strconv.ParseInt(stamp, 10, 64)
		if !ok || e != nil || n < 0 || len(id) > 512 || id == "" {
			return 400, gin.H{"error": "invalid reference cursor"}
		}
		query += " WHERE (used,id)<(?,?)"
		args = append(args, n, id)
	}
	rows, err := db.QueryContext(ctx, query+" ORDER BY used DESC,id DESC", args...)
	if err != nil {
		return 500, gin.H{"error": err.Error()}
	}
	defer rows.Close()
	images := make([]imageAsset, 0, imageGalleryPageSize)
	last, next := "", ""
	for rows.Next() {
		var id string
		var used int64
		if err = rows.Scan(&id, &used); err != nil {
			break
		}
		a, ok := v.selectableReference(id)
		if !ok {
			continue
		}
		if len(images) == imageGalleryPageSize {
			next = last
			break
		}
		images = append(images, a)
		last = strconv.FormatInt(used, 10) + ":" + id
	}
	if err == nil {
		err = rows.Err()
	}
	if err != nil {
		return 500, gin.H{"error": err.Error()}
	}
	return 200, gin.H{"images": images, "next": next}
}
