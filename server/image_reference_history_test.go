package server

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http/httptest"
	"net/url"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

type imageReferenceRequestReader struct {
	io.Reader
	beforeRead func()
}

func (r imageReferenceRequestReader) Read(p []byte) (int, error) {
	r.beforeRead()
	return r.Reader.Read(p)
}

func TestImageReferenceNetworkIOReleasesMediaLock(t *testing.T) {
	_, service, router, _, _ := newImageBatchTestService(t)
	checkUnlocked := func() {
		t.Helper()
		if !service.mu.TryLock() {
			t.Error("media jobs cannot progress during reference HTTP I/O")
			return
		}
		service.mu.Unlock()
	}
	for _, method := range []string{"GET", "POST"} {
		var body io.Reader
		if method == "POST" {
			body = imageReferenceRequestReader{strings.NewReader(`{"asset_id":"unknown"}`), checkUnlocked}
		}
		req := httptest.NewRequest(method, "/api/images/references", body)
		if method == "POST" {
			req.Header.Set("Content-Type", "application/json")
		}
		rec := videoGalleryTestWriter{httptest.NewRecorder(), checkUnlocked}
		router.ServeHTTP(rec, req)
		if method == "POST" {
			require.Equal(t, 404, rec.Code)
		} else {
			require.Equal(t, 200, rec.Code)
		}
	}
}

func TestImageReferenceHistoryMigratesPagesAndTracksReuse(t *testing.T) {
	_, v, router, _, _ := newImageBatchTestService(t)
	const route = "/api/images/references"
	for i := 0; i < 22; i++ {
		asset := deletionFixture(t, v, fmt.Sprintf("input-%02d", i), "image.png", true)
		asset.SessionID = ""
		asset.GeneratedAtMS = int64(i + 1)
		v.assets[asset.AssetID] = asset
	}
	private := deletionFixture(t, v, "private", "image.png", true)
	private.SessionID = "chat"
	v.assets[private.AssetID] = private
	fromGallery := deletionFixture(t, v, "gallery", "image.png", false)
	out := deletionFixture(t, v, "result", "image.png", false)
	out.SessionID = ""
	out.ReferenceAssetIDs = []string{fromGallery.AssetID}
	out.GeneratedAtMS = 100
	v.assets[out.AssetID] = out
	require.NoError(t, v.syncImageAssetsLocked())
	read := func(before string) ([]imageAsset, string) {
		t.Helper()
		res := imageTestHTTP(router, "GET", route+"?before="+url.QueryEscape(before), nil, "")
		require.Equal(t, 200, res.Code, res.Body.String())
		var page struct {
			Images []imageAsset
			Next   string
		}
		require.NoError(t, json.Unmarshal(res.Body.Bytes(), &page))
		return page.Images, page.Next
	}
	page, next := read("")
	require.Len(t, page, 20)
	require.Equal(t, fromGallery.AssetID, page[0].AssetID)
	require.NotEmpty(t, next)
	rest, next := read(next)
	require.Len(t, rest, 3)
	require.Empty(t, next)
	mark := func(id string) int {
		body, _ := json.Marshal(map[string]string{"asset_id": id})
		return imageTestHTTP(router, "POST", route, body, "application/json").Code
	}
	require.Equal(t, 404, mark(private.AssetID))
	require.Equal(t, 200, mark(rest[2].AssetID))
	page, _ = read("")
	require.Equal(t, rest[2].AssetID, page[0].AssetID)
	require.NoError(t, v.persistImageAssetsLocked(nil, []string{rest[2].AssetID}))
	delete(v.assets, rest[2].AssetID)
	page, _ = read("")
	require.Equal(t, fromGallery.AssetID, page[0].AssetID)
}
