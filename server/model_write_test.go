package server

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
	"github.com/stretchr/testify/require"
)

func TestModelWriteRejectsIncompleteEnvelope(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	s := &Server{}
	name := model.ParseName("owner/shared:q4")
	require.NoError(t, manifest.WriteManifestData(name, []byte(`{"schemaVersion":2,"layers":[]}`)))
	digest := "sha256:" + strings.Repeat("a", 64)
	require.NoError(t, manifest.PinDownload(name, []string{digest}))
	blob, err := manifest.BlobsPath(digest)
	require.NoError(t, err)
	require.NoError(t, os.WriteFile(blob+"-partial", []byte("progress"), 0600))
	for _, tc := range []struct {
		name    string
		handler gin.HandlerFunc
		body    string
	}{
		{"discard", s.DiscardDownloadHandler, `{"model":"owner/shared:q4"}{}`},
		{"oversize", s.DiscardDownloadHandler, `{"model":"owner/shared:q4"}` + strings.Repeat(" ", 8192)},
		{"copy", s.CopyHandler, `{"source":"owner/shared:q4","destination":"copy"}{`},
		{"delete", s.DeleteHandler, `{"model":"owner/shared:q4"}{"model":"other"}`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(w)
			c.Request = httptest.NewRequest("POST", "/", strings.NewReader(tc.body))
			tc.handler(c)
			require.Equal(t, http.StatusBadRequest, w.Code)
		})
	}
	require.FileExists(t, blob+"-partial")
	_, err = manifest.ReadManifestData(name)
	require.NoError(t, err)
}

func TestModelWriteReportsActualDownloadSourceBeforeTransfer(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("owner/shared:q4")
	require.NoError(t, manifest.SetModelOrigin(name, manifest.ModelOriginRecord{Source: "hf.co/owner/shared:q4"}))
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	var first map[string]any
	err := PullModel(ctx, name.String(), "", &registryOptions{}, func(p api.ProgressResponse) {
		cancel() // Never contact any registry.
		if first == nil {
			b, _ := json.Marshal(p)
			require.NoError(t, json.Unmarshal(b, &first))
		}
	})
	require.Error(t, err)
	require.Equal(t, "huggingface.co/owner/shared:q4", first["download_source"])
	require.ErrorIs(t, err, context.Canceled)
}

func TestModelWriteAliasesSerializeOnlyOneDestination(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	first := model.ParseName("huggingface.co/owner/shared:q4")
	alias := model.ParseName("OWNER/Shared:Q4")
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	release, err := acquirePullTarget(ctx, first, nil)
	require.NoError(t, err)
	defer func() {
		if release != nil {
			release()
		}
	}()
	other, err := acquirePullTarget(ctx, model.ParseName("owner/shared:q8"), nil)
	require.NoError(t, err)
	other()
	s := &Server{}
	for _, request := range []struct {
		handler gin.HandlerFunc
		body    any
	}{
		{s.CreateHandler, api.CreateRequest{Model: alias.String()}},
		{s.DeleteHandler, api.DeleteRequest{Model: alias.String()}},
		{s.CopyHandler, api.CopyRequest{Source: "base", Destination: alias.String()}},
	} {
		w := createRequest(t, request.handler, request.body)
		require.Equal(t, http.StatusConflict, w.Code, w.Body.String())
	}
	// Nested self-pull is already protected. A cyclic dependency must fail
	// immediately, without disabling the original writer.
	nested := context.WithValue(ctx, createTargetKey{}, modelWriteKey(first))
	self, err := acquirePullTarget(nested, alias, nil)
	require.NoError(t, err)
	self()
	_, err = acquirePullTarget(context.WithValue(ctx, createTargetKey{}, "other"), alias, nil)
	require.ErrorIs(t, err, errModelWriteBusy)
	waiting, stop := context.WithCancel(ctx)
	defer stop()
	_, err = acquirePullTarget(waiting, alias, func(api.ProgressResponse) { stop() })
	require.ErrorIs(t, err, context.Canceled)
	next, err := acquirePullTarget(ctx, alias, func(api.ProgressResponse) {
		release()
		release = nil
	})
	require.NoError(t, err)
	next()
	require.NoError(t, ctx.Err())
	require.True(t, downloadCleanupGate.TryLock())
	downloadCleanupGate.Unlock()
}
