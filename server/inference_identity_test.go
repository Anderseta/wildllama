package server

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
	"github.com/stretchr/testify/require"
)

func TestInferenceRejectsEmptyAttachmentsBeforeLookingUpModel(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	s := &Server{}
	for _, tc := range []struct {
		path, extra string
		handler     gin.HandlerFunc
	}{
		{"/api/chat", `"messages":[{"role":"user","content":"test","images":["YQ==",null]}]`, s.ChatHandler},
		{"/api/generate", `"images":[""]`, s.GenerateHandler},
		{"/api/embed", `"input":{"text":"test","audio":"\r\n"}`, s.EmbedHandler},
		{"/api/embed", `"input":["item",{"image":""}]`, s.EmbedHandler},
		{"/v1/systemone", `"images":[null]`, s.SystemOneHandler},
	} {
		t.Run(tc.path, func(t *testing.T) {
			rec := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(rec)
			c.Request = httptest.NewRequest("POST", tc.path, strings.NewReader(`{"model":"absent",`+tc.extra+`}`))
			c.Request.Header.Set("Content-Type", "application/json")
			tc.handler(c)
			require.Equal(t, 400, rec.Code, rec.Body.String())
			require.Contains(t, rec.Body.String(), "empty")
		})
	}
}

func TestInferencePinsTheSelectedManifest(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("selected-profile")
	require.NoError(t, manifest.WriteManifestData(name, []byte(`{"schemaVersion":2,"layers":[]}`)))
	s := newServerWithMockRunner(t, &mockRunner{})
	valid := versionProbe(t, s, "?model=selected-profile")["profile_check"].(map[string]any)["digest"].(string)
	for path, handler := range map[string]gin.HandlerFunc{
		"/api/generate":   s.GenerateHandler,
		"/api/embed":      s.EmbedHandler,
		"/api/embeddings": s.EmbeddingsHandler,
		"/v1/systemone":   s.SystemOneHandler,
	} {
		t.Run(path, func(t *testing.T) {
			for _, digest := range []string{strings.Repeat("d", 64), valid} {
				rec := httptest.NewRecorder()
				c, _ := gin.CreateTestContext(rec)
				c.Request = httptest.NewRequest("POST", path, strings.NewReader(`{"model":"selected-profile"}`))
				c.Request.Header.Set("Content-Type", "application/json")
				c.Request.Header.Set(expectedDigestHeader, digest)
				handler(c)
				if digest != valid {
					require.Equal(t, 412, rec.Code, rec.Body.String())
					require.Contains(t, rec.Body.String(), "model_changed")
				} else {
					require.Equal(t, valid, rec.Header().Get("X-Wildllama-Model-Digest"))
				}
			}
		})
	}
}

func TestExpectedLocalDigestStopsCloudDispatch(t *testing.T) {
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t.Error("guarded local request reached the remote endpoint")
		w.WriteHeader(200)
	}))
	defer upstream.Close()
	prev := cloudProxyBaseURL
	cloudProxyBaseURL = upstream.URL
	t.Cleanup(func() { cloudProxyBaseURL = prev })
	s := &Server{}
	for path, h := range map[string]gin.HandlerFunc{
		"/v1/chat/completions": cloudPassthroughMiddleware("test"),
		"/api/generate":        s.GenerateHandler,
		"/api/embed":           s.EmbedHandler,
		"/api/embeddings":      s.EmbeddingsHandler,
	} {
		t.Run(path, func(t *testing.T) {
			rec := httptest.NewRecorder()
			c, _ := gin.CreateTestContext(rec)
			c.Request = httptest.NewRequest("POST", path, strings.NewReader(`{"model":"example:cloud"}`))
			c.Request.Header.Set("Content-Type", "application/json")
			c.Request.Header.Set(expectedDigestHeader, strings.Repeat("c", 64))
			h(c)
			require.Equal(t, 412, rec.Code, rec.Body.String())
			require.Contains(t, rec.Body.String(), "model_changed")
		})
	}
}
