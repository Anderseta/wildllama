package server

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
)

type mutatingShowWriter struct{ gin.ResponseWriter }

func (w mutatingShowWriter) WriteModelResponse(r *api.ShowResponse) error {
	r.Tensors[0].Shape[0] = 99
	r.ModelInfo["vocabulary"].([]string)[0] = "changed"
	return nil
}

func TestWarmShowResponsesKeepClientChangesPrivate(t *testing.T) {
	setTestHome(t, t.TempDir())
	const name = "shared-metadata"
	createShowCacheModel(t, name, map[string]any{"test.context_length": uint32(128)})
	cache := newModelShowCache()
	cache.getModelInfo = func(api.ShowRequest) (*api.ShowResponse, error) {
		return &api.ShowResponse{ModelInfo: map[string]any{"vocabulary": []string{"original"}, "general.basename": "base"}, Tensors: []api.Tensor{{Name: "weight", Shape: []uint64{8}}}}, nil
	}
	s := Server{modelCaches: &modelCaches{show: cache}}
	router := gin.New()
	router.POST("/show", s.ShowHandler)
	router.POST("/custom", func(c *gin.Context) { c.Writer = mutatingShowWriter{c.Writer} }, s.ShowHandler)
	call := func(path, agent string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, path, strings.NewReader(`{"model":"shared-metadata"}`))
		req.Header.Set("User-Agent", agent)
		rec := httptest.NewRecorder()
		router.ServeHTTP(rec, req)
		return rec
	}
	if resp := call("/show", ""); resp.Code != 200 {
		t.Fatal(resp.Body.String())
	}
	var wg sync.WaitGroup
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for _, tc := range []struct{ path, agent, want string }{{"/custom", "", ""}, {"/show", copilotChatUserAgentPrefix + "test", name}, {"/show", "", "base"}} {
				rec := call(tc.path, tc.agent)
				if rec.Code != 200 {
					t.Errorf("status %d: %s", rec.Code, rec.Body)
					return
				}
				if tc.want == "" {
					continue
				}
				var resp api.ShowResponse
				if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
					t.Error(err)
					return
				}
				words, ok := resp.ModelInfo["vocabulary"].([]any)
				if !ok || len(words) != 1 || words[0] != "original" || resp.ModelInfo["general.basename"] != tc.want || len(resp.Tensors) != 1 || len(resp.Tensors[0].Shape) != 1 || resp.Tensors[0].Shape[0] != 8 {
					t.Errorf("shared model details changed: %s", rec.Body)
					return
				}
			}
		}()
	}
	wg.Wait()
}
