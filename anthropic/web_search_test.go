package anthropic

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestWebSearchRequiresCompleteResponse(t *testing.T) {
	t.Setenv("OLLAMA_NO_CLOUD", "0")
	saved := WebSearchEndpoint
	t.Cleanup(func() { WebSearchEndpoint = saved })
	for _, tc := range []struct {
		name    string
		payload string
		status  int
		ok      bool
	}{
		{"valid", `{"results":[{"title":"paper"}]}`, 200, true},
		{"no results", `{"results":[]}`, 200, true},
		{"extra object", `{"results":[]}{"error":"failed"}`, 200, false},
		{"truncated", `{"results":[]}truncated`, 200, false},
		{"null", "null", 200, false},
		{"oversized error", strings.Repeat("x", 128<<10), 502, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(tc.payload))
			}))
			defer srv.Close()
			WebSearchEndpoint = srv.URL
			got, err := WebSearch(t.Context(), "question", 2)
			if (err == nil) != tc.ok || (got != nil) != tc.ok || (err != nil && len(err.Error()) > 65536+100) {
				t.Fatalf("expected success=%v, got result=%v and error=%v", tc.ok, got != nil, err != nil)
			}
		})
	}
}
