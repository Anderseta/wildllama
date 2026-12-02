package llm

import (
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestNativeTokenCount(t *testing.T) {
	for _, tc := range []struct {
		reply string
		count int
	}{
		{`{"count":0}`, 0},
		{`{"count":59392}`, 59392},
		{`{"tokens":[7,4,3]}`, 3},
		{`{ "tokens" : [] }`, 0},
		{`{"count":-1}`, -1},
		{`{"tokens":"bad"}`, -1},
		{`{"count":"bad"}`, -1},
		{`{}`, -1},
	} {
		t.Run(tc.reply, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
				var data struct {
					Content    string `json:"content"`
					CountOnly  bool   `json:"count_only"`
					AddSpecial bool   `json:"add_special"`
				}
				if err := json.NewDecoder(req.Body).Decode(&data); err != nil || !data.CountOnly || data.AddSpecial || data.Content != "text" || req.URL.Path != "/tokenize" {
					t.Errorf("unexpected count request: %+v, %v", data, err)
				}
				_, _ = w.Write([]byte(tc.reply))
			}))
			defer server.Close()
			r := &llamaServerRunner{port: server.Listener.Addr().(*net.TCPAddr).Port}
			count, err := r.TokenCount(t.Context(), "text")
			if (err != nil) != (tc.count < 0) || (err == nil && count != tc.count) {
				t.Fatalf("count=%d error=%v", count, err)
			}
			ctx, cancel := context.WithCancel(t.Context())
			cancel()
			if _, err := r.TokenCount(ctx, "text"); err != context.Canceled {
				t.Fatalf("canceled count: %v", err)
			}
		})
	}
}
