package server

import (
	"context"
	"net"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/stretchr/testify/require"
)

func TestCloudShowRejectsIncompleteRefresh(t *testing.T) {
	setupModelRecommendationsTestEnv(t, "")
	const changed = `{"details":{"format":"changed"}}`
	for _, tc := range []struct {
		name   string
		status int
		body   string
	}{
		{"partial", 206, changed},
		{"range", 200, changed},
		{"no content", 204, changed},
		{"null", 200, "null"},
		{"missing metadata", 200, `{"error":"failed"}`},
		{"conflicting error", 200, `{"error":"failed","details":{"format":"changed"}}`},
		{"late cancel", 200, changed},
		{"second document", 200, changed + "{}"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			cache := newModelShowCache()
			key := modelShowCloudKey{Model: "m"}
			cache.setCloud(key, &api.ShowResponse{License: "original"})
			cache.client = &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				resp := jsonHTTPResponse(tc.status, tc.body)
				if tc.name == "range" {
					resp.Header.Set("Content-Range", "bytes 0-31/1024")
				}
				if tc.name == "late cancel" {
					cancel()
				}
				return resp, nil
			})}
			require.Error(t, cache.refreshCloud(ctx, key))
			info, ok := cache.getCloud(key)
			require.True(t, ok)
			require.Equal(t, "original", info.License)
			assertShowCacheBudget(t, cache)
		})
	}
}

func TestCloudShowLateRefreshRespectsEvictionAndBudget(t *testing.T) {
	setupModelRecommendationsTestEnv(t, "")
	for _, op := range []string{"evict", "replace", "oversize", "hydrate"} {
		t.Run(op, func(t *testing.T) {
			cache := newModelShowCache()
			cache.maxBytes = 16 << 10
			key := modelShowCloudKey{Model: "m"}
			if op != "hydrate" {
				cache.setCloud(key, &api.ShowResponse{License: "original"})
			}
			cache.client = &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
				if r.URL.Path == "/api/tags" {
					return jsonHTTPResponse(200, `{"models":[{"name":"m"}]}`), nil
				}
				switch op {
				case "evict":
					cache.removeCloudForTest(key)
				case "replace", "hydrate":
					cache.removeCloudForTest(key)
					cache.setCloud(key, &api.ShowResponse{License: "newer"})
				case "oversize":
					return jsonHTTPResponse(200, `{"license":"`+strings.Repeat("x", 32<<10)+`"}`), nil
				}
				return jsonHTTPResponse(200, `{"license":"late"}`), nil
			})}
			if op == "hydrate" {
				require.NoError(t, cache.hydrateCloud(t.Context()))
			} else {
				require.NoError(t, cache.refreshCloud(t.Context(), key))
			}
			info, ok := cache.getCloud(key)
			switch op {
			case "evict":
				require.False(t, ok)
			case "oversize":
				require.True(t, ok)
				require.Equal(t, "original", info.License)
			default:
				require.True(t, ok)
				require.Equal(t, "newer", info.License)
			}
			assertShowCacheBudget(t, cache)
		})
	}
}

func TestCloudRefreshFollowsListenerNotRequest(t *testing.T) {
	setupModelRecommendationsTestEnv(t, "")
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	ln, err := net.Listen("tcp4", "127.0.0.1:0")
	require.NoError(t, err)
	defer ln.Close()

	started := make(chan context.Context, 2)
	finished := make(chan struct{}, 2)
	release := make(chan struct{})
	defer close(release)
	client := &http.Client{Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
		started <- r.Context()
		select {
		case <-release:
		case <-r.Context().Done():
		}
		finished <- struct{}{}
		return nil, context.Canceled
	})}
	recs, show := newModelRecommendationsCache(), newModelShowCache()
	recs.client, show.client = client, client
	key := modelShowCloudKey{Model: "m"}
	show.setCloud(key, &api.ShowResponse{License: "original"})
	served := make(chan error, 1)
	go func() {
		served <- serveHTTP(ctx, ln, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			recs.GetSWR(r.Context())
			show.GetCloudSWR(r.Context(), api.ShowRequest{Model: key.Model})
			w.WriteHeader(http.StatusNoContent)
		}))
	}()
	response, err := (&http.Client{Timeout: time.Second * 3}).Get("http://" + ln.Addr().String())
	require.NoError(t, err)
	response.Body.Close()
	for range 2 {
		select {
		case bg := <-started:
			require.NoError(t, bg.Err(), "refresh was canceled with the individual read")
		case <-time.After(time.Second):
			t.Fatal("refresh did not start")
		}
	}
	cancel()
	require.NoError(t, <-served)
	for range 2 {
		select {
		case <-finished:
		case <-time.After(time.Second):
			t.Fatal("refresh outlived the server")
		}
	}
}
