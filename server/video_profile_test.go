package server

import (
	"encoding/json"
	"testing"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestMiniMaxProfileSnapshotAndWindowCapabilities(t *testing.T) {
	_, _, router, _, runner := newImageTestService(t)
	for _, recipe := range []string{imagegen.MiniMaxVideoPackageID, imagegen.MiniMaxTinyPackageID} {
		t.Run(recipe, func(t *testing.T) {
			runner.status = &imagegen.RunnerStatus{Ready: true, MiniMaxWindowPrompts: true, MiniMaxVideoHistory: true}
			p := defaultMiniMaxVideoProfile()
			p.Recipe, p.AttentionBackend = recipe, "auto"
			payload, err := json.Marshal(p)
			require.NoError(t, err)
			saved := imageTestHTTP(router, "PUT", "/api/videos/config?mode=t2v&recipe="+recipe, payload, "application/json")
			require.Equal(t, 200, saved.Code, saved.Body.String())
			p.AttentionBackend = imagegen.MiniMaxAttentionFlash
			require.Contains(t, saved.Body.String(), `"profile_revision":"`+imageFingerprint(p)+`"`)
			require.Contains(t, saved.Body.String(), `"window_prompts_supported":false`)
			require.Contains(t, saved.Body.String(), `"video_history_supported":false`)

			runner.status.MiniMaxVideoWindows = true
			reloaded := imageTestHTTP(router, "GET", "/api/videos/config?mode=i2v&recipe="+recipe, nil, "")
			require.Equal(t, 200, reloaded.Code, reloaded.Body.String())
			require.Contains(t, reloaded.Body.String(), `"profile_revision":"`+imageFingerprint(p)+`"`)
			require.Contains(t, reloaded.Body.String(), `"window_prompts_supported":true`)
			require.Contains(t, reloaded.Body.String(), `"video_history_supported":true`)
		})
	}
}

func TestMiniMaxTinyMemoryChoosesNearestCompatibleRun(t *testing.T) {
	_, svc, router, _, _ := newImageTestService(t)
	p := defaultMiniMaxVideoProfile()
	p.Recipe = imagegen.MiniMaxTinyPackageID
	run := func(recipe string, frames int, peak uint64) *imageJob {
		saved := p
		saved.Recipe, saved.Frames, saved.AttentionBackend = recipe, frames, "auto"
		return &imageJob{Status: "completed", Video: &saved.VideoOptions, ComputeBackend: "gpu",
			Memory: &imageJobMemory{PeakRSSBytes: peak}, Generation: &imageGenerationSummary{Profile: saved.runtimeProfile("t2v")}}
	}
	svc.jobs = []*imageJob{
		run(p.Recipe, 39, 100),
		run(p.Recipe, 73, 200), // equally near, more recent
		run(p.Recipe, 90, 300),
		run(imagegen.MiniMaxVideoPackageID, p.Frames, 400),
		run(p.Recipe, p.Frames, 500),
	}
	svc.jobs[4].VideoFile = &videoRecord{AttentionUsed: "cpu"}
	for _, cpu := range []bool{false, true} {
		p.AllowCPUFallback = cpu
		payload, err := json.Marshal(p)
		require.NoError(t, err)
		reply := imageTestHTTP(router, "POST", "/api/videos/memory?mode=t2v&recipe="+p.Recipe, payload, "application/json")
		require.Equal(t, 200, reply.Code, reply.Body.String())
		var result map[string]json.RawMessage
		require.NoError(t, json.Unmarshal(reply.Body.Bytes(), &result))
		require.NotContains(t, result, "wan14b_qkv_bytes")
		if cpu {
			require.JSONEq(t, `{"frames":56,"peak_rss_bytes":500,"backend":"cpu"}`, string(result["previous_run"]))
		} else {
			require.JSONEq(t, `{"frames":73,"peak_rss_bytes":200,"backend":"gpu"}`, string(result["previous_run"]))
		}
	}
}

func TestWanProfileMemoryKeepsProjectionEstimate(t *testing.T) {
	_, _, router, _, _ := newImageTestService(t)
	p := defaultVideoProfile()
	payload, err := json.Marshal(p)
	require.NoError(t, err)
	reply := imageTestHTTP(router, "POST", "/api/videos/memory?mode=t2v", payload, "application/json")
	require.Equal(t, 200, reply.Code, reply.Body.String())
	var result struct {
		LatentFrames int   `json:"latent_frames"`
		QKVBytes     int64 `json:"wan14b_qkv_bytes"`
	}
	require.NoError(t, json.Unmarshal(reply.Body.Bytes(), &result))
	require.Equal(t, 9, result.LatentFrames)
	require.Equal(t, int64(52*30*9*5120*3*4), result.QKVBytes)
}
