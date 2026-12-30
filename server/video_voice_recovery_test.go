package server

import (
	"bytes"
	"encoding/json"
	"net/http"
	"os"
	"testing"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func TestMiniMaxVoiceSizeBeforeReplay(t *testing.T) {
	const recipe = imagegen.MiniMaxVideoPackageID
	req := videoJobRequest{RequestID: "retry", Prompt: "river"}
	v := &imageService{jobs: []*imageJob{{ID: "existing", RequestID: req.RequestID,
		Kind: "video", Status: "completed", Fingerprint: req.fingerprint("t2v", recipe)}}}
	code, _ := v.submitVideoJob("t2v", recipe, nil, req)
	require.Equal(t, http.StatusAccepted, code)
	for _, raw := range []string{`""`, `[]`} {
		require.NoError(t, json.Unmarshal([]byte(`{"voice_reference_wav":`+raw+`}`), &req))
		require.NotNil(t, req.VoiceReference)
		code, _ = v.submitVideoJob("t2v", recipe, nil, req)
		require.Equal(t, http.StatusBadRequest, code)
	}
	for _, size := range []int{imagegen.MinVideoVoiceBytes - 2, imagegen.MinVideoVoiceBytes + 1, imagegen.MaxVideoVoiceBytes + 2} {
		req.VoiceReference = make([]byte, size)
		code, _ = v.submitVideoJob("t2v", recipe, nil, req)
		require.Equal(t, http.StatusBadRequest, code)
	}
	for _, size := range []int{imagegen.MinVideoVoiceBytes, imagegen.MaxVideoVoiceBytes} {
		req.VoiceReference = make([]byte, size)
		code, _ = v.submitVideoJob("t2v", recipe, nil, req)
		require.Equal(t, http.StatusConflict, code, "a different sample still conflicts with the existing request")
	}
}

func TestMiniMaxVoiceRecoveryBeforeFirstCheckpoint(t *testing.T) {
	for _, scenario := range []string{"saved", "changed", "missing"} {
		t.Run(scenario, func(t *testing.T) {
			job := pausedVideoFixture(t.TempDir(), "first", "")
			job.Video.History = nil
			job.Status, job.Phase = "interrupted", "interrupted"
			sample := bytes.Repeat([]byte{7}, imagegen.MaxVideoVoiceBytes)
			job.VoiceDigest = videoVoiceDigest(sample)
			if scenario != "missing" {
				job.voiceReference = sample
				require.NoError(t, job.saveResumeVoice())
				job.voiceReference = nil
			}
			if scenario == "changed" {
				other := bytes.Clone(sample)
				other[len(other)-1]++
				require.NoError(t, os.WriteFile(job.videoCheckpointPath()+".voice", other, 0600))
			}
			job.discoverSavedStep()
			require.Nil(t, job.voiceReference)
			require.Zero(t, job.resumableStep())
			if scenario != "saved" {
				require.Equal(t, "interrupted", job.Status)
				require.False(t, job.canResumeVideo())
				require.False(t, job.ResumeFromStart)
				return
			}
			require.Equal(t, "paused", job.Status)
			require.True(t, job.ResumeFromStart)
			require.True(t, job.canResumeVideo())
			got, err := job.resumeVoice()
			require.NoError(t, err)
			require.True(t, bytes.Equal(sample, got))
		})
	}
}
