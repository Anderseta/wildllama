package server

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"image"
	"image/png"
	"testing"
	"time"

	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func maskedBatchFixture(t testing.TB) (imageJobRequest, imageProfile) {
	t.Helper()
	mask := image.NewGray(image.Rect(0, 0, 512, 512))
	mask.Pix[0] = 255
	var encoded bytes.Buffer
	require.NoError(t, png.Encode(&encoded, mask))
	req := imageJobRequest{Prompt: "scene", ReferenceImages: []string{"mask-base"}, Inpaint: &imagegen.InpaintMask{AssetID: "mask-base", PNG: base64.StdEncoding.EncodeToString(encoded.Bytes())}}
	for i := 0; i < 16; i++ {
		req.Items = append(req.Items, imagePromptItem{Prompt: "a view", Steps: new(i + 1)})
	}
	profile := imagegen.DefaultProfile("")
	profile.Sigmas = ""
	return req, imageProfile{Profile: profile}
}

func BenchmarkImageMaskedBatchPlan(b *testing.B) {
	req, profile := maskedBatchFixture(b)
	b.ReportAllocs()
	for b.Loop() {
		_, err := imageGenerationFor(req, profile)
		if err != nil {
			b.Fatal(err)
		}
	}
}

func TestImageMaskedBatchPlan(t *testing.T) {
	req, profile := maskedBatchFixture(t)
	first, err := imageGenerationFor(req, profile)
	require.NoError(t, err)
	require.True(t, first.Profile.PreserveReferenceSize)
	require.Len(t, first.items, len(req.Items))
	admission, err := planImageGeneration(req, profile, false)
	require.NoError(t, err)
	require.Nil(t, admission.items)
	require.Equal(t, first.Count, admission.Count)
	require.Equal(t, first.Prompt, admission.Prompt)
	require.Equal(t, first.Profile, admission.Profile)
	for i, item := range first.items {
		require.Equal(t, i+1, item.Steps)
		require.Contains(t, item.Prompt, "scene\na view")
	}
	req.Items[15].Seed = new(int64(-2))
	_, err = planImageGeneration(req, profile, false)
	require.ErrorContains(t, err, "image 16")
	_, err = imageGenerationFor(req, profile)
	require.ErrorContains(t, err, "image 16")
	req.Items[15].Seed = nil
	req.Inpaint.PNG = "broken"
	_, err = imageGenerationFor(req, profile)
	require.ErrorContains(t, err, "base64")
}

func TestImageBatchHistoryDropsWorkBuffers(t *testing.T) {
	req, profile := maskedBatchFixture(t)
	plan, err := imageGenerationFor(req, profile)
	require.NoError(t, err)
	job := &imageJob{Kind: "generate", ID: "batch", Request: req, Generation: plan, Status: "running", Config: imageConfig{Profiles: []imageProfile{profile}}}
	v := &imageService{root: t.TempDir(), jobs: []*imageJob{job}}
	v.persistImageJobStateLocked(job)
	require.NotNil(t, job.Request.Inpaint)
	require.NotEmpty(t, job.Generation.items)
	job.Status = "failed"
	before, err := json.Marshal(job)
	require.NoError(t, err)
	refs := imageJobReferences(job)
	v.persistImageJobStateLocked(job)
	require.Nil(t, job.Request.Inpaint)
	require.Nil(t, job.Request.Items)
	require.Nil(t, job.Generation.items)
	require.Nil(t, job.Config.Profiles)
	require.Equal(t, refs, imageJobReferences(job))
	after, err := json.Marshal(job)
	require.NoError(t, err)
	require.Equal(t, string(before), string(after))
}

func TestMediaQueueHistoryKeepsLateCompletion(t *testing.T) {
	now := time.Now().UTC()
	fresh := &imageJob{Kind: "video", ID: "late", Status: "completed", FinishedAt: &now}
	v := &imageService{root: t.TempDir(), jobs: []*imageJob{fresh}}
	for i := range 200 {
		t0 := now.Add(time.Duration(i-200) * time.Minute)
		v.jobs = append(v.jobs, &imageJob{Kind: "generate", ID: newImageID(), Status: "completed", FinishedAt: &t0})
	}
	oldest := v.jobs[1]
	require.NoError(t, v.persistJobsLocked())
	require.Len(t, v.jobs, 200)
	require.Same(t, fresh, v.jobs[0])
	require.NotContains(t, v.jobs, oldest)
}
