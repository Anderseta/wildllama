package server

import (
	"database/sql"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/ollama/ollama/imagegen"
)

type imageGenerationSummary struct {
	items              []imagegen.SeriesPrompt
	UserPrompt         string                    `json:"user_prompt"`
	UserNegativePrompt string                    `json:"user_negative_prompt"`
	Prompt             string                    `json:"prompt"`
	NegativePrompt     string                    `json:"negative_prompt"`
	ProfileID          string                    `json:"profile_id"`
	Profile            imageProfile              `json:"profile"`
	ReferenceAssetIDs  []string                  `json:"reference_asset_ids"`
	ReferenceFocus     []imagegen.ReferenceFocus `json:"reference_focus,omitempty"`
	Count              int                       `json:"count"`
}

func imageBatchCount(request imageJobRequest) (int, error) {
	count := request.Count
	if request.Items != nil {
		if len(request.Items) == 0 || count != 0 && count != len(request.Items) {
			return 0, errors.New("image count must match the number of prompt items")
		}
		count = len(request.Items)
	}
	if count == 0 {
		count = 1
	}
	if count < 1 || count > imagegen.MaxImageSeries {
		return 0, errors.New("image batch count must be between 1 and 1000")
	}
	return count, nil
}

func imageBatchSeed(request imageJobRequest, profile imageProfile, count int) (int64, error) {
	seed := int64(-1)
	if request.Seed != nil {
		seed = *request.Seed
	} else if profile.Seed != nil {
		seed = *profile.Seed
	}
	if seed < -1 {
		return 0, errors.New("image seed must be -1 or nonnegative")
	}
	const maxSeed = int64(1<<63 - 1)
	last := count - 1
	for last >= 0 && request.Items != nil && request.Items[last].Seed != nil {
		last--
	}
	if seed >= 0 && int64(last) > maxSeed-seed {
		return 0, errors.New("image batch seed would exceed the supported integer range")
	}
	return seed, nil
}

func imageOutputSeed(request imageJobRequest, seed int64, offset int) int64 {
	if request.Items != nil && request.Items[offset].Seed != nil {
		return *request.Items[offset].Seed
	}
	if seed >= 0 {
		return seed + int64(offset)
	}
	return seed
}

func imageGenerationFor(request imageJobRequest, profile imageProfile) (*imageGenerationSummary, error) {
	return planImageGeneration(request, profile, true)
}

// Admission checks every item but keeps the compact request in the queue.
// Only the active runner needs a full copy of the common prompt per output.
func planImageGeneration(request imageJobRequest, profile imageProfile, expand bool) (*imageGenerationSummary, error) {
	count, err := imageBatchCount(request)
	if err != nil {
		return nil, err
	}
	if _, err = imageBatchSeed(request, profile, count); err != nil {
		return nil, err
	}
	// All items share the same references and mask. Decode the PNG once,
	// not once per prompt. The resulting canvas policy also applies to every item.
	refs := append([]string{}, request.ReferenceImages...)
	if request.InputAssetID != "" {
		refs = append(refs, request.InputAssetID)
	}
	if len(refs) > 4 {
		return nil, errors.New("at most four reference images are supported per job")
	}
	if err := imagegen.ValidateReferenceFocus(profile.ModelID, len(refs), request.ReferenceFocus, request.Inpaint != nil); err != nil {
		return nil, err
	}
	if request.Inpaint != nil {
		if err := request.Inpaint.Validate(); err != nil {
			return nil, err
		}
		if len(refs) == 0 || refs[0] != request.Inpaint.AssetID {
			return nil, errors.New("inpaint requires the selected first reference")
		}
		profile.PreserveReferenceSize = true
	}
	profile = cloneImageProfile(profile)
	if len(request.Items) > 0 {
		var first *imageGenerationSummary
		var items []imagegen.SeriesPrompt
		if expand {
			items = make([]imagegen.SeriesPrompt, 0, count)
		}
		prompt, negative := strings.TrimSpace(request.Prompt), strings.TrimSpace(request.NegativePrompt)
		for index, item := range request.Items {
			if strings.TrimSpace(item.Prompt) == "" || item.Steps != nil && (*item.Steps < 1 || *item.Steps > 100) {
				return nil, fmt.Errorf("image %d: provide a prompt and 1–100 steps", index+1)
			}
			one := request
			one.Prompt = strings.TrimSpace(prompt + "\n" + item.Prompt)
			one.NegativePrompt = strings.TrimSpace(negative + "\n" + item.NegativePrompt)
			if item.Steps != nil {
				one.Steps = *item.Steps
			}
			if item.CFGScale != nil {
				one.CFGScale = item.CFGScale
			}
			if item.Seed != nil && *item.Seed < -1 {
				return nil, fmt.Errorf("image %d: image seed must be -1 or nonnegative", index+1)
			}
			g, err := imageGenerationItem(one, profile, refs, 1)
			if err != nil {
				return nil, fmt.Errorf("image %d: %w", index+1, err)
			}
			if first == nil {
				first = g
			}
			if expand {
				items = append(items, imagegen.SeriesPrompt{Prompt: g.Prompt, NegativePrompt: g.NegativePrompt, Steps: g.Profile.Steps, CFGScale: g.Profile.CFGScale})
			}
		}
		first.Count, first.items = count, items
		return first, nil
	}
	return imageGenerationItem(request, profile, refs, count)
}

func imageGenerationItem(request imageJobRequest, profile imageProfile, refs []string, count int) (*imageGenerationSummary, error) {
	var err error
	preferReference := profile.PreserveReferenceSize && len(refs) > 0
	if request.Width != 0 && !preferReference {
		profile.Width = request.Width
	}
	if request.Height != 0 && !preferReference {
		profile.Height = request.Height
	}
	if request.Steps != 0 {
		profile.Steps = request.Steps
	}
	if request.CFGScale != nil {
		profile.CFGScale = *request.CFGScale
	}
	if request.Sampler != "" {
		profile.Sampler = request.Sampler
	}
	profile.Profile = profile.Profile.WithLoRASampling()
	if err := imagegen.ValidateProfile(profile.Profile); err != nil {
		return nil, err
	}
	negativePrompt := strings.TrimSpace(strings.TrimSpace(profile.NegativePrompt) + "\n" + request.NegativePrompt)
	if profile.ModelID == imagegen.OmniFP8RecipeID && profile.CFGScale > 1 && negativePrompt == "" {
		// Match the author's empty negative conditioning for the Omni preset.
		negativePrompt = " "
	}
	prompt := strings.TrimSpace(strings.TrimSpace(profile.PromptPrefix) + "\n" + request.Prompt)
	if profile.ModelID == imagegen.OmniFP8RecipeID && len(refs) > 1 {
		prompt, err = imagegen.OmniPrompt(prompt, len(refs))
		if err != nil {
			return nil, err
		}
	}
	// Validate the final strings before probing the runner or admitting a job.
	// The profile prefix alone can take an otherwise valid prompt over the limit.
	if err = imagegen.ValidateImagePrompts(prompt, negativePrompt); err != nil {
		return nil, err
	}
	return &imageGenerationSummary{UserPrompt: request.Prompt, UserNegativePrompt: request.NegativePrompt,
		Prompt: prompt, NegativePrompt: negativePrompt, ReferenceFocus: request.ReferenceFocus,
		ProfileID: profile.ID, Profile: profile, ReferenceAssetIDs: refs, Count: count}, nil
}

// Resolve the registered original before admission/unloading and again before
// execution. The stored generation profile records the actual native canvas,
// while the saved profile and idempotent request retain their original values.
func (v *imageService) resolveImageGenerationDimensions(generation *imageGenerationSummary) error {
	if !generation.Profile.PreserveReferenceSize || len(generation.ReferenceAssetIDs) == 0 {
		return nil
	}
	v.mu.Lock()
	asset, ok := v.liveImageAssetLocked(generation.ReferenceAssetIDs[0])
	v.mu.Unlock()
	if !ok {
		return errors.New("reference image is not a registered image asset")
	}
	file, err := openImageAsset(asset)
	if err != nil {
		return err
	}
	file.Close()
	profile, err := imagegen.ResolveProfileDimensions(generation.Profile.Profile, imagegen.Request{
		ReferenceImages: []string{filepath.Join(asset.OutputRoot, asset.relativePath())},
	})
	if err != nil {
		return err
	}
	generation.Profile.Profile = profile.WithLoRASampling()
	return nil
}

func (v *imageService) setImageBatchProgress(job *imageJob, index, count int) {
	v.mu.Lock()
	defer v.mu.Unlock()
	if job.Progress.BatchIndex != index {
		job.Progress.SamplingCurrent, job.Progress.SamplingTotal = 0, 0
	}
	job.Progress.BatchIndex = index
	job.Progress.BatchCount = count
}

func (v *imageService) registerImageResult(catalog *sql.DB, job *imageJob, result imagegen.Result, filename string, seed int64, index, count int) error {
	expected := filepath.Join(job.Config.OutputDir, job.ID, filename)
	if filepath.Clean(result.Path) != filepath.Clean(expected) {
		return errors.New("image runner returned an unexpected output path")
	}
	if result.Seed != seed {
		return errors.New("image runner returned an unexpected output seed")
	}
	asset := imageAssetRecord{imageAsset: imageAsset{AssetID: job.ID + "/" + filename, RequestID: job.RequestID, SessionID: job.SessionID, JobID: job.ID, Filename: filename, MIMEType: "image/png", Path: expected,
		DesktopLaunchMS: job.Request.DesktopLaunchMS,
		Width:           result.Width, Height: result.Height, Seed: result.Seed, DurationSeconds: result.DurationSeconds, GeneratedAtMS: time.Now().UnixMilli(), BatchIndex: index, BatchCount: count, ParentAssetID: job.ParentAssetID}, OutputRoot: job.Config.OutputDir}
	if job.Generation != nil {
		asset.ReferenceAssetIDs = append([]string(nil), job.Generation.ReferenceAssetIDs...)
		asset.Generation = imageMetadataFor(job.Generation)
		if len(job.Generation.items) > 0 {
			item := job.Generation.items[index-1]
			asset.Generation.Prompt, asset.Generation.NegativePrompt = item.Prompt, item.NegativePrompt
			asset.Generation.Steps, asset.Generation.CFGScale = item.Steps, item.CFGScale
			asset.Sampling = &imageOutputSampling{Steps: item.Steps, CFGScale: item.CFGScale}
		}
	}
	file, info, err := openImageAssetFile(asset)
	if err != nil {
		return err
	}
	asset.ContentSHA256, err = imageContentSHA256(file, info)
	file.Close()
	if err != nil {
		return err
	}
	asset.Bytes, asset.ModifiedNS = info.Size(), info.ModTime().UnixNano()
	v.mu.Lock()
	defer v.mu.Unlock()
	v.assets[asset.AssetID] = asset
	if err = v.commitImageAssetsLocked(catalog, map[string]imageAssetRecord{asset.AssetID: asset}, nil, false); err != nil {
		delete(v.assets, asset.AssetID)
		return err
	}
	job.Results = append(job.Results, asset.imageAsset)
	// The native runner can publish a recovered PNG without reporting the
	// corresponding sampling event. The durable output is a progress floor.
	if job.Progress.BatchIndex < index {
		job.Progress.BatchIndex = index
		job.Progress.SamplingCurrent, job.Progress.SamplingTotal = 0, 0
	}
	job.Progress.BatchCount = count
	if job.Result == nil {
		first := asset.imageAsset
		job.Result = &first
	}
	// The catalog above already committed this output. Save just the mutable
	// telemetry between the first and last images. Rewriting every result
	// and every historical job here makes long series quadratic on disk.
	if index > 1 && index < count {
		checkpoint := imageJob{ID: job.ID, Status: "running", Result: &asset.imageAsset,
			Progress: job.Progress, Timings: job.Timings, Memory: job.Memory,
			ComputeBackend: job.ComputeBackend, RAMOffload: job.RAMOffload}
		if err := writeImageJSON(filepath.Join(v.root, "job-state", job.ID+".json"), &checkpoint); err == nil {
			return nil
		}
		// If the small checkpoint is unavailable, try the full snapshot.
	}
	// A history error never rolls back the registered asset.
	if err = v.persistJobsLocked(); err != nil {
		return fmt.Errorf("image saved but job history could not be persisted: %w", err)
	}
	if index == count && count > 2 {
		_ = os.Remove(filepath.Join(v.root, "job-state", job.ID+".json"))
	}
	return nil
}
