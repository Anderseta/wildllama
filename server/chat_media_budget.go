package server

import (
	"bytes"
	"context"
	"image"
	"io"
	"math"
	"strings"

	"github.com/ollama/ollama/api"
)

// Each candidate retains every instruction and a suffix of the conversation.
// Read the media headers once per request, even if several cut points are tried.
type chatMediaBudget struct {
	total         int64
	removedBefore []int64
}

func estimateChatMedia(ctx context.Context, m *Model, messages []api.Message, legacy bool) (chatMediaBudget, error) {
	var budget chatMediaBudget
	if m == nil || len(m.ProjectorPaths) == 0 {
		return budget, nil
	}
	var removable int64
	for i, message := range messages {
		if len(message.Images) > 0 && budget.removedBefore == nil {
			budget.removedBefore = make([]int64, len(messages))
		}
		if budget.removedBefore != nil {
			budget.removedBefore[i] = removable
		}
		for _, data := range message.Images {
			if err := ctx.Err(); err != nil {
				return chatMediaBudget{}, err
			}
			cost := 768 // Legacy templates without projector metadata.
			if !legacy || len(m.projectorMetadata) > 0 {
				config, _, err := image.DecodeConfig(io.LimitReader(bytes.NewReader(data), 128<<10))
				if err != nil {
					config = image.Config{}
				}
				cost = projectorImageTokens(m, config.Width, config.Height)
			}
			budget.total += int64(cost)
			if !promptInstruction(message.Role) {
				removable += int64(cost)
			}
		}
	}
	return budget, nil
}

func (budget chatMediaBudget) at(start int) int {
	if budget.removedBefore == nil {
		return 0
	}
	return int(min(budget.total-budget.removedBefore[start], int64(math.MaxInt)))
}

func projectorImageTokens(m *Model, width, height int) int {
	var metadata ggufMetadata
	for _, candidate := range m.projectorMetadata {
		if candidate.Valid("vision.image_size") || candidate.Valid("vision.patch_size") || candidate.Valid("projector_type") || candidate.Valid("vision.projector_type") {
			metadata = candidate
			break
		}
	}
	projector := strings.ToLower(metadata.String("projector_type"))
	if projector == "" {
		projector = strings.ToLower(metadata.String("vision.projector_type"))
	}
	patch := int(metadata.Int("vision.patch_size"))
	if patch <= 0 {
		patch = 14
	}
	merge := int(metadata.Int("vision.spatial_merge_size"))
	if merge <= 0 {
		merge = int(metadata.Int("vision.projector.scale_factor"))
	}
	if merge <= 0 {
		merge = 1
	}
	// Even the largest implicit merge (Gemma's 4) must leave room to
	// square the resulting step in int64. Ignore unusable geometry.
	if patch > math.MaxInt32/max(merge, 4) {
		patch, merge = 14, 1
	}
	const maxGrid = 2_097_152
	size := int(metadata.Int("vision.image_size"))
	ceil := func(value, divisor int) int { return 1 + (value-1)/divisor }
	grid := func(w, h, step int) int {
		if w <= 0 || h <= 0 || step <= 0 {
			return 4096
		}
		cols, rows := ceil(w, step), ceil(h, step)
		if cols > maxGrid/rows {
			return maxGrid
		}
		return cols * rows
	}
	switch {
	case strings.Contains(projector, "qwen") && strings.Contains(projector, "vl"), projector == "ling3vl":
		if merge == 1 {
			merge = 2
		}
		step := patch * merge
		area := int64(step) * int64(step)
		minimum, maximum := 8, 4096 // Native mtmd Qwen-VL defaults.
		if pixels := metadata.Int("vision.image_min_pixels"); pixels > 0 {
			minimum = int(min(1+(pixels-1)/area, maxGrid))
		}
		if pixels := metadata.Int("vision.image_max_pixels"); pixels > 0 {
			maximum = int(min(1+(pixels-1)/area, maxGrid))
		}
		return max(minimum, min(maximum, grid(width, height, step))) + 2
	case projector == "gemma3n", projector == "gemma3nv":
		return 256
	case projector == "gemma3":
		if merge == 1 {
			merge = 4
		}
		if size <= 0 {
			size = 896
		}
		return grid(size, size, patch*merge)
	case projector == "gemma4v", projector == "gemma4uv":
		if merge == 1 {
			merge = 3
		}
		return max(70, min(1120, grid(width, height, patch*merge))) + 2
	case strings.Contains(projector, "pixtral"):
		if patch == 14 {
			patch = 16
		}
		edge := int(metadata.Int("vision.preproc_image_size"))
		if edge <= 0 {
			edge = 1024
		}
		step := patch * merge
		if width <= 0 || height <= 0 {
			width, height, step = edge, edge, patch
		} else if longest := max(width, height); longest > edge {
			scale := func(dim int) int {
				return max(1, int(math.Ceil(float64(dim)*float64(edge)/float64(longest))))
			}
			width, height = scale(width), scale(height)
		}
		return grid(width, height, step) + min(ceil(height, step), maxGrid) + 2
	case size > 0:
		cost := grid(size, size, patch*merge)
		tiles := int(metadata.Int("vision.preproc_max_tiles"))
		if strings.Contains(projector, "internvl") && tiles == 0 {
			tiles = 12
		}
		if tiles > 1 {
			tiles = min(tiles, 256)
			if width > 0 && height > 0 {
				tiles = min(tiles, min(tiles, ceil(width, size))*min(tiles, ceil(height, size)))
			}
			cost *= tiles + 1 // Include the overview image.
		}
		return min(cost+32, maxGrid)
	default:
		// Unknown projectors get a dimension-aware conservative estimate, never
		// the old model-independent 768-token constant.
		return min(max(768, grid(width, height, patch)), 16384) + 32
	}
}
