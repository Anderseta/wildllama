package server

import (
	"bytes"
	"context"
	"image"
	"io"
	"math"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/llm"
)

// Each candidate retains every instruction and a suffix of the conversation.
// Read the media headers once per request, even if several cut points are tried.
type chatMediaBudget struct {
	total         int64
	removedBefore []int64
}

func estimateChatMedia(ctx context.Context, m *Model, messages []api.Message, legacy bool, opts *api.Options) (chatMediaBudget, error) {
	var budget chatMediaBudget
	if m == nil || len(m.ProjectorPaths) == 0 && m.inlineProjector() == "" {
		return budget, nil
	}
	var geometry projectorGeometry
	var previous []byte
	var previousCost int
	var removable int64
	for i, message := range messages {
		if len(message.Images) > 0 && budget.removedBefore == nil {
			budget.removedBefore = make([]int64, len(messages))
			geometry.fixed = 768 // Legacy templates without projector metadata.
			if !legacy || len(m.projectorMetadata) > 0 || len(m.ProjectorPaths) == 0 {
				minimum := llm.QwenVisionMinTokens(m.metadata.String("general.architecture"), opts)
				geometry = prepareProjectorGeometry(m, minimum)
			}
		}
		if budget.removedBefore != nil {
			budget.removedBefore[i] = removable
		}
		for _, data := range message.Images {
			if err := ctx.Err(); err != nil {
				return chatMediaBudget{}, err
			}
			cost := geometry.fixed
			if geometry.dynamic != nil {
				if len(previous) > 0 && bytes.HasPrefix(data, previous) {
					cost = previousCost
				} else {
					header := imageBudgetHeader{data: data[:min(len(data), 128<<10)]}
					config, _, err := image.DecodeConfig(&header)
					if err != nil {
						config = image.Config{}
					}
					cost = geometry.dynamic(config.Width, config.Height)
					// Keep just the last successful short header for this request.
					// Include all probes, and never reuse a result that saw EOF.
					if err == nil && header.need <= min(len(header.data), 4096) {
						previous, previousCost = header.data[:header.need], cost
					}
				}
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

// imageBudgetHeader lets image.DecodeConfig sniff directly from the bounded
// input slice and records the furthest byte requested by a probe or decoder.
type imageBudgetHeader struct {
	data      []byte
	pos, need int
}

func (r *imageBudgetHeader) Peek(n int) ([]byte, error) {
	r.need = max(r.need, r.pos+n)
	if n > len(r.data)-r.pos {
		return r.data[r.pos:], io.EOF
	}
	return r.data[r.pos : r.pos+n], nil
}

func (r *imageBudgetHeader) Read(p []byte) (int, error) {
	r.need = max(r.need, r.pos+len(p))
	if r.pos == len(r.data) {
		return 0, io.EOF
	}
	n := copy(p, r.data[r.pos:])
	r.pos += n
	return n, nil
}

type projectorGeometry struct {
	fixed   int
	dynamic func(width, height int) int
}

func projectorImageTokens(m *Model, width, height, minTokens int) int {
	g := prepareProjectorGeometry(m, minTokens)
	if g.dynamic == nil {
		return g.fixed
	}
	return g.dynamic(width, height)
}

func prepareProjectorGeometry(m *Model, minTokens int) projectorGeometry {
	metadata := m.activeProjector()
	projector := strings.ToLower(metadata.String("projector_type"))
	if projector == "" {
		projector = strings.ToLower(metadata.String("vision.projector_type"))
	}
	if embedded := m.inlineProjector(); embedded != "" {
		metadata, projector = m.metadata, embedded
	}
	patch := int(metadata.Int("vision.patch_size"))
	if patch <= 0 {
		patch = 14
	}
	merge := int(metadata.Int("vision.spatial_merge_size"))
	if merge <= 0 && projector == "pixtral" {
		merge = int(metadata.Int("spatial_merge_size"))
	}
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
		minPixels, maxPixels := metadata.Int("vision.image_min_pixels"), metadata.Int("vision.image_max_pixels")
		if area > math.MaxInt32/4096 {
			return projectorGeometry{fixed: 4098}
		}
		if minTokens > 0 {
			minPixels = int64(minTokens) * area
		} else if minPixels <= 0 {
			minPixels = 8 * area
		}
		// A malformed maximum below the minimum must not shrink a
		// fallback budget below the guaranteed visual prefix.
		if maxPixels <= 0 || maxPixels < minPixels {
			maxPixels = max(4096*area, minPixels)
		}
		return projectorGeometry{dynamic: func(width, height int) int {
			return qwenImageGrid(width, height, step, minPixels, maxPixels) + 2
		}}
	case projector == "gemma3n", projector == "gemma3nv":
		return projectorGeometry{fixed: 256}
	case projector == "gemma3":
		if merge == 1 {
			merge = 4
		}
		if size <= 0 {
			size = 896
		}
		return projectorGeometry{fixed: grid(size, size, patch*merge)}
	case projector == "gemma4v", projector == "gemma4uv":
		if merge == 1 {
			merge = 3
		}
		return projectorGeometry{dynamic: func(width, height int) int {
			return max(70, min(1120, grid(width, height, patch*merge))) + 2
		}}
	case strings.Contains(projector, "pixtral"):
		if patch == 14 {
			patch = 16
		}
		edge := int(metadata.Int("vision.preproc_image_size"))
		if edge <= 0 {
			edge = 1024
		}
		return projectorGeometry{dynamic: func(width, height int) int {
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
		}}
	case size > 0:
		cost := grid(size, size, patch*merge)
		tiles := int(metadata.Int("vision.preproc_max_tiles"))
		if strings.Contains(projector, "internvl") && tiles == 0 {
			tiles = 12
		}
		if tiles > 1 {
			tiles = min(tiles, 256)
			return projectorGeometry{dynamic: func(width, height int) int {
				n := tiles
				if width > 0 && height > 0 {
					n = min(tiles, min(tiles, ceil(width, size))*min(tiles, ceil(height, size)))
				}
				return min(cost*(n+1)+32, maxGrid) // Include the overview image.
			}}
		}
		return projectorGeometry{fixed: min(cost+32, maxGrid)}
	default:
		// Unknown projectors get a dimension-aware conservative estimate, never
		// the old model-independent 768-token constant.
		return projectorGeometry{dynamic: func(width, height int) int {
			return min(max(768, grid(width, height, patch)), 16384) + 32
		}}
	}
}

// Match mtmd's dynamic-size processor. It rounds both dimensions to the
// nearest merged patch (ties to even), then resizes the original aspect
// ratio if the rounded area falls outside the pixel bounds. Rounding each
// axis after scaling can yield more than minTokens for panoramic images.
func qwenImageGrid(width, height, step int, minPixels, maxPixels int64) int {
	const limit = 2_097_152
	if width <= 0 || height <= 0 || step <= 0 {
		return 4096
	}
	w, h, f := float32(width), float32(height), float32(step)
	x, y := math.Max(1, math.RoundToEven(float64(w/f))), math.Max(1, math.RoundToEven(float64(h/f)))
	area := x * y * float64(step) * float64(step)
	switch {
	case maxPixels > 0 && area > float64(maxPixels):
		ratio := float32(math.Sqrt(float64(h * w / float32(maxPixels))))
		x, y = math.Max(1, math.Floor(float64(w/ratio/f))), math.Max(1, math.Floor(float64(h/ratio/f)))
	case minPixels > 0 && area < float64(minPixels):
		ratio := float32(math.Sqrt(float64(float32(minPixels) / (h * w))))
		x, y = math.Ceil(float64(w*ratio/f)), math.Ceil(float64(h*ratio/f))
	}
	return int(min(x*y, limit))
}
