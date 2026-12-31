package imagegen

import (
	"context"
	"image"
	"image/color"
	"math"
)

// Match x/image/draw.BiLinear's tent filter, including its wider support
// when shrinking. Use the original transform's pixel centers even for a
// small selection at the far edge of the image.
type inpaintFilter struct {
	first   int
	weights []float64
	norm    float64
}

func inpaintSample(i, src, dst int, scratch []float64) inpaintFilter {
	scale := float64(src) / float64(dst)
	center := float64((float64(i)+0.5)*scale) - 0.5
	radius := max(1, scale)
	inverse := 1 / radius
	lo := max(0, int(math.Floor(center-radius)))
	hi := min(src, int(math.Ceil(center+radius)))
	f := inpaintFilter{weights: scratch[:0]}
	var sum float64
	for j := lo; j < hi; j++ {
		d := math.Abs((center - float64(j)) * inverse)
		if d >= 1 {
			continue
		}
		if len(f.weights) == 0 {
			f.first = j
		}
		weight := 1 - d
		f.weights = append(f.weights, weight)
		sum += weight
	}
	f.norm = 1 / sum
	return f
}

type inpaintPixel struct{ r, g, b, a float64 }

// Pix starts at the top-left pixel even for subimages with a nonzero origin.
// Read a row once instead of calling RGBA64At for each filter contribution.
type inpaintRaster struct {
	pix           []byte
	stride        int
	size          image.Point
	straightAlpha bool
}

func (src inpaintRaster) horizontalRow(row []inpaintPixel, y int, filters []inpaintFilter) {
	scan := src.pix[y*src.stride:][:src.size.X*4]
	for x, f := range filters {
		var p inpaintPixel
		for k, weight := range f.weights {
			at := (f.first + k) * 4
			c := scan[at : at+4]
			r, g, b, a := uint32(c[0]), uint32(c[1]), uint32(c[2]), uint32(c[3])*257
			if src.straightAlpha && a != 65535 {
				r, g, b = r*a/255, g*a/255, b*a/255
			} else {
				r, g, b = r*257, g*257, b*257
			}
			p.r += float64(float64(r) * weight)
			p.g += float64(float64(g) * weight)
			p.b += float64(float64(b) * weight)
			p.a += float64(float64(a) * weight)
		}
		row[x] = inpaintPixel{p.r * f.norm, p.g * f.norm, p.b * f.norm, p.a * f.norm}
	}
}

func inpaintChannel(v, norm float64) uint16 {
	return uint16(float64(65535*float64(v*norm)) + 0.5)
}

// The general scaler materializes 32 * crop.Width * src.Height bytes before
// clipping its output. Bound the intermediate to a few rows of a strip,
// independent of the full raster dimensions. Keep horizontal and vertical
// normalization separate to preserve the same rounding at half samples.
func scaleInpaintRegion(ctx context.Context, src inpaintRaster, crop, rect image.Rectangle) (image.Image, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	b := image.Rectangle{Max: src.size}
	dst := image.NewNRGBA(rect)
	if b.Empty() || rect.Empty() {
		return dst, nil
	}
	// Keep one filter footprint across adjacent output rows. For strong
	// reductions, shrink the strip instead of evicting a row before its
	// second use. Even a single output pixel cannot exceed this cache cap.
	const cachePixels = 4096 // 128 KiB of RGBA float64 samples
	rows := min(b.Dy(), cachePixels, 2*((b.Dy()+crop.Dy()-1)/crop.Dy()))
	width := min(512, rect.Dx(), cachePixels/rows)
	filters := make([]inpaintFilter, width)
	xWeights := make([]float64, width*(1+2*((b.Dx()+crop.Dx()-1)/crop.Dx())))
	var vertical inpaintFilter
	cache := make([]inpaintPixel, rows*width)
	cached := make([]int, rows)
	sum := make([]inpaintPixel, width)
	for left := rect.Min.X; left < rect.Max.X; left += width {
		n := min(width, rect.Max.X-left)
		scratch := xWeights
		for x := range n {
			f := inpaintSample(left+x-crop.Min.X, b.Dx(), crop.Dx(), scratch)
			f.norm /= 65535
			filters[x] = f
			scratch = scratch[len(f.weights):]
		}
		clear(cached)
		for y := rect.Min.Y; y < rect.Max.Y; y++ {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			vertical = inpaintSample(y-crop.Min.Y, b.Dy(), crop.Dy(), vertical.weights)
			clear(sum[:n])
			for k, weight := range vertical.weights {
				if k > 0 && k%32 == 0 {
					if err := ctx.Err(); err != nil {
						return nil, err
					}
				}
				sy := vertical.first + k
				slot := sy % rows
				row := cache[slot*width:][:n]
				if cached[slot] != sy+1 {
					src.horizontalRow(row, sy, filters[:n])
					cached[slot] = sy + 1
				}
				for i, p := range row {
					sum[i].r += float64(p.r * weight)
					sum[i].g += float64(p.g * weight)
					sum[i].b += float64(p.b * weight)
					sum[i].a += float64(p.a * weight)
				}
			}
			for i, p := range sum[:n] {
				dst.SetRGBA64(left+i, y, color.RGBA64{
					R: inpaintChannel(min(p.r, p.a), vertical.norm),
					G: inpaintChannel(min(p.g, p.a), vertical.norm),
					B: inpaintChannel(min(p.b, p.a), vertical.norm),
					A: inpaintChannel(p.a, vertical.norm),
				})
			}
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return dst, nil
}
