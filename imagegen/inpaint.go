package imagegen

import (
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"math"
	"os"
	"path/filepath"

	xdraw "golang.org/x/image/draw"
)

// White selects editable pixels. Coordinates span the first reference's full raster.
type InpaintMask struct {
	AssetID string `json:"asset_id"`
	PNG     string `json:"png"`
	Crop    bool   `json:"crop,omitempty"`
}

func (m *InpaintMask) bitmap() (*image.Gray, error) {
	if m.AssetID == "" || len(m.PNG) > 700000 {
		return nil, errors.New("invalid inpaint reference or mask size")
	}
	data, err := base64.StdEncoding.DecodeString(m.PNG)
	if err != nil {
		return nil, err
	}
	cfg, err := png.DecodeConfig(bytes.NewReader(data))
	if err != nil || cfg.Width > 1024 || cfg.Height > 1024 {
		return nil, errors.New("invalid inpaint PNG dimensions")
	}
	img, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	var mask *image.Gray
	switch src := img.(type) {
	case *image.Gray:
		mask = src
	case *image.Paletted:
		// The decoder owns a tightly packed byte per index. Convert each
		// palette color once, including alpha, then reuse the index raster.
		var gray [256]byte
		for i, c := range src.Palette {
			gray[i] = color.GrayModel.Convert(c).(color.Gray).Y
		}
		for i, index := range src.Pix {
			src.Pix[i] = gray[index]
		}
		mask = &image.Gray{Pix: src.Pix, Stride: src.Stride, Rect: src.Rect}
	case *image.RGBA:
		mask = grayMaskFromPNG(src.Bounds(), src.Pix, false)
	case *image.NRGBA:
		mask = grayMaskFromPNG(src.Bounds(), src.Pix, true)
	default:
		mask = image.NewGray(img.Bounds())
		draw.Draw(mask, mask.Bounds(), img, img.Bounds().Min, draw.Src)
	}
	selected := false
	for i, v := range mask.Pix {
		if v >= 128 {
			mask.Pix[i] = 255
			selected = true
		} else {
			mask.Pix[i] = 0
		}
	}
	if !selected {
		return nil, errors.New("marque uma área na imagem antes de gerar")
	}
	return mask, nil
}

// The PNG decoder supplies tightly packed RGB(A) rasters. Match
// image.Gray.SetRGBA64, including its rounding and premultiplied samples,
// without calling two image interfaces for every mask pixel.
func grayMaskFromPNG(bounds image.Rectangle, pixels []byte, straight bool) *image.Gray {
	mask := image.NewGray(bounds)
	for i := range mask.Pix {
		p := pixels[i*4:][:4]
		r, g, b := uint32(p[0])*257, uint32(p[1])*257, uint32(p[2])*257
		if straight && p[3] != 255 {
			a := uint32(p[3])
			r, g, b = r*a/255, g*a/255, b*a/255
		}
		mask.Pix[i] = byte((19595*r + 38470*g + 7471*b + 1<<15) >> 24)
	}
	return mask
}

func (m *InpaintMask) Validate() error { _, err := m.bitmap(); return err }
func selectedMaskBounds(mask *image.Gray) image.Rectangle {
	var selected image.Rectangle
	for y := 0; y < mask.Rect.Dy(); y++ {
		row := mask.Pix[y*mask.Stride : y*mask.Stride+mask.Rect.Dx()]
		if x := bytes.IndexByte(row, 255); x >= 0 {
			selected = selected.Union(image.Rect(x, y, bytes.LastIndexByte(row, 255)+1, y+1))
		}
	}
	return selected
}

// nextMaskSpan returns the next selected run, or an empty span at row end.
func nextMaskSpan(row []byte, start int) (int, int) {
	offset := bytes.IndexByte(row[start:], 255)
	if offset < 0 {
		return len(row), len(row)
	}
	start += offset
	if gap := bytes.IndexByte(row[start:], 0); gap >= 0 {
		return start, start + gap
	}
	return start, len(row)
}

func maskRasterRect(cells image.Rectangle, mask, original image.Point) image.Rectangle {
	return image.Rect(maskEdge(cells.Min.X, mask.X, original.X), maskEdge(cells.Min.Y, mask.Y, original.Y),
		maskEdge(cells.Max.X, mask.X, original.X), maskEdge(cells.Max.Y, mask.Y, original.Y))
}

func planInpaintCrop(mask *image.Gray, original, canvas image.Point) (image.Rectangle, image.Point) {
	selection := maskRasterRect(selectedMaskBounds(mask), mask.Rect.Size(), original)
	if selection.Empty() {
		return image.Rectangle{}, canvas
	}
	axis := func(lo, hi, size int) (int, int) {
		span := hi - lo
		length := min(size, max(512, span+2*max(64, span/4)))
		start := max(0, min(size-length, lo-(length-span)/2))
		return start, start + length
	}
	x0, x1 := axis(selection.Min.X, selection.Max.X, original.X)
	y0, y1 := axis(selection.Min.Y, selection.Max.Y, original.Y)
	crop := image.Rect(x0, y0, x1, y1)
	if crop.Size() == original {
		return image.Rectangle{}, canvas
	}
	scale := min(1.0, float64(canvas.X)/float64(crop.Dx()), float64(canvas.Y)/float64(crop.Dy()))
	align := func(n, limit int) int { return min(limit, max(64, 32*int(math.Round(float64(n)*scale/32)))) }
	return crop, image.Pt(align(crop.Dx(), canvas.X), align(crop.Dy(), canvas.Y))
}

// Sample the same pixel centers as NearestNeighbor directly in the gray raster.
// A repeated source row only needs to be sampled once.
func scaleInpaintMask(mask *image.Gray, w, h int) *image.Gray {
	mw, mh := mask.Rect.Dx(), mask.Rect.Dy()
	if mw == w && mh == h {
		return mask
	}
	dst := image.NewGray(image.Rect(0, 0, w, h))
	columns := make([]int, w)
	for x := range columns {
		columns[x] = (2*x + 1) * mw / (2 * w)
	}
	previous := -1
	for y := range h {
		sy := (2*y + 1) * mh / (2 * h)
		row := dst.Pix[y*w:][:w]
		if sy == previous {
			copy(row, dst.Pix[(y-1)*w:y*w])
			continue
		}
		src := mask.Pix[sy*mask.Stride:][:mw]
		for x, sx := range columns {
			row[x] = src[sx]
		}
		previous = sy
	}
	return dst
}

func writeInpaintMask(mask *image.Gray, dir string, w, h int, crop image.Rectangle, original image.Point) error {
	var scaled *image.Gray
	if crop.Empty() {
		scaled = scaleInpaintMask(mask, w, h)
		// A thin stroke can fall between every nearest-neighbor sample.
		// Only when the work mask vanished, project its marked cells using
		// the same coverage rule as a crop. Keep the final mask unchanged.
		if (mask.Rect.Dx() > w || mask.Rect.Dy() > h) && bytes.Count(scaled.Pix, []byte{0}) == len(scaled.Pix) {
			original = mask.Rect.Size()
			crop = image.Rectangle{Max: original}
		}
	}
	if !crop.Empty() {
		scaled = image.NewGray(image.Rect(0, 0, w, h))
		// Cover even a one-pixel mark when reducing the work canvas. Final
		// compositing still uses the original mask at original resolution.
		for y := 0; y < mask.Rect.Dy(); y++ {
			row := mask.Pix[y*mask.Stride : y*mask.Stride+mask.Rect.Dx()]
			for x, end := nextMaskSpan(row, 0); x < end; x, end = nextMaskSpan(row, end) {
				r := maskRasterRect(image.Rect(x, y, end, y+1), mask.Rect.Size(), original).Intersect(crop)
				if !r.Empty() {
					r = r.Sub(crop.Min)
					xBasis, yBasis := int64(crop.Dx()), int64(crop.Dy())
					rect := image.Rect(int(int64(r.Min.X)*int64(w)/xBasis), int(int64(r.Min.Y)*int64(h)/yBasis),
						int((int64(r.Max.X)*int64(w)+xBasis-1)/xBasis), int((int64(r.Max.Y)*int64(h)+yBasis-1)/yBasis))
					// The crop intersection bounds every projected row. Write
					// the binary selection without converting white per pixel.
					for y := rect.Min.Y; y < rect.Max.Y; y++ {
						row := scaled.Pix[y*scaled.Stride+rect.Min.X : y*scaled.Stride+rect.Max.X]
						for i := range row {
							row[i] = 255
						}
					}
				}
			}
		}
	}
	f, err := os.Create(filepath.Join(dir, "mask.png"))
	if err != nil {
		return err
	}
	return errors.Join(png.Encode(f, scaled), f.Close())
}
func readInpaintImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	return img, err
}

// maskEdge returns the first output pixel whose center maps to this mask
// column (or row). A half-pixel tie belongs to the following mask cell.
func maskEdge(cell, cells, pixels int) int {
	return int((2*int64(cell)*int64(pixels) + int64(cells) - 1) / (2 * int64(cells)))
}

func composeInpaint(ctx context.Context, mask *image.Gray, reference string, edited image.Image, output string, crop image.Rectangle) (image.Point, error) {
	var zero image.Point
	original, err := readInpaintImage(reference)
	if err != nil {
		return zero, err
	}
	b := original.Bounds()
	if err = CheckDiskSpace(ctx, output, int64(b.Dx())*int64(b.Dy())*8+(1<<20)); err != nil {
		return zero, err
	}
	// Start with the original raster to preserve transparency and 16-bit samples
	// exactly outside the mask. Resize only the generated pixels.
	dst := inpaintCanvas(original)
	if err := overlayInpaintRegion(ctx, dst, edited, mask, crop); err != nil {
		return zero, err
	}
	tmp, err := os.CreateTemp(filepath.Dir(output), ".inpaint-*.png")
	if err != nil {
		return zero, err
	}
	defer os.Remove(tmp.Name())
	if err = errors.Join(png.Encode(tmp, dst), tmp.Close()); err != nil {
		return zero, err
	}
	if err = ctx.Err(); err != nil {
		return zero, err
	}
	if err = os.Rename(tmp.Name(), output); err != nil {
		return zero, err
	}
	return b.Size(), nil
}

// The decoded reference is owned by this edit. In opaque RGB(A) data,
// premultiplied and straight channel bytes are identical, including at 16 bits.
func inpaintCanvas(original image.Image) draw.Image {
	b := original.Bounds()
	switch src := original.(type) {
	case *image.NRGBA:
		return src
	case *image.NRGBA64:
		return src
	case *image.YCbCr, *image.Gray, *image.CMYK:
		// These reference formats are opaque. Draw straight into the canvas
		// through an RGBA view to use the standard library's row converters.
		dst := image.NewNRGBA(b)
		draw.Draw(&image.RGBA{Pix: dst.Pix, Stride: dst.Stride, Rect: b}, b, src, b.Min, draw.Src)
		return dst
	case *image.RGBA:
		if src.Opaque() {
			return &image.NRGBA{Pix: src.Pix, Stride: src.Stride, Rect: b}
		}
	case *image.RGBA64:
		if src.Opaque() {
			return &image.NRGBA64{Pix: src.Pix, Stride: src.Stride, Rect: b}
		}
	}
	var dst draw.Image
	if original.ColorModel() == color.Gray16Model || original.ColorModel() == color.RGBA64Model {
		dst = image.NewNRGBA64(b)
	} else {
		dst = image.NewNRGBA(b)
	}
	draw.Draw(dst, b, original, b.Min, draw.Src)
	return dst
}

// Keep the full bilinear coordinate transform. The canvas and the runner's
// decoded edit are independently owned, so resizing can write into the canvas.
func overlayInpaint(ctx context.Context, dst draw.Image, edited image.Image, mask *image.Gray) error {
	return overlayInpaintRegion(ctx, dst, edited, mask, image.Rectangle{})
}

func overlayInpaintRegion(ctx context.Context, dst draw.Image, edited image.Image, mask *image.Gray, crop image.Rectangle) error {
	b := dst.Bounds()
	mw, mh := mask.Bounds().Dx(), mask.Bounds().Dy()
	region := image.Rectangle{}
	if !crop.Empty() || edited.Bounds() != b {
		region = selectedMaskBounds(mask)
		if err := ctx.Err(); err != nil {
			return err
		}
		rect := image.Rect(maskEdge(region.Min.X, mw, b.Dx()), maskEdge(region.Min.Y, mh, b.Dy()), maskEdge(region.Max.X, mw, b.Dx()), maskEdge(region.Max.Y, mh, b.Dy())).Add(b.Min)
		if rect.Empty() {
			return nil
		}
		if crop.Empty() {
			crop = b
		}
		if !rect.In(crop) || !crop.In(b) {
			return errors.New("inpaint crop no longer matches the reference")
		}
		if canvas, ok := dst.(*image.NRGBA); ok && edited.Bounds().Size() != crop.Size() {
			if src, ok := inpaintSource(edited); ok {
				return scaleInpaintRegion(ctx, src, crop, rect, canvas, mask)
			}
		}
		var err error
		edited, err = inpaintCropPixels(ctx, edited, crop, rect)
		if err != nil {
			return err
		}
	} else {
		region = image.Rect(0, 0, mw, mh)
	}
	// An unscaled RGB edit decodes as RGBA. Only check the marked
	// spans for opacity, so a tiny selection never scans the full image.
	// Opaque RGBA and NRGBA have identical bytes and can use draw's row copy.
	var view *image.NRGBA
	if _, ok := dst.(*image.NRGBA); ok {
		if src, ok := edited.(*image.RGBA); ok {
			view = &image.NRGBA{Pix: src.Pix, Stride: src.Stride, Rect: src.Rect}
		}
	}
	for y := region.Min.Y; y < region.Max.Y; y++ {
		if err := ctx.Err(); err != nil {
			return err
		}
		y0, y1 := maskEdge(y, mh, b.Dy()), maskEdge(y+1, mh, b.Dy())
		if y0 == y1 {
			continue
		}
		row := mask.Pix[y*mask.Stride : y*mask.Stride+region.Max.X]
		for x, end := nextMaskSpan(row, region.Min.X); x < end; x, end = nextMaskSpan(row, end) {
			rect := image.Rect(maskEdge(x, mw, b.Dx()), y0, maskEdge(end, mw, b.Dx()), y1).Add(b.Min)
			src := edited
			if view != nil && !rect.Empty() {
				span := image.NRGBA{Pix: view.Pix[view.PixOffset(rect.Min.X, rect.Min.Y):], Stride: view.Stride, Rect: rect}
				if span.Opaque() {
					src = view
				}
			}
			draw.Draw(dst, rect, src, rect.Min, draw.Src)
		}
	}
	return ctx.Err()
}

func inpaintCropPixels(ctx context.Context, edited image.Image, crop, rect image.Rectangle) (image.Image, error) {
	src := edited.Bounds()
	if src.Size() == crop.Size() {
		// An unscaled, opaque edit needs only a translated view. Check
		// opacity within the selection bounds because bilinear conversion
		// can change RGB values for translucent or fully clear pixels.
		var view image.NRGBA
		switch img := edited.(type) {
		case *image.RGBA:
			view = image.NRGBA{Pix: img.Pix, Stride: img.Stride, Rect: crop}
		case *image.NRGBA:
			view = *img
			view.Rect = crop
		}
		if view.Pix != nil {
			selection := view.SubImage(rect).(*image.NRGBA)
			if selection.Opaque() {
				return selection, nil
			}
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	scaled := image.NewNRGBA(rect)
	if raster, ok := inpaintSource(edited); ok {
		if err := scaleInpaintRegion(ctx, raster, crop, rect, scaled, nil); err != nil {
			return nil, err
		}
		return scaled, nil
	}
	dx0, dx1, sx0, sx1 := inpaintScaleAxis(crop.Dx(), src.Dx(), rect.Min.X-crop.Min.X, rect.Max.X-crop.Min.X)
	dy0, dy1, sy0, sy1 := inpaintScaleAxis(crop.Dy(), src.Dy(), rect.Min.Y-crop.Min.Y, rect.Max.Y-crop.Min.Y)
	dr := image.Rect(dx0, dy0, dx1, dy1).Add(crop.Min)
	sr := image.Rect(sx0, sy0, sx1, sy1).Add(src.Min)
	xdraw.BiLinear.Scale(scaled, dr, edited, sr, draw.Src, nil)
	return scaled, nil
}

// Clip to whole periods of the original pixel ratio, with one period of
// padding on either side for bilinear support (including downsampling).
// Preserve the origin for non-binary ratios: translating those sample
// centers could round differently in the interpolator.
func inpaintScaleAxis(dst, src, first, end int) (int, int, int, int) {
	groups, rem := dst, src
	for rem != 0 {
		groups, rem = rem, groups%rem
	}
	destStep, srcStep := dst/groups, src/groups
	low := 0
	if destStep&(destStep-1) == 0 {
		low = max(0, first/destStep-1)
	}
	high := min(groups, (end+destStep-1)/destStep+1)
	return low * destStep, high * destStep, low * srcStep, high * srcStep
}
