package imagegen

import (
	"bytes"
	"encoding/base64"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"os"
	"path/filepath"
	"testing"
)

func BenchmarkIndexedInpaintMask(b *testing.B) {
	src := image.NewPaletted(image.Rect(0, 0, 1024, 768), color.Palette{
		color.Black, color.White, color.NRGBA{255, 255, 255, 127}, color.NRGBA{255, 255, 255, 128},
	})
	for i := range src.Pix {
		src.Pix[i] = byte(i/47+i/src.Stride) & 3
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, src); err != nil {
		b.Fatal(err)
	}
	mask := InpaintMask{AssetID: "fixture", PNG: base64.StdEncoding.EncodeToString(buf.Bytes())}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := mask.bitmap(); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkCroppedInpaintMask(b *testing.B) {
	mask := image.NewGray(image.Rect(0, 0, 512, 384))
	draw.Draw(mask, image.Rect(144, 96, 368, 288), image.White, image.Point{}, draw.Src)
	original := image.Pt(4096, 3072)
	crop, work := planInpaintCrop(mask, original, image.Pt(1024, 768))
	dir := b.TempDir()
	b.ReportAllocs()
	for b.Loop() {
		if err := writeInpaintMask(mask, dir, work.X, work.Y, crop, original); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkInpaintColorMask(b *testing.B) {
	for _, name := range []string{"RGB", "RGBA"} {
		b.Run(name, func(b *testing.B) {
			img := image.NewNRGBA(image.Rect(0, 0, 1024, 768))
			if name == "RGB" {
				draw.Draw(img, img.Bounds(), image.Black, image.Point{}, draw.Src)
			}
			draw.Draw(img, image.Rect(127, 193, 749, 507), image.White, image.Point{}, draw.Src)
			var buf bytes.Buffer
			if err := png.Encode(&buf, img); err != nil {
				b.Fatal(err)
			}
			mask := InpaintMask{AssetID: "fixture", PNG: base64.StdEncoding.EncodeToString(buf.Bytes())}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := mask.bitmap(); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkInpaintSameSizeOverlay(b *testing.B) {
	dst := image.NewNRGBA(image.Rect(0, 0, 1024, 768))
	edit := image.NewRGBA(dst.Bounds())
	draw.Draw(edit, edit.Bounds(), image.White, image.Point{}, draw.Src)
	for _, side := range []int{32, 512} {
		mask := image.NewGray(dst.Bounds())
		draw.Draw(mask, image.Rect(127, 123, 127+side, 123+side), image.White, image.Point{}, draw.Src)
		b.Run(image.Pt(side, side).String(), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if err := overlayInpaint(b.Context(), dst, edit, mask); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// A small selection gets a native-resolution crop with extra context.
func BenchmarkInpaintNativeCrop(b *testing.B) {
	dst := image.NewNRGBA(image.Rect(0, 0, 1024, 768))
	mask := image.NewGray(dst.Bounds())
	draw.Draw(mask, image.Rect(251, 197, 507, 453), image.White, image.Point{}, draw.Src)
	crop, canvas := planInpaintCrop(mask, dst.Rect.Size(), dst.Rect.Size())
	if crop.Empty() || crop.Size() != canvas {
		b.Fatal("expected an unscaled crop")
	}
	edit := image.NewRGBA(image.Rectangle{Max: canvas})
	draw.Draw(edit, edit.Bounds(), image.White, image.Point{}, draw.Src)
	b.ReportAllocs()
	for b.Loop() {
		if err := overlayInpaintRegion(b.Context(), dst, edit, mask, crop); err != nil {
			b.Fatal(err)
		}
	}
}

// Include encoding and writing the same mask file consumed by the runner.
func BenchmarkWriteInpaintMask(b *testing.B) {
	mask := image.NewGray(image.Rect(0, 0, 192, 128))
	for y := range mask.Rect.Dy() {
		for x := range mask.Rect.Dx() {
			if (x-96)*(x-96)+(y-64)*(y-64) < 42*42 {
				mask.SetGray(x, y, color.Gray{Y: 255})
			}
		}
	}
	for _, tc := range []struct {
		name string
		size image.Point
	}{
		{"identical", mask.Rect.Size()}, {"upscale", image.Pt(512, 384)}, {"downscale", image.Pt(96, 64)},
	} {
		b.Run(tc.name, func(b *testing.B) {
			dir := b.TempDir()
			b.ReportAllocs()
			for b.Loop() {
				if err := writeInpaintMask(mask, dir, tc.size.X, tc.size.Y, image.Rectangle{}, image.Point{}); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// Measure the edit's lossless host-side finalization, including PNG validation
// and publication, with both full-size and localized resized edits.
func BenchmarkFinalizeInpaint(b *testing.B) {
	for _, c := range []struct {
		name               string
		w, h, editW, editH int
	}{
		{"same-size", 1024, 1024, 1024, 1024}, {"localized-resize", 1536, 1024, 1024, 768},
	} {
		b.Run(c.name, func(b *testing.B) {
			dir := b.TempDir()
			source, generated, out := filepath.Join(dir, "source.png"), filepath.Join(dir, "generated.png"), filepath.Join(dir, "out.png")
			for _, item := range []struct {
				path string
				w, h int
			}{{source, c.w, c.h}, {generated, c.editW, c.editH}} {
				img := image.NewNRGBA(image.Rect(0, 0, item.w, item.h))
				for y := 0; y < item.h; y++ {
					for x := 0; x < item.w; x++ {
						img.SetNRGBA(x, y, color.NRGBA{uint8(x + y), uint8(2*y + x), uint8(x * y), 255})
					}
				}
				f, err := os.Create(item.path)
				if err != nil {
					b.Fatal(err)
				}
				if err := png.Encode(f, img); err != nil {
					b.Fatal(err)
				}
				if err := f.Close(); err != nil {
					b.Fatal(err)
				}
			}
			raw := image.NewGray(image.Rect(0, 0, 512, 512))
			draw.Draw(raw, image.Rect(83, 111, 130, 197), image.White, image.Point{}, draw.Src)
			var buf bytes.Buffer
			if err := png.Encode(&buf, raw); err != nil {
				b.Fatal(err)
			}
			mask := InpaintMask{AssetID: "fixture", PNG: base64.StdEncoding.EncodeToString(buf.Bytes())}
			b.ReportAllocs()
			for b.Loop() {
				decoded, err := readOutputPNG(generated, c.editW, c.editH, true)
				if err != nil {
					b.Fatal(err)
				}
				bitmap, err := mask.bitmap()
				if err != nil {
					b.Fatal(err)
				}
				if _, err := composeInpaint(b.Context(), bitmap, source, decoded, out, image.Rectangle{}); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// A non-integer scale at a far corner previously expanded the horizontal
// scratch image to the full width, even for a small localized selection.
func BenchmarkInpaintRegion(b *testing.B) {
	bounds := image.Rect(0, 0, 769, 513)
	edit := image.NewRGBA(image.Rect(0, 0, 512, 384))
	draw.Draw(edit, edit.Bounds(), image.White, image.Point{}, draw.Src)
	for _, tc := range []struct {
		name string
		rect image.Rectangle
	}{
		{"corner", image.Rect(705, 449, 769, 513)},
		{"full", bounds},
	} {
		b.Run(tc.name, func(b *testing.B) {
			dst := image.NewNRGBA(bounds)
			mask := image.NewGray(bounds)
			draw.Draw(mask, tc.rect, image.White, image.Point{}, draw.Src)
			b.ReportAllocs()
			for b.Loop() {
				if err := overlayInpaint(b.Context(), dst, edit, mask); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkInpaintDownscale(b *testing.B) {
	src := image.NewNRGBA(image.Rect(0, 0, 1280, 960))
	for i := range src.Pix {
		src.Pix[i] = byte(i*31 + i/73)
	}
	for _, w := range []int{639, 151} {
		b.Run(fmt.Sprint(w), func(b *testing.B) {
			rect := image.Rect(0, 0, w, w*3/4)
			dst := image.NewNRGBA(rect)
			mask := image.NewGray(rect)
			draw.Draw(mask, rect, image.White, image.Point{}, draw.Src)
			b.ReportAllocs()
			for b.Loop() {
				if err := overlayInpaint(b.Context(), dst, src, mask); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// A few separated brush strokes can span almost the entire original raster.
// Compare with a solid selection at exactly the same scale and bounds.
func BenchmarkInpaintResizedMask(b *testing.B) {
	edit := image.NewRGBA(image.Rect(0, 0, 768, 512))
	for i := range edit.Pix {
		edit.Pix[i] = byte(i*31 + i/73)
		if i%4 == 3 {
			edit.Pix[i] = 255
		}
	}
	for _, name := range []string{"separated", "diagonal", "solid"} {
		b.Run(name, func(b *testing.B) {
			dst := image.NewNRGBA(image.Rect(0, 0, 1537, 1025))
			mask := image.NewGray(image.Rect(0, 0, 768, 512))
			switch name {
			case "separated":
				draw.Draw(mask, image.Rect(0, 0, 32, 32), image.White, image.Point{}, draw.Src)
				draw.Draw(mask, image.Rect(736, 480, 768, 512), image.White, image.Point{}, draw.Src)
			case "diagonal":
				for y := range mask.Rect.Dy() {
					x := y * 3 / 2
					draw.Draw(mask, image.Rect(x-10, y, x+11, y+1), image.White, image.Point{}, draw.Src)
				}
			case "solid":
				draw.Draw(mask, mask.Rect, image.White, image.Point{}, draw.Src)
			}
			b.ReportAllocs()
			for b.Loop() {
				if err := overlayInpaint(b.Context(), dst, edit, mask); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
