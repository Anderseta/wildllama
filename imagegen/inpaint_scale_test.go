package imagegen

import (
	"bytes"
	"context"
	"errors"
	"image"
	"image/draw"
	"math/rand/v2"
	"testing"

	xdraw "golang.org/x/image/draw"
)

func TestInpaintRegionMatchesBilinear(t *testing.T) {
	for _, size := range [][4]int{
		{1091, 113, 768, 96}, {773, 117, 1024, 320}, {97, 11, 129, 283},
		{7, 5, 1, 1}, {1, 3, 128, 10}, {3, 1, 1, 23}, {144, 120, 96, 80},
		{91, 37, 91, 37}, {423, 19, 456, 317}, {23, 1, 57, 511},
	} {
		crop := image.Rect(13, 19, 13+size[0], 19+size[1])
		b := image.Rect(-5, 4, -5+size[2], 4+size[3])
		rgb := image.NewRGBA(b.Inset(-3)).SubImage(b).(*image.RGBA)
		rgba := image.NewNRGBA(b.Inset(-3)).SubImage(b).(*image.NRGBA)
		for i := range rgb.Pix {
			rgba.Pix[i] = byte(i*31 + i/73)
			rgb.Pix[i] = rgba.Pix[i]
			if i%4 == 3 {
				rgb.Pix[i] = 255
			}
		}
		for _, edit := range []image.Image{rgb, rgba} {
			want := image.NewNRGBA(crop)
			xdraw.BiLinear.Scale(want, crop, edit, b, draw.Src, nil)
			corner := image.Rectangle{Min: crop.Max.Sub(image.Pt(19, 5)), Max: crop.Max}
			for _, rect := range []image.Rectangle{crop, corner.Intersect(crop)} {
				got, err := inpaintCropPixels(t.Context(), edit, crop, rect)
				if err != nil {
					t.Fatal(err)
				}
				for y := rect.Min.Y; y < rect.Max.Y; y++ {
					for x := rect.Min.X; x < rect.Max.X; x++ {
						if got.At(x, y) != want.At(x, y) {
							t.Fatalf("%T %v at %d,%d: got %v want %v", edit, size, x, y, got.At(x, y), want.At(x, y))
						}
					}
				}
			}
		}
	}
}

func TestInpaintRegionRandomAlpha(t *testing.T) {
	rng := rand.New(rand.NewPCG(73, 86))
	for i := range 700 {
		dst := image.Rect(0, 0, 1+rng.IntN(89), 1+rng.IntN(99)).Add(image.Pt(-5, 4))
		b := image.Rect(0, 0, 1+rng.IntN(74), 1+rng.IntN(112)).Add(image.Pt(6, -3))
		src := image.NewNRGBA(b)
		for j := range src.Pix {
			src.Pix[j] = byte(rng.Uint32())
		}
		want := image.NewNRGBA(dst)
		xdraw.BiLinear.Scale(want, dst, src, b, draw.Src, nil)
		got, err := inpaintCropPixels(t.Context(), src, dst, dst)
		if err != nil || !bytes.Equal(got.(*image.NRGBA).Pix, want.Pix) {
			t.Fatalf("case %d: %v to %v, err=%v", i, b, dst, err)
		}
	}
}

type cancelingInpaintContext struct {
	context.Context
	checks int
	cancel context.CancelFunc
}

func (c *cancelingInpaintContext) Err() error {
	c.checks++
	if c.checks == 3 {
		c.cancel()
	}
	return c.Context.Err()
}

func TestInpaintRegionCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	b := image.Rect(0, 0, 64, 64)
	edit := image.NewRGBA(b.Inset(8))
	if dst, err := inpaintCropPixels(&cancelingInpaintContext{Context: ctx, cancel: cancel}, edit, b, b); !errors.Is(err, context.Canceled) || dst != nil {
		t.Fatalf("canceled resize returned pixels=%v, err=%v", dst != nil, err)
	}
}

func TestInpaintSingleRowCancellation(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	b := image.Rect(0, 0, 64, 1)
	edit := image.NewRGBA(image.Rect(0, 0, 512, 512))
	if dst, err := inpaintCropPixels(&cancelingInpaintContext{Context: ctx, cancel: cancel}, edit, b, b); !errors.Is(err, context.Canceled) || dst != nil {
		t.Fatalf("canceled single row returned pixels=%v, err=%v", dst != nil, err)
	}
}
