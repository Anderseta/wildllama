package imagegen

import (
	"bytes"
	"image"
	"image/draw"
	"image/jpeg"
	"image/png"
	"os"
	"path/filepath"
	"testing"
)

// Color and alpha must remain identical, including when JPEG chroma rows
// start at an odd coordinate inside a strided reference.
func TestInpaintOpaqueReferenceCanvas(t *testing.T) {
	bounds := image.Rect(-3, -1, 116, 110)
	crop := image.Rect(1, 3, 89, 88)
	cases := []image.Image{}
	for _, ratio := range []image.YCbCrSubsampleRatio{image.YCbCrSubsampleRatio444, image.YCbCrSubsampleRatio422, image.YCbCrSubsampleRatio420, image.YCbCrSubsampleRatio440, image.YCbCrSubsampleRatio411, image.YCbCrSubsampleRatio410} {
		src := image.NewYCbCr(bounds, ratio)
		for i := range src.Y {
			src.Y[i] = byte(17*i + 3)
		}
		for i := range src.Cb {
			src.Cb[i] = byte(227*i + 155)
			src.Cr[i] = byte(57*i + 56)
		}
		cases = append(cases, src.SubImage(crop))
	}
	gray := image.NewGray(bounds)
	for i := range gray.Pix {
		gray.Pix[i] = byte(i)
	}
	cmyk := image.NewCMYK(bounds)
	for i := range cmyk.Pix {
		cmyk.Pix[i] = byte(9*i + 77)
	}
	cases = append(cases, gray.SubImage(crop), cmyk.SubImage(crop))
	for _, src := range cases {
		want := image.NewNRGBA(crop)
		draw.Draw(want, crop, src, crop.Min, draw.Src)
		got, ok := inpaintCanvas(src).(*image.NRGBA)
		if !ok || !bytes.Equal(got.Pix, want.Pix) {
			t.Fatalf("reference %T has changed straight-alpha pixels", src)
		}
	}
}

func BenchmarkOpaqueReferenceEdit(b *testing.B) {
	bounds := image.Rect(0, 0, 512, 384)
	src := image.NewYCbCr(bounds, image.YCbCrSubsampleRatio420)
	for i := range src.Y {
		src.Y[i] = byte(9*i + i/512)
	}
	for i := range src.Cb {
		src.Cb[i] = byte(i + 31)
		src.Cr[i] = byte(i/256 + 112)
	}
	dir := b.TempDir()
	ref := filepath.Join(dir, "ref.jpg")
	f, err := os.Create(ref)
	if err != nil {
		b.Fatal(err)
	}
	if err = jpeg.Encode(f, src, nil); err != nil {
		b.Fatal(err)
	}
	if err = f.Close(); err != nil {
		b.Fatal(err)
	}
	decoded, err := readInpaintImage(ref)
	if err != nil {
		b.Fatal(err)
	}
	b.Run("canvas", func(b *testing.B) {
		b.ReportAllocs()
		for b.Loop() {
			if inpaintCanvas(decoded).Bounds() != bounds {
				b.Fatal("invalid canvas")
			}
		}
	})
	b.Run("compose", func(b *testing.B) {
		edit := image.NewNRGBA(bounds)
		mask := image.NewGray(image.Rect(0, 0, 2, 1))
		mask.Pix[1] = 255
		out := filepath.Join(dir, "out.png")
		b.ReportAllocs()
		for b.Loop() {
			if _, err := composeInpaint(b.Context(), mask, ref, edit, out, image.Rectangle{}); err != nil {
				b.Fatal(err)
			}
		}
		want := image.NewNRGBA(bounds)
		draw.Draw(want, bounds, decoded, bounds.Min, draw.Src)
		right := image.Rect(bounds.Dx()/2, 0, bounds.Max.X, bounds.Max.Y)
		draw.Draw(want, right, edit, right.Min, draw.Src)
		var encoded bytes.Buffer
		if err := png.Encode(&encoded, want); err != nil {
			b.Fatal(err)
		}
		got, err := os.ReadFile(out)
		if err != nil || !bytes.Equal(got, encoded.Bytes()) {
			b.Fatal("published PNG differs from the reference composition", err)
		}
	})
}
