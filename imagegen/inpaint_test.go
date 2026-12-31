package imagegen

import (
	"bytes"
	"context"
	"encoding/base64"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	xdraw "golang.org/x/image/draw"
)

func TestCroppedInpaintCoordinates(t *testing.T) {
	original := image.Pt(1801, 1057)
	canvas := image.Pt(1024, 768)
	mask := image.NewGray(image.Rect(0, 0, 127, 99))
	selected := image.Rect(119, 89, 127, 98)
	draw.Draw(mask, selected, image.White, image.Point{}, draw.Src)
	mask.SetGray(121, 92, color.Gray{}) // A hole inside the selected bounds.
	crop, work := planInpaintCrop(mask, original, canvas)
	if crop.Max != original || crop.Size() != image.Pt(512, 512) || work != crop.Size() {
		t.Fatalf("unexpected crop %v and work canvas %v", crop, work)
	}
	dir := t.TempDir()
	if err := writeInpaintMask(mask, dir, work.X, work.Y, crop, original); err != nil {
		t.Fatal(err)
	}
	mapped, err := readInpaintImage(filepath.Join(dir, "mask.png"))
	if err != nil {
		t.Fatal(err)
	}
	b := image.Rectangle{Max: original}
	dst := image.NewNRGBA64(b)
	old := color.NRGBA64{R: 0x1234, G: 0x5678, B: 0x1357, A: 0x789a}
	for y := 0; y < original.Y; y++ {
		for x := 0; x < original.X; x++ {
			dst.SetNRGBA64(x, y, old)
		}
	}
	edit := image.NewNRGBA(image.Rectangle{Max: work})
	for y := 0; y < work.Y; y++ {
		for x := 0; x < work.X; x++ {
			edit.SetNRGBA(x, y, color.NRGBA{R: uint8(x), G: uint8(y), A: 255})
		}
	}
	if err := overlayInpaintRegion(t.Context(), dst, edit, mask, crop); err != nil {
		t.Fatal(err)
	}
	for y := 0; y < original.Y; y++ {
		for x := 0; x < original.X; x++ {
			mx, my := (2*x+1)*mask.Rect.Dx()/(2*original.X), (2*y+1)*mask.Rect.Dy()/(2*original.Y)
			inside := mask.GrayAt(mx, my).Y != 0
			want := old
			local := image.Pt(x, y).Sub(crop.Min)
			if inside {
				want = color.NRGBA64Model.Convert(edit.At(local.X, local.Y)).(color.NRGBA64)
			}
			if got := dst.NRGBA64At(x, y); got != want {
				t.Fatalf("pixel %d,%d = %v, want %v", x, y, got, want)
			}
			if image.Pt(x, y).In(crop) {
				v, _, _, _ := mapped.At(local.X, local.Y).RGBA()
				if (v != 0) != inside {
					t.Fatalf("work mask differs at %d,%d", x, y)
				}
			}
		}
	}
	draw.Draw(mask, mask.Bounds(), image.White, image.Point{}, draw.Src)
	if r, c := planInpaintCrop(mask, original, canvas); !r.Empty() || c != canvas {
		t.Fatalf("full mask changed canvas: %v %v", r, c)
	}
}

func TestInpaintReducedCropWithTwoReferences(t *testing.T) {
	original, canvas := image.Pt(1399, 997), image.Pt(384, 288)
	mask := image.NewGray(image.Rect(0, 0, 71, 63))
	draw.Draw(mask, image.Rect(25, 7, 48, 29), image.White, image.Point{}, draw.Src)
	mask.SetGray(4, 8, color.Gray{Y: 255})
	crop, work := planInpaintCrop(mask, original, canvas)
	if crop.Empty() || work.X >= crop.Dx() || work.X > canvas.X || work.Y > canvas.Y {
		t.Fatalf("unexpected crop %v, work %v", crop, work)
	}
	refs := []string{"first.png", "second.png"}
	request := Request{Inpaint: &InpaintMask{Crop: true}, ReferenceImages: refs, crop: crop}
	args := buildArguments(Profile{Width: work.X, Height: work.Y}, request, "job", "result.png", 1)
	value := func(name string) string {
		i := slices.Index(args, name)
		if i < 0 || i+1 >= len(args) {
			t.Fatalf("missing %s", name)
		}
		return args[i+1]
	}
	if value("--init-img") != refs[0] || value("--inpaint-crop") == "" || !strings.Contains(strings.Join(args, " "), "-r first.png -r second.png") {
		t.Fatal("runner lost crop or reference order", args)
	}
	edit := image.NewRGBA(image.Rectangle{Max: work})
	for y := 0; y < work.Y; y++ {
		for x := 0; x < work.X; x++ {
			edit.SetRGBA(x, y, color.RGBA{R: uint8(x), G: uint8(y), A: 255})
		}
	}
	dst := image.NewNRGBA(image.Rectangle{Max: original})
	if err := overlayInpaintRegion(t.Context(), dst, edit, mask, crop); err != nil {
		t.Fatal(err)
	}
	expected := image.NewNRGBA(crop)
	xdraw.BiLinear.Scale(expected, crop, edit, edit.Bounds(), draw.Src, nil)
	for y := 0; y < original.Y; y++ {
		for x := 0; x < original.X; x++ {
			mx, my := (2*x+1)*mask.Rect.Dx()/(2*original.X), (2*y+1)*mask.Rect.Dy()/(2*original.Y)
			want := color.NRGBA{}
			if mask.GrayAt(mx, my).Y != 0 {
				want = expected.NRGBAAt(x, y)
			}
			if got := dst.NRGBAAt(x, y); got != want {
				t.Fatalf("pixel %d,%d = %v, want %v", x, y, got, want)
			}
		}
	}
}

func encodedInpaintPNG(t *testing.T, img image.Image) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return buf.Bytes()
}

func TestIndexedInpaintMask(t *testing.T) {
	palette := make(color.Palette, 256)
	for i := range palette {
		palette[i] = color.NRGBA{byte(i * 3), byte(i * 5), byte(i * 7), byte(i)}
	}
	palette[0], palette[1] = color.NRGBA{255, 255, 255, 127}, color.NRGBA{255, 255, 255, 128}
	for _, count := range []int{2, 4, 16, 256} {
		src := image.NewPaletted(image.Rect(0, 0, 37, 11), palette[:count])
		for i := range src.Pix {
			src.Pix[i] = byte(i % count)
		}
		want := image.NewGray(src.Bounds())
		draw.Draw(want, want.Bounds(), src, image.Point{}, draw.Src)
		for i, y := range want.Pix {
			want.Pix[i] = (y >> 7) * 255
		}
		mask := InpaintMask{AssetID: "fixture", PNG: base64.StdEncoding.EncodeToString(encodedInpaintPNG(t, src))}
		got, err := mask.bitmap()
		if err != nil || !bytes.Equal(got.Pix, want.Pix) {
			t.Fatalf("palette of %d colors changed threshold or alpha: %v", count, err)
		}
	}
	empty := image.NewPaletted(image.Rect(0, 0, 17, 3), palette[:2])
	mask := InpaintMask{AssetID: "empty", PNG: base64.StdEncoding.EncodeToString(encodedInpaintPNG(t, empty))}
	if err := mask.Validate(); err == nil {
		t.Fatal("accepted empty indexed mask")
	}
}

func TestReducedInpaintCropCoverage(t *testing.T) {
	mask := image.NewGray(image.Rect(0, 0, 23, 19))
	original := image.Pt(271, 205)
	crop := image.Rect(17, 29, 256, 193)
	work := image.Pt(96, 64)
	want := image.NewGray(image.Rectangle{Max: work})
	for y := range mask.Rect.Dy() {
		for x := range mask.Rect.Dx() {
			if (x+3*y)%7 > 2 {
				continue
			}
			mask.SetGray(x, y, color.Gray{255})
			r := maskRasterRect(image.Rect(x, y, x+1, y+1), mask.Rect.Size(), original).Intersect(crop)
			if r.Empty() {
				continue
			}
			r = r.Sub(crop.Min)
			area := image.Rect(r.Min.X*work.X/crop.Dx(), r.Min.Y*work.Y/crop.Dy(),
				(r.Max.X*work.X+crop.Dx()-1)/crop.Dx(), (r.Max.Y*work.Y+crop.Dy()-1)/crop.Dy())
			draw.Draw(want, area, image.White, image.Point{}, draw.Src)
		}
	}
	dir := t.TempDir()
	if err := writeInpaintMask(mask, dir, work.X, work.Y, crop, original); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(filepath.Join(dir, "mask.png"))
	if err != nil || !bytes.Equal(got, encodedInpaintPNG(t, want)) {
		t.Fatalf("cropped mask differs from per-cell coverage: %v", err)
	}
}

func TestInpaintColorMaskMatchesGray(t *testing.T) {
	for _, transparent := range []bool{false, true} {
		src := image.NewNRGBA(image.Rect(0, 0, 256, 256))
		for y := range 256 {
			for x := range 256 {
				alpha := byte(255)
				if transparent {
					alpha = byte(y)
				}
				src.SetNRGBA(x, y, color.NRGBA{R: byte(x), G: byte(x + 3*y), B: byte(x ^ y), A: alpha})
			}
		}
		want := image.NewGray(src.Bounds())
		draw.Draw(want, want.Bounds(), src, image.Point{}, draw.Src)
		for i, v := range want.Pix {
			if v < 128 {
				want.Pix[i] = 0
			} else {
				want.Pix[i] = 255
			}
		}
		mask := InpaintMask{AssetID: "source", PNG: base64.StdEncoding.EncodeToString(encodedInpaintPNG(t, src))}
		got, err := mask.bitmap()
		if err != nil || !bytes.Equal(got.Pix, want.Pix) {
			t.Fatalf("color threshold mismatch (transparent=%v): %v", transparent, err)
		}
	}
}

func TestInpaintSameSizeRGBASpans(t *testing.T) {
	b := image.Rect(3, 5, 34, 22)
	src := image.NewRGBA(b.Inset(-2)).SubImage(b).(*image.RGBA)
	draw.Draw(src, b, image.NewUniform(color.RGBA{R: 201, G: 69, B: 199, A: 255}), image.Point{}, draw.Src)
	src.SetRGBA(17, 9, color.RGBA{R: 71, G: 32, B: 21, A: 97})
	mask := image.NewGray(image.Rect(0, 0, 11, 4))
	for _, area := range []image.Rectangle{image.Rect(0, 0, 2, 4), image.Rect(4, 0, 11, 4)} {
		draw.Draw(mask, area, image.White, image.Point{}, draw.Src)
	}
	want := image.NewNRGBA(b)
	got := image.NewNRGBA(b)
	for y := range b.Dy() {
		for x := range b.Dx() {
			if mask.GrayAt((2*x+1)*11/(2*b.Dx()), (2*y+1)*4/(2*b.Dy())).Y == 255 {
				p := b.Min.Add(image.Pt(x, y))
				want.SetRGBA64(p.X, p.Y, src.RGBA64At(p.X, p.Y))
			}
		}
	}
	if err := overlayInpaint(t.Context(), got, src, mask); err != nil || !bytes.Equal(got.Pix, want.Pix) {
		t.Fatalf("same-size masked copy differs from RGBA conversion: %v", err)
	}
}

func TestUncroppedInpaintReductionPreservesTinySelection(t *testing.T) {
	// Neither mark is a nearest-neighbor sample on the reduced work canvas.
	mask := image.NewGray(image.Rect(0, 0, 128, 128))
	mask.SetGray(0, 0, color.Gray{Y: 255})
	mask.SetGray(126, 126, color.Gray{Y: 255})
	dir := t.TempDir()
	if err := writeInpaintMask(mask, dir, 64, 64, image.Rectangle{}, image.Point{}); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(filepath.Join(dir, "mask.png"))
	if err != nil {
		t.Fatal(err)
	}
	work := image.NewGray(image.Rect(0, 0, 64, 64))
	work.SetGray(0, 0, color.Gray{Y: 255})
	work.SetGray(63, 63, color.Gray{Y: 255})
	if !bytes.Equal(got, encodedInpaintPNG(t, work)) {
		t.Fatal("the reduced work mask lost selected cells or exposed unselected cells")
	}
}

func TestUncroppedInpaintMaskPNG(t *testing.T) {
	// The subimage has a nonzero origin and a stride larger than its width.
	raw := image.NewGray(image.Rect(0, 0, 24, 18))
	for i := range raw.Pix {
		raw.Pix[i] = byte(i*29 + i/7)
	}
	mask := raw.SubImage(image.Rect(4, 3, 20, 15)).(*image.Gray)
	dir := t.TempDir()
	for _, size := range []image.Point{{16, 12}, {16, 7}, {23, 12}, {41, 29}, {8, 6}, {1, 1}, {9, 25}} {
		want := image.NewGray(image.Rectangle{Max: size})
		xdraw.NearestNeighbor.Scale(want, want.Bounds(), mask, mask.Bounds(), draw.Src, nil)
		if err := writeInpaintMask(mask, dir, size.X, size.Y, image.Rectangle{}, image.Point{}); err != nil {
			t.Fatal(err)
		}
		got, err := os.ReadFile(filepath.Join(dir, "mask.png"))
		if err != nil || !bytes.Equal(got, encodedInpaintPNG(t, want)) {
			t.Fatalf("mask at %v differs from nearest-neighbor PNG: %v", size, err)
		}
	}
}
func TestInpaintProtectedPixels(t *testing.T) {
	dir := t.TempDir()
	original := image.NewNRGBA64(image.Rect(0, 0, 9, 7))
	for y := 0; y < 7; y++ {
		for x := 0; x < 9; x++ {
			original.SetNRGBA64(x, y, color.NRGBA64{R: uint16(500 + x), G: 65500, B: 313, A: uint16(y * 9100)})
		}
	}
	edit := image.NewRGBA(image.Rect(0, 0, 3, 3))
	draw.Draw(edit, edit.Bounds(), image.NewUniform(color.White), image.Point{}, draw.Src)
	source := filepath.Join(dir, "original.png")
	raw := filepath.Join(dir, "edited.png")
	output := filepath.Join(dir, "out.png")
	for path, img := range map[string]image.Image{source: original, raw: edit} {
		if err := os.WriteFile(path, encodedInpaintPNG(t, img), 0600); err != nil {
			t.Fatal(err)
		}
	}
	m := image.NewGray(image.Rect(0, 0, 3, 1))
	mask := InpaintMask{AssetID: "source", PNG: base64.StdEncoding.EncodeToString(encodedInpaintPNG(t, m))}
	if err := mask.Validate(); err == nil {
		t.Fatal("empty mask accepted")
	}
	m.SetGray(1, 0, color.Gray{255})
	mask.PNG = base64.StdEncoding.EncodeToString(encodedInpaintPNG(t, m))
	bitmap, err := mask.bitmap()
	if err != nil {
		t.Fatal(err)
	}
	rendered, err := readInpaintImage(raw)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := composeInpaint(context.Background(), bitmap, source, rendered, output, image.Rectangle{}); err != nil {
		t.Fatal(err)
	}
	actual, err := readInpaintImage(output)
	if err != nil {
		t.Fatal(err)
	}
	if actual.Bounds() != original.Bounds() {
		t.Fatal("wrong output size")
	}
	for y := 0; y < 7; y++ {
		for x := 0; x < 9; x++ {
			want := original.NRGBA64At(x, y)
			if x >= 3 && x < 6 {
				want = color.NRGBA64{65535, 65535, 65535, 65535}
			}
			if actual.At(x, y) != want {
				t.Fatalf("pixel (%d,%d): %v want %v", x, y, actual.At(x, y), want)
			}
		}
	}
}

func TestOverlayInpaintMatchesFullCanvas(t *testing.T) {
	for _, sizes := range [][6]int{{21, 15, 9, 7, 13, 6}, {13, 6, 17, 9, 13, 6}, {3, 4, 17, 15, 2, 2}, {8, 7, 1, 1, 15, 13}, {18, 11, 6, 7, 31, 4}} {
		w, h, mw, mh, sw, sh := sizes[0], sizes[1], sizes[2], sizes[3], sizes[4], sizes[5]
		b := image.Rect(3, 5, w+3, h+5)
		mask := image.NewGray(image.Rect(0, 0, mw, mh))
		for y := 0; y < mh; y++ {
			for x := 0; x < mw; x++ {
				if (x*3+y)%5 < 2 {
					mask.SetGray(x, y, color.Gray{255})
				}
			}
		}
		edited := image.NewNRGBA(image.Rect(0, 0, sw, sh))
		for y := 0; y < sh; y++ {
			for x := 0; x < sw; x++ {
				edited.SetNRGBA(x, y, color.NRGBA{uint8(17 * x), uint8(13 * y), 191, uint8(137 + x + y)})
			}
		}
		original := image.NewNRGBA64(b)
		draw.Draw(original, b, image.NewUniform(color.NRGBA64{R: 18023, G: 601, B: 299, A: 34987}), image.Point{}, draw.Src)
		want := image.NewNRGBA64(b)
		copy(want.Pix, original.Pix)
		full := image.NewNRGBA(b)
		xdraw.BiLinear.Scale(full, b, edited, edited.Bounds(), draw.Src, nil)
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				if mask.GrayAt((2*x+1)*mw/(2*w), (2*y+1)*mh/(2*h)).Y == 255 {
					p := b.Min.Add(image.Pt(x, y))
					draw.Draw(want, image.Rectangle{Min: p, Max: p.Add(image.Pt(1, 1))}, full, p, draw.Src)
				}
			}
		}
		if err := overlayInpaint(t.Context(), original, edited, mask); err != nil || !bytes.Equal(want.Pix, original.Pix) {
			t.Fatalf("pixel mismatch for %v: %v", sizes, err)
		}
	}
}

func TestInpaintNativeCropMatchesBilinear(t *testing.T) {
	crop := image.Rect(101, 73, 174, 152)
	area := crop.Inset(5)
	bounds := crop.Sub(image.Pt(90, 60))
	mask := image.NewGray(image.Rectangle{Max: crop.Size()})
	draw.Draw(mask, area.Sub(crop.Min), image.White, image.Point{}, draw.Src)
	// Nonzero source origin, padded stride, and transparency outside the
	// selection must not shift pixels or change the compositing rules.
	for _, edit := range []draw.Image{
		image.NewRGBA(bounds.Inset(-3)).SubImage(bounds).(*image.RGBA),
		image.NewNRGBA(bounds.Inset(-3)).SubImage(bounds).(*image.NRGBA),
	} {
		for _, alpha := range []uint8{255, 137, 0} {
			for y := area.Min.Y; y < area.Max.Y; y++ {
				for x := area.Min.X; x < area.Max.X; x++ {
					p := image.Pt(x, y).Sub(crop.Min).Add(bounds.Min)
					edit.Set(p.X, p.Y, color.NRGBA{uint8(x + y), uint8(x * y), uint8(x), alpha})
				}
			}
			want := image.NewNRGBA(crop)
			xdraw.BiLinear.Scale(want, crop, edit, bounds, draw.Src, nil)
			got := image.NewNRGBA(crop)
			if err := overlayInpaintRegion(t.Context(), got, edit, mask, crop); err != nil {
				t.Fatal(err)
			}
			if !bytes.Equal(got.Pix, want.Pix) {
				t.Fatalf("native crop differs for %T at alpha %d", edit, alpha)
			}
		}
	}
}

func TestClippedInpaintScalePreservesSamples(t *testing.T) {
	for _, size := range [][4]int{
		{161, 113, 161, 113}, {192, 120, 128, 80}, {128, 80, 192, 120},
		{121, 117, 65, 63}, {192, 160, 16, 32}, {48, 80, 192, 240},
	} {
		dstBounds := image.Rect(11, 13, size[0]+27, size[1]+29)
		crop := dstBounds.Inset(8)
		edited := image.NewNRGBA(image.Rect(5, 9, 5+size[2], 9+size[3]))
		for i := range edited.Pix {
			edited.Pix[i] = byte(i*17 + i/127)
		}
		full := image.NewNRGBA(crop)
		xdraw.BiLinear.Scale(full, crop, edited, edited.Bounds(), draw.Src, nil)
		for _, fraction := range []int{0, 1, 2, 3, 4} {
			start := image.Pt((crop.Dx()-4)*fraction/4, (crop.Dy()-6)*fraction/4)
			area := image.Rect(0, 0, 4, 6).Add(start).Add(crop.Min)
			original := image.NewNRGBA(dstBounds)
			draw.Draw(original, dstBounds, image.White, image.Point{}, draw.Src)
			want := image.NewNRGBA(dstBounds)
			copy(want.Pix, original.Pix)
			draw.Draw(want, area, full, area.Min, draw.Src)
			mask := image.NewGray(image.Rectangle{Max: dstBounds.Size()})
			draw.Draw(mask, area.Sub(dstBounds.Min), image.White, image.Point{}, draw.Src)
			if err := overlayInpaintRegion(t.Context(), original, edited, mask, crop); err != nil || !bytes.Equal(want.Pix, original.Pix) {
				t.Fatalf("transform %v at %v: pixel mismatch (%v)", size, area, err)
			}
		}
	}
}

func TestInpaintCanvasOpaqueAndPremultiplied(t *testing.T) {
	b := image.Rect(3, 5, 53, 37)
	for _, src := range []draw.Image{image.NewRGBA(b), image.NewRGBA64(b)} {
		for _, alpha := range []uint16{0xffff, 0x9b21} {
			draw.Draw(src, b, image.NewUniform(color.NRGBA64{R: 0x1234, G: 0xc05a, B: 0x8812, A: alpha}), image.Point{}, draw.Src)
			var old draw.Image = image.NewNRGBA(b)
			if _, ok := src.(*image.RGBA64); ok {
				old = image.NewNRGBA64(b)
			}
			draw.Draw(old, b, src, b.Min, draw.Src)
			got := inpaintCanvas(src)
			if got.ColorModel() != old.ColorModel() || got.At(3, 5) != old.At(3, 5) {
				t.Fatalf("%T alpha %x: got %v want %v", src, alpha, got.At(3, 5), old.At(3, 5))
			}
		}
	}
}

func TestInpaintEnginePublishesOnlyCompleteEdit(t *testing.T) {
	for _, mode := range []string{"generate", "truncated-output", "late-failure"} {
		t.Run(mode, func(t *testing.T) {
			dir := t.TempDir()
			p := testProfile(t, dir)
			p.VisionEncoder = p.DiffusionModel
			original := image.NewNRGBA(image.Rect(0, 0, 96, 80))
			draw.Draw(original, original.Bounds(), image.White, image.Point{}, draw.Src)
			reference := filepath.Join(dir, "source.png")
			putModel(t, reference, encodedInpaintPNG(t, original))
			rawMask := image.NewGray(image.Rect(0, 0, 2, 1))
			rawMask.SetGray(1, 0, color.Gray{255})
			mask := InpaintMask{AssetID: "source", PNG: base64.StdEncoding.EncodeToString(encodedInpaintPNG(t, rawMask))}
			exe, err := os.Executable()
			if err != nil {
				t.Fatal(err)
			}
			outDir := filepath.Join(dir, "outputs")
			engine, err := NewEngine(Config{RunnerPath: exe, WorkDir: filepath.Join(dir, "work"), ModelsDir: filepath.Join(dir, "models"), OutputDir: outDir})
			if err != nil {
				t.Fatal(err)
			}
			defer engine.Close()
			t.Setenv("WILDIMAGE_FAKE_CHILD", mode)
			output := filepath.Join(outDir, "final.png")
			result, err := engine.Run(t.Context(), p, Request{Prompt: "literal --prompt ; &", Seed: 17, OutputPath: output, Inpaint: &mask, ReferenceImages: []string{reference}}, nil)
			if mode != "generate" {
				if err == nil || result.Path != "" {
					t.Fatalf("published failed edit: %#v %v", result, err)
				}
				if _, err := os.Stat(output); !os.IsNotExist(err) {
					t.Fatalf("failed edit exists: %v", err)
				}
				return
			}
			if err != nil || result.Width != 96 || result.Height != 80 || result.Seed != 17 {
				t.Fatalf("result %#v %v", result, err)
			}
			img, err := readInpaintImage(result.Path)
			if err != nil {
				t.Fatal(err)
			}
			if color.NRGBAModel.Convert(img.At(10, 20)) != (color.NRGBA{255, 255, 255, 255}) || color.NRGBAModel.Convert(img.At(80, 20)) == (color.NRGBA{255, 255, 255, 255}) {
				t.Fatal("protected or edited area changed incorrectly")
			}
		})
	}
}
