package imagegen

import (
	"context"
	"errors"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"
)

func TestOmniReferenceNames(t *testing.T) {
	for _, tc := range []struct {
		text, want string
		refs       int
	}{
		{"cabeça da imagem 1 e o pé da imagem 2", "cabeça da <image1> e o pé da <image2>", 2},
		{"Foto 2, primeira imagem, referência #3 e quarta foto", "<image2>, <image1>, <image3> e <image4>", 4},
		{"shoe from the second image, face from <Picture 1>", "shoe from the <image2>, face from <image1>", 2},
		{"<image1> <IMAGE 2> and image 1 again", "<image1> <image2> and <image1> again", 2},
		{"imagem 1:1, imagem 16:9, photo 2.jpg, subimage 2, imagem 3", "imagem 1:1, imagem 16:9, photo 2.jpg, subimage 2, imagem 3", 2},
		{"imagem 1, escreva “Imagem 2” e \"foto 1\"", "<image1>, escreva “Imagem 2” e \"foto 1\"", 2},
		{"imagem 1 e <image2>", "imagem 1 e <image2>", 1},
		{"image 1's face, image 2's hat, caption 'image 1'", "<image1>'s face, <image2>'s hat, caption 'image 1'", 2},
	} {
		got, err := OmniPrompt(tc.text, tc.refs)
		if err != nil || got != tc.want {
			t.Errorf("%s => %q, %v", tc.text, got, err)
		}
	}
	if _, err := OmniPrompt("Use <image3>", 2); err == nil {
		t.Fatal("missing third image accepted")
	}
}

func TestOmniReferenceFocus(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "input.png")
	src := image.NewNRGBA(image.Rect(0, 0, 60, 80))
	src.SetNRGBA(13, 31, color.NRGBA{27, 60, 150, 205})
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(f, src); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	paths := []string{path, path}
	focus := []ReferenceFocus{{}, {X: 13, Y: 31, Width: 20, Height: 38}}
	result, err := focusedReferences(t.Context(), dir, paths, focus)
	if err != nil {
		t.Fatal(err)
	}
	if result[0] != path || result[1] == path || paths[1] != path {
		t.Fatal("modified paths")
	}
	view, err := readInpaintImage(result[1])
	if err != nil {
		t.Fatal(err)
	}
	if view.Bounds() != image.Rect(0, 0, 20, 38) || view.At(0, 0) != src.At(13, 31) {
		t.Fatal("wrong region or alpha")
	}
	if cfg, err := referenceImageConfig(path); err != nil || cfg.Width != 60 || cfg.Height != 80 {
		t.Fatal("original changed")
	}
	if err := ValidateReferenceFocus(OmniFP8RecipeID, 2, focus, true); err != nil {
		t.Fatal(err)
	}
	if err := ValidateReferenceFocus(OmniFP8RecipeID, 2, focus[1:], false); err == nil {
		t.Fatal("missing position accepted")
	}
	focus[0] = focus[1]
	if err := ValidateReferenceFocus(OmniFP8RecipeID, 2, focus, true); err == nil {
		t.Fatal("cropped inpaint base accepted")
	}
	if focus[1].valid(32, 80) || (ReferenceFocus{X: -1, Width: 32, Height: 32}).valid(60, 80) {
		t.Fatal("out-of-bounds accepted")
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := focusedReferences(ctx, dir, paths, focus); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
