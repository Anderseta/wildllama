package imagegen

import (
	"context"
	"errors"
	"fmt"
	"image"
	"image/png"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

// The Qwen 2.1 encoder labels its visual slots <image1>, <image2>, ... .
// Protect quoted artwork text. Never infer roles or reorder the source images.
var omniMention = regexp.MustCompile("(?i)" +
	`"[^"\n]*"|“[^”\n]*”|‘[^’\n]*’|(?:^|[^\pL\pN])'[^'\n]*'|` + "`[^`\\n]*`" +
	`|<(?:image|imagem|picture)[ \t]*([0-9]+)>` +
	`|(?:image|imagem|foto|photo|picture|referência|referencia|reference)[ \t]+#?([1-4])` +
	`|(primeir[ao]|segund[ao]|terceir[ao]|quart[ao]|first|second|third|fourth)[ \t]+(?:imagem|foto|referência|referencia|image|photo|picture|reference)`)

// OmniPrompt is applied once when resolving each generation (including prompt
// series), leaving the editable user prompt and negative conditioning intact.
func OmniPrompt(text string, count int) (string, error) {
	if count < 2 {
		return text, nil
	}
	var out strings.Builder
	last := 0
	for _, m := range omniMention.FindAllStringSubmatchIndex(text, -1) {
		start, end := m[0], m[1]
		var n int
		if m[2] >= 0 {
			n, _ = strconv.Atoi(text[m[2]:m[3]])
			if n < 1 || n > count {
				return "", fmt.Errorf("A referência %s não existe. Use <image1> até <image%d> na ordem das imagens anexadas.", text[start:end], count)
			}
		} else {
			if m[4] < 0 && m[6] < 0 {
				continue // literal
			}
			prev, _ := utf8.DecodeLastRuneInString(text[:start])
			next, _ := utf8.DecodeRuneInString(text[end:])
			if omniWord(prev) || omniWord(next) || strings.ContainsRune("/\\<", prev) || strings.ContainsRune("/\\>", next) {
				continue
			}
			// Preserve dimensions, ratios, decimal values and filenames.
			if end+1 < len(text) && strings.ContainsRune(".,:", next) && omniWord(rune(text[end+1])) {
				continue
			}
			if m[4] >= 0 {
				n = int(text[m[4]] - '0')
			} else {
				switch strings.ToLower(text[m[6]:m[7]]) {
				case "primeira", "primeiro", "first":
					n = 1
				case "segunda", "segundo", "second":
					n = 2
				case "terceira", "terceiro", "third":
					n = 3
				case "quarta", "quarto", "fourth":
					n = 4
				}
			}
			if n > count {
				continue // prose might describe a numbered output
			}
		}
		out.WriteString(text[last:start])
		fmt.Fprintf(&out, "<image%d>", n)
		last = end
	}
	if last == 0 {
		return text, nil
	}
	out.WriteString(text[last:])
	return out.String(), nil
}

func omniWord(r rune) bool {
	return unicode.IsLetter(r) || unicode.IsNumber(r) || r == '_'
}

// ReferenceFocus uses original raster pixels. A zero rectangle keeps the full
// reference. The generation canvas and inpaint mask stay in original space.
type ReferenceFocus struct {
	X      int `json:"x"`
	Y      int `json:"y"`
	Width  int `json:"width"`
	Height int `json:"height"`
}

func ValidateReferenceFocus(model string, count int, focus []ReferenceFocus, inpaint bool) error {
	if len(focus) == 0 {
		return nil
	}
	if model != OmniFP8RecipeID || count < 2 || count > 4 || len(focus) != count {
		return errors.New("O foco requer uma posição por referência e de 2 a 4 imagens no Omni.")
	}
	if inpaint && focus[0] != (ReferenceFocus{}) {
		return errors.New("Use a primeira imagem inteira como base do inpaint.")
	}
	for i, f := range focus {
		if !f.valid(1<<26, 1<<26) {
			return fmt.Errorf("Área de foco inválida na imagem %d.", i+1)
		}
	}
	return nil
}

func (f ReferenceFocus) valid(w, h int) bool {
	return f == (ReferenceFocus{}) || f.X >= 0 && f.Y >= 0 && f.Width >= 8 && f.Height >= 8 &&
		f.X <= w-f.Width && f.Y <= h-f.Height
}

// Materialize only explicit selections, once per runner invocation, shared by
// vision, VAE, every series item and memory retries. jobDir is private and
// removed on success, cancellation and failure.
func focusedReferences(ctx context.Context, jobDir string, paths []string, focus []ReferenceFocus) ([]string, error) {
	if len(focus) == 0 {
		return paths, nil
	}
	if len(focus) != len(paths) {
		return nil, errors.New("reference focus count mismatch")
	}
	result := slices.Clone(paths)
	for i, f := range focus {
		if f == (ReferenceFocus{}) {
			continue
		}
		dest := filepath.Join(jobDir, fmt.Sprintf("focus-%d.png", i+1))
		if err := f.write(ctx, paths[i], dest); err != nil {
			return nil, fmt.Errorf("Foco da imagem %d: %w", i+1, err)
		}
		result[i] = dest
	}
	return result, nil
}

func (f ReferenceFocus) write(ctx context.Context, path, dest string) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	// validateImageInputs checked the same dimensions before decoding.
	src, err := readInpaintImage(path)
	if err != nil {
		return err
	}
	b := src.Bounds()
	if !f.valid(b.Dx(), b.Dy()) {
		return errors.New("a área está fora dos limites da referência")
	}
	if err := CheckDiskSpace(ctx, dest, int64(f.Width)*int64(f.Height)*8+(1<<20)); err != nil {
		return err
	}
	region := image.Rect(f.X, f.Y, f.X+f.Width, f.Y+f.Height).Add(b.Min)
	if err := writePNGRegion(src, dest, region); err != nil {
		return err
	}
	return ctx.Err()
}

// Copy the selected pixels directly, with no resampling.
func writePNGRegion(src image.Image, dest string, region image.Rectangle) error {
	sub, ok := src.(interface {
		SubImage(image.Rectangle) image.Image
	})
	if !ok || region.Empty() || !region.In(src.Bounds()) {
		return errors.New("invalid image region")
	}
	file, err := os.OpenFile(dest, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		return err
	}
	encoder := png.Encoder{CompressionLevel: png.BestSpeed}
	return errors.Join(encoder.Encode(file, sub.SubImage(region)), file.Close())
}
