package imagegen

import (
	"bytes"
	"compress/zlib"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"image"
	"image/png"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// Match the native writer's eight-bit RGB, optional metadata and single IDAT.
func runnerPNGFixture(t testing.TB, width, height int, change func([]byte)) []byte {
	t.Helper()
	raw := make([]byte, (1+3*width)*height)
	for y := range height {
		row := raw[y*(1+3*width):][:1+3*width]
		row[0] = byte(y % 5)
		for x := 1; x < len(row); x++ {
			row[x] = byte(x*7 + y)
		}
	}
	if change != nil {
		change(raw)
	}
	var compressed bytes.Buffer
	z := zlib.NewWriter(&compressed)
	if _, err := z.Write(raw); err != nil {
		t.Fatal(err)
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	out := []byte("\x89PNG\r\n\x1a\n")
	chunk := func(name string, data []byte) {
		out = binary.BigEndian.AppendUint32(out, uint32(len(data)))
		start := len(out)
		out = append(out, name...)
		out = append(out, data...)
		out = binary.BigEndian.AppendUint32(out, crc32.ChecksumIEEE(out[start:]))
	}
	header := binary.BigEndian.AppendUint32(nil, uint32(width))
	header = binary.BigEndian.AppendUint32(header, uint32(height))
	chunk("IHDR", append(header, 8, 2, 0, 0, 0))
	chunk("tEXt", []byte("parameters\x00fixture"))
	chunk("IDAT", compressed.Bytes())
	chunk("IEND", nil)
	return out
}

// Exercise actual IDAT I/O. A repeating color ramp compresses to a few
// kilobytes and doesn't represent the output size of a detailed scene.
func noisyRunnerPNG(t testing.TB, width, height int) []byte {
	rng := rand.NewPCG(123, 456)
	return runnerPNGFixture(t, width, height, func(data []byte) {
		for y := range height {
			i := y*(1+3*width) + 1
			for end := i + 3*width; i+8 <= end; i += 8 {
				binary.LittleEndian.PutUint64(data[i:i+8], rng.Uint64()&0x1f1f1f1f1f1f1f1f)
			}
		}
	})
}

func TestLargeRunnerPNGAcrossFiles(t *testing.T) {
	const width, height = 320, 256
	path := filepath.Join(t.TempDir(), "runner.png")
	large := noisyRunnerPNG(t, width, height)
	want, err := png.Decode(bytes.NewReader(large))
	if err != nil {
		t.Fatal(err)
	}
	badCRC := bytes.Clone(large)
	badCRC[len(badCRC)-13] ^= 1 // Last byte of IDAT checksum.
	badRows := bytes.Clone(large)
	badRows[len(badRows)/2] ^= 1
	var v pngValidator
	for _, tc := range []struct {
		data []byte
		ok   bool
	}{
		{runnerPNGFixture(t, width, height, nil), true},
		{badRows, false},
		{badCRC, false},
		{append(bytes.Clone(large), 0), false},
		{large, true},
	} {
		if err := os.WriteFile(path, tc.data, 0600); err != nil {
			t.Fatal(err)
		}
		for _, pixels := range []bool{false, true} {
			got, err := v.readOutput(path, width, height, pixels)
			if (err == nil) != tc.ok || (got != nil) != (tc.ok && pixels) {
				t.Fatalf("size=%d pixels=%t valid=%t got %T, %v", len(tc.data), pixels, tc.ok, got, err)
			}
			if got != nil && bytes.Equal(tc.data, large) && !bytes.Equal(got.(*image.RGBA).Pix, want.(*image.RGBA).Pix) {
				t.Fatal("decoded pixels differ from image/png")
			}
		}
	}
}

func BenchmarkNoisyRunnerPNG(b *testing.B) {
	const width, height = 1536, 1024
	path := filepath.Join(b.TempDir(), "output.png")
	data := noisyRunnerPNG(b, width, height)
	if err := os.WriteFile(path, data, 0600); err != nil {
		b.Fatal(err)
	}
	for _, series := range []bool{false, true} {
		b.Run(fmt.Sprintf("series=%t", series), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(data)))
			var v pngValidator
			for b.Loop() {
				if !series {
					v = pngValidator{}
				}
				if _, err := v.readOutput(path, width, height, false); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkValidateSeriesPNG(b *testing.B) {
	path := filepath.Join(b.TempDir(), "output.png")
	if err := os.WriteFile(path, runnerPNGFixture(b, 1536, 1024, nil), 0600); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if err := validateOutputPNG(path, 1536, 1024); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkPublishSeriesPNG(b *testing.B) {
	for _, dims := range []image.Point{{X: 64, Y: 64}, {X: 512, Y: 384}} {
		b.Run(fmt.Sprintf("%dx%d", dims.X, dims.Y), func(b *testing.B) {
			dir := b.TempDir()
			staged, published := filepath.Join(dir, "stage.png"), filepath.Join(dir, "published.png")
			if err := os.WriteFile(staged, runnerPNGFixture(b, dims.X, dims.Y, nil), 0600); err != nil {
				b.Fatal(err)
			}
			s := imageSeriesRun{
				plan: &ImageSeries{
					Outputs: []SeriesOutput{{Filename: filepath.Base(published)}},
					Publish: func(int, Result) error { return nil },
				},
				width: dims.X, height: dims.Y, destination: dir, started: time.Now(),
			}
			b.ReportAllocs()
			for b.Loop() {
				if err := s.publish(staged); err != nil {
					b.Fatal(err)
				}
				if err := os.Rename(published, staged); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestSeriesPNGValidationAcrossFiles(t *testing.T) {
	dir := t.TempDir()
	path, output := filepath.Join(dir, "staged.png"), filepath.Join(dir, "frame.png")
	s := imageSeriesRun{
		plan: &ImageSeries{
			Outputs: []SeriesOutput{{Filename: filepath.Base(output)}},
			Publish: func(int, Result) error { return nil },
		},
		height: 64, destination: dir, started: time.Now(),
	}
	for _, tc := range []struct {
		width int
		valid bool
	}{
		{64, true}, {320, false}, {128, true}, {512, true}, {64, false}, {64, true},
	} {
		data := runnerPNGFixture(t, tc.width, 64, func(rows []byte) {
			if !tc.valid {
				rows[63*(1+3*tc.width)] = 5
			}
		})
		if err := os.WriteFile(path, data, 0600); err != nil {
			t.Fatal(err)
		}
		_, wantErr := png.Decode(bytes.NewReader(data))
		s.width = tc.width
		err := s.publish(path)
		if (err == nil) != tc.valid || (err == nil) != (wantErr == nil) {
			t.Fatalf("width %d: publication error %v; png.Decode error %v", tc.width, err, wantErr)
		}
		published, readErr := os.ReadFile(output)
		if tc.valid {
			if readErr != nil || !bytes.Equal(published, data) {
				t.Fatalf("width %d: publication changed PNG bytes or failed: %v", tc.width, readErr)
			}
			if err := os.Remove(output); err != nil {
				t.Fatal(err)
			}
		} else if !errors.Is(readErr, os.ErrNotExist) {
			t.Fatalf("width %d: invalid image published: %v", tc.width, readErr)
		}
	}
}

func TestPublishedRunnerPNGRows(t *testing.T) {
	path := filepath.Join(t.TempDir(), "native.png")
	good := runnerPNGFixture(t, 64, 64, nil)
	for _, tc := range []struct {
		name string
		data []byte
		ok   bool
	}{
		{"native", good, true},
		{"invalid filter", runnerPNGFixture(t, 64, 64, func(raw []byte) { raw[63*193] = 5 }), false},
		{"missing rows", runnerPNGFixture(t, 64, 63, nil), false},
		{"extra rows", runnerPNGFixture(t, 64, 65, nil), false},
		{"missing IEND", good[:len(good)-12], false},
		{"truncated tail", good[:len(good)-1], false},
		{"trailing data", append(bytes.Clone(good), 'x'), false},
		{"concatenated PNGs", append(bytes.Clone(good), good...), false},
		{"metadata checksum", bytes.Replace(good, []byte("fixture"), []byte("damaged"), 1), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Keep the declared dimensions identical while varying the compressed rows.
			copy(tc.data[:33], good[:33])
			if err := os.WriteFile(path, tc.data, 0600); err != nil {
				t.Fatal(err)
			}
			img, err := readOutputPNG(path, 64, 64, false)
			if (err == nil) != tc.ok || img != nil {
				t.Fatalf("validation: image=%T err=%v want valid=%t", img, err, tc.ok)
			}
			pixels, err := readOutputPNG(path, 64, 64, true)
			if (err == nil) != tc.ok || (pixels != nil) != tc.ok {
				t.Fatalf("composite: image=%T err=%v want valid=%t", pixels, err, tc.ok)
			}
		})
	}
}

func validateOutputPNG(path string, w, h int) error {
	_, err := readOutputPNG(path, w, h, false)
	return err
}

func TestOutputPNGRejectsTruncationAndCorruption(t *testing.T) {
	var encoded bytes.Buffer
	if err := png.Encode(&encoded, image.NewRGBA(image.Rect(0, 0, 64, 64))); err != nil {
		t.Fatal(err)
	}
	complete := encoded.Bytes()
	corrupted := bytes.Clone(complete)
	idat := bytes.Index(corrupted, []byte("IDAT"))
	if idat < 0 {
		t.Fatal("test PNG has no pixel data")
	}
	corrupted[idat+4] ^= 1
	invalidPixels := bytes.Clone(corrupted)
	idatLength := int(binary.BigEndian.Uint32(invalidPixels[idat-4 : idat]))
	checksumOffset := idat + 4 + idatLength
	binary.BigEndian.PutUint32(invalidPixels[checksumOffset:checksumOffset+4], crc32.ChecksumIEEE(invalidPixels[idat:checksumOffset]))
	emptyPixels := append(bytes.Clone(complete[:33]), 0, 0, 0, 0, 'I', 'D', 'A', 'T')
	var emptyCRC [4]byte
	binary.BigEndian.PutUint32(emptyCRC[:], crc32.ChecksumIEEE([]byte("IDAT")))
	emptyPixels = append(emptyPixels, emptyCRC[:]...)
	emptyPixels = append(emptyPixels, complete[len(complete)-12:]...)
	for _, test := range []struct {
		name  string
		data  []byte
		width int
		valid bool
	}{
		{"complete", complete, 64, true},
		{"header only", complete[:33], 64, false},
		{"missing end", complete[:len(complete)-12], 64, false},
		{"corrupted pixel data", corrupted, 64, false},
		{"invalid compressed pixels with valid checksum", invalidPixels, 64, false},
		{"empty pixel stream with valid checksum", emptyPixels, 64, false},
		{"wrong dimensions", complete, 128, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "output.png")
			putModel(t, path, test.data)
			if err := validateOutputPNG(path, test.width, 64); (err == nil) != test.valid {
				t.Fatalf("valid=%v, error=%v", test.valid, err)
			}
		})
	}
}

func TestIsolatedProcessPreservesCompleteOutputOnLateFailure(t *testing.T) {
	for _, mode := range []string{"late-failure", "saved-wait", "cancel-validating", "truncated-output"} {
		t.Run(mode, func(t *testing.T) {
			dir := t.TempDir()
			profile := testProfile(t, dir)
			exe, err := os.Executable()
			if err != nil {
				t.Fatal(err)
			}
			engine, err := NewEngine(Config{RunnerPath: exe, WorkDir: filepath.Join(dir, "work"), ModelsDir: filepath.Join(dir, "models"), OutputDir: filepath.Join(dir, "outputs")})
			if err != nil {
				t.Fatal(err)
			}
			defer engine.Close()
			t.Setenv("WILDIMAGE_FAKE_CHILD", mode)
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			output := filepath.Join(dir, "outputs", "result.png")
			request := Request{Prompt: "literal --prompt ; & $(do not execute)", Seed: 42, OutputPath: output}
			result, err := engine.Run(ctx, profile, request, func(progress Progress) {
				if (mode == "saved-wait" && progress.Phase == "saving") ||
					(mode == "cancel-validating" && progress.Phase == "validating_output") {
					cancel()
				}
			})
			if err == nil {
				t.Fatal("late runner failure/cancellation or incomplete PNG was hidden")
			}
			if mode == "truncated-output" {
				if result.Path != "" || !strings.Contains(err.Error(), "complete PNG") {
					t.Fatalf("incomplete output was published: %#v, %v", result, err)
				}
				if _, statErr := os.Stat(output); !errors.Is(statErr, os.ErrNotExist) {
					t.Fatal("incomplete output was not removed", statErr)
				}
				return
			}
			if (mode == "saved-wait" || mode == "cancel-validating") && !errors.Is(err, context.Canceled) {
				t.Fatal("cancellation error was lost", err)
			}
			if result.Path != output || result.Width != 64 || result.Height != 64 {
				t.Fatalf("saved result was not returned: %#v, %v", result, err)
			}
			if err := validateOutputPNG(output, 64, 64); err != nil {
				t.Fatal("finished image was not preserved", err)
			}
			if engine.Status().Running {
				t.Fatal("image process remains running")
			}
		})
	}
}
