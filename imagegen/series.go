package imagegen

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

const MaxImageSeries = 1000

// The native process has published complete images and requests a fresh
// address space before the next edit. This is a clean, negotiated handoff.
const seriesReopenExitCode = 79

type SeriesOutput struct {
	Filename string
	Seed     int64
}

// SeriesPrompt contains resolved sampling settings for one trajectory.
type SeriesPrompt struct {
	Prompt, NegativePrompt string
	Steps                  int
	CFGScale               float64
}

// Publish runs in output order, only for completely decoded and committed files.
type ImageSeries struct {
	// Sequential commits each image before starting the next trajectory.
	Sequential bool
	Outputs    []SeriesOutput
	Prompts    []SeriesPrompt
	Publish    func(int, Result) error
}

func (s *ImageSeries) validateCounts() error {
	if len(s.Outputs) < 2 || len(s.Outputs) > MaxImageSeries {
		return errors.New("invalid image series")
	}
	if len(s.Prompts) != 0 && len(s.Prompts) != len(s.Outputs) {
		return errors.New("image series requires one prompt per output")
	}
	return nil
}

func (s *ImageSeries) validate(first string, seed int64) error {
	if err := s.validateCounts(); err != nil {
		return err
	}
	if s.Publish == nil || s.Outputs[0].Seed != seed || s.Outputs[0].Filename != filepath.Base(first) {
		return errors.New("invalid image series")
	}
	names := make(map[string]bool, len(s.Outputs))
	for _, item := range s.Outputs {
		name := strings.ToLower(item.Filename)
		if item.Seed < 0 || !filepath.IsLocal(name) || filepath.Base(name) != name ||
			strings.ContainsAny(name, "/\\:%") || filepath.Ext(name) != ".png" || names[name] {
			return errors.New("invalid or duplicate image series output")
		}
		names[name] = true
		path := filepath.Join(filepath.Dir(first), item.Filename)
		if _, err := os.Lstat(path); err == nil {
			return errors.New("image series output already exists")
		} else if !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	return nil
}

// A group holds final latents and decoded pixels on the host, but evaluates
// only one denoising trajectory on the device at a time. Reference pipelines
// may sample the reference latent with the individual image seed.
func seriesGroupSize(p Profile, r Request) int {
	if len(r.ReferenceImages) != 0 || r.Inpaint != nil {
		return 1
	}
	budget := seriesRasterBudget(p)
	return int(max(1, min(32, budget/(int64(p.Width)*int64(p.Height)*24))))
}

func seriesRasterBudget(p Profile) int64 {
	budget := int64(192 << 20)
	if p.MaxRAMMiB > 0 {
		budget = min(budget, (int64(p.MaxRAMMiB)<<20)/16)
	}
	return budget
}

// Streamed groups hold one active decoder and PNG writer. Only the final
// latents accumulate. Limit the time until the first gallery image as well.
func qwenStreamGroupSize(p Profile, r Request, legacy int) int {
	if p.ModelID != OmniFP8RecipeID || r.Inpaint != nil {
		return legacy
	}
	if len(r.ReferenceImages) != 0 {
		return omniReferenceGroupSize(p, r)
	}
	pixels := int64(p.Width) * int64(p.Height)
	room := seriesRasterBudget(p) - 48*pixels
	return max(legacy, int(min(12, room/(2*pixels))))
}

// Omni's Wan VAE encodes references without sampling, and the runner resets
// both RNGs before each trajectory. Share that work only for the Turbo edit
// path. Keep the wire group at one so runners without Qwen support stay safe.
func omniReferenceGroupSize(p Profile, r Request) int {
	if len(r.ReferenceImages) > 2 || r.CPUOnly || !p.StageComponents || !p.OffloadToCPU ||
		p.EncoderOnCPU || p.VAEOnCPU || p.VAETiling {
		return 1
	}
	turbo := false
	for _, adapter := range p.LoRAs {
		if adapter.Scale == 0 {
			continue
		}
		if turbo || adapter.Preset != omniTurboPreset || adapter.Scale != 1 {
			return 1
		}
		turbo = true
	}
	if !turbo {
		return 1
	}
	// Keep a conservative raster budget even with a streaming writer and
	// bound how long users wait for the first edit.
	limit := 2
	switch strings.TrimSpace(os.Getenv("WILDIMAGE_QWEN_REFERENCE_GROUP")) {
	case "", "2":
	case "3":
		limit = 3
	default:
		return 1
	}
	pixels := int64(p.Width) * int64(p.Height)
	room := seriesRasterBudget(p) - 48*pixels
	return max(1, min(limit, seriesGroupSize(p, Request{}), int(room/(2*pixels))))
}

type imageSeriesRun struct {
	referenceFormat                                             string
	referenceCount                                              int
	plan                                                        *ImageSeries
	staging, destination, revision                              string
	width, height, group, legacyGroup, first, activeCount, next int
	started                                                     time.Time
	stop                                                        func()
	compose                                                     func(image.Image, string) (image.Point, error)
	validator                                                   pngValidator
	last                                                        Result
	err                                                         error
}

func (s *imageSeriesRun) seedInput() io.Reader {
	var input strings.Builder
	group := s.group
	if s.legacyGroup > 0 {
		group = min(group, s.legacyGroup)
	}
	fmt.Fprintf(&input, "%d %d %d\n", s.next, len(s.plan.Outputs)-s.next, group)
	outputs := s.plan.Outputs[s.next:]
	if len(s.plan.Prompts) > 0 {
		// Capture the starting offset now; the output callback advances next
		// independently as the subprocess consumes this input.
		return io.MultiReader(strings.NewReader(input.String()), &seriesPromptReader{
			outputs: outputs, prompts: s.plan.Prompts[s.next:],
			referenceFormat: s.referenceFormat, referenceCount: s.referenceCount,
		})
	}
	for _, item := range outputs {
		fmt.Fprintln(&input, item.Seed)
	}
	return strings.NewReader(input.String())
}

// Feed JSON lines as the runner requests them. Cancelling or reopening a long
// batch should not build a second copy of all its remaining prompts in RAM.
type seriesPromptReader struct {
	referenceFormat string
	referenceCount  int
	outputs         []SeriesOutput
	prompts         []SeriesPrompt
	buf             bytes.Buffer
}

func (r *seriesPromptReader) Read(dst []byte) (int, error) {
	if len(dst) == 0 {
		return 0, nil
	}
	if r.buf.Len() == 0 {
		if len(r.prompts) == 0 {
			return 0, io.EOF
		}
		r.buf.Reset()
		encoder := json.NewEncoder(&r.buf)
		for len(r.prompts) > 0 && r.buf.Len() < min(len(dst), 32<<10) {
			p := r.prompts[0]
			// Keep expanded reference tags local to the current chunk, not the
			// entire batch. Retries replay the original unformatted prompts.
			p.Prompt, p.NegativePrompt = formatReferencePrompts(r.referenceFormat, r.referenceCount, p.Prompt, p.NegativePrompt)
			if err := encoder.Encode([5]any{r.outputs[0].Seed, p.Prompt, p.NegativePrompt, p.Steps, p.CFGScale}); err != nil {
				return 0, err
			}
			r.prompts, r.outputs = r.prompts[1:], r.outputs[1:]
		}
	}
	return r.buf.Read(dst)
}

func (s *imageSeriesRun) notice(line string) bool {
	if rest, ok := strings.CutPrefix(line, "WILDIMAGE_GROUP "); ok {
		var first, count int
		if _, err := fmt.Sscan(rest, &first, &count); err == nil && first == s.next && count > 0 && count <= s.group && count <= len(s.plan.Outputs)-first {
			s.first, s.activeCount = first, count
			s.started = time.Now()
		}
		return true
	}
	if rest, ok := strings.CutPrefix(line, "WILDIMAGE_SAVED "); ok {
		if i, err := strconv.Atoi(rest); err == nil && i >= s.next && i < len(s.plan.Outputs) {
			s.collect(i + 1)
		}
		return true
	}
	return false
}

func (s *imageSeriesRun) collect(limit int) {
	for s.next < limit && s.err == nil {
		path := filepath.Join(s.staging, strconv.Itoa(s.next)+".png")
		if _, err := os.Lstat(path); errors.Is(err, os.ErrNotExist) {
			return
		}
		s.err = s.publish(path)
		if s.err != nil {
			s.stop()
			return
		}
		s.next++
	}
}

func (s *imageSeriesRun) publish(path string) (err error) {
	// The subprocess pipe invokes this on its own goroutine.
	defer func() {
		if cause := recover(); cause != nil {
			err = fmt.Errorf("image series publication failed: %v", cause)
		}
	}()
	img, err := s.validator.readOutput(path, s.width, s.height, s.compose != nil)
	if err != nil {
		return err
	}
	item := s.plan.Outputs[s.next]
	dest := filepath.Join(s.destination, item.Filename)
	if _, err := os.Lstat(dest); err == nil {
		return errors.New("image series destination already exists")
	} else if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	size := image.Pt(s.width, s.height)
	if s.compose != nil {
		composed := filepath.Join(s.staging, "composite.png")
		size, err = s.compose(img, composed)
		if err != nil {
			return err
		}
		_ = os.Remove(path)
		path = composed
	}
	if err := publishOutput(path, dest); err != nil {
		return err
	}
	s.last = Result{Path: dest, Width: size.X, Height: size.Y, Seed: item.Seed, MIMEType: "image/png", RunnerRevision: s.revision,
		DurationSeconds: time.Since(s.started).Seconds() / float64(max(1, s.activeCount))}
	return s.plan.Publish(s.next, s.last)
}
