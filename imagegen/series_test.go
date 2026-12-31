package imagegen

import (
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"io"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"strings"
	"testing"
	"time"
)

func TestImageSeriesOverridesMatchProfileValidation(t *testing.T) {
	p := testProfile(t, t.TempDir())
	p.ModelID, p.Steps, p.CFGScale, p.Sigmas = OmniFP8RecipeID, 8, 1, omniTurboSigmas(1024, 1024, 8)
	good := SeriesPrompt{Prompt: "Nuvens <image1>", Steps: 8, CFGScale: 1}
	for _, sigmas := range []string{p.Sigmas, ""} {
		p.Sigmas = sigmas
		for _, sample := range []SeriesPrompt{
			good, {Steps: 8, CFGScale: 30}, {Steps: 1}, {Steps: 100}, {Steps: 0}, {Steps: 101},
			{Steps: 8, CFGScale: -1}, {Steps: 8, CFGScale: 31}, {Steps: 8, CFGScale: math.NaN()}, {Steps: 8, CFGScale: math.Inf(1)},
			{Steps: 8, Prompt: "céu <LoRA:a:1>"}, {Steps: 8, NegativePrompt: "<image1> Sol <LORA:a:1>"},
		} {
			if sample.Prompt == "" {
				sample.Prompt = good.Prompt
			}
			r := Request{Prompt: good.Prompt, Series: &ImageSeries{Outputs: make([]SeriesOutput, 2), Prompts: []SeriesPrompt{good, sample}}}
			individual := p
			individual.Steps, individual.CFGScale = sample.Steps, sample.CFGScale
			want := ValidateRequest(individual, Request{Prompt: sample.Prompt, NegativePrompt: sample.NegativePrompt})
			got := ValidateRequest(p, r)
			if want == nil && got != nil || want != nil && (got == nil || got.Error() != "image 2: "+want.Error()) {
				t.Fatalf("series item %+v: got %v, individual %v", sample, got, want)
			}
		}
	}
}

// Model a child that dies after rename but before notifying the parent.
func fakeSeriesExit(mode string, args map[string]string) {
	code := uint32(0xc0000005)
	var first, count, group int
	total := 10
	if strings.HasSuffix(mode, "-final") {
		total = 2
	}
	if mode == "series-exit-handoff" {
		total = 1000
	}
	groupRecovery := mode == "series-exit-decode-group" || mode == "series-exit-ram-group"
	if _, err := fmt.Fscan(os.Stdin, &first, &count, &group); err != nil || count != total-first || (!groupRecovery && first > 0 && group != 1) {
		os.Exit(8)
	}
	if _, ok := os.LookupEnv("WILDIMAGE_SERIES_ITEMS"); ok {
		// Native code selects the JSON prompt protocol by presence alone.
		os.Exit(8)
	}
	if mode == "series-exit-no-progress" {
		os.Exit(seriesReopenExitCode)
	}
	if strings.HasPrefix(mode, "series-exit-omni-") {
		// Only a capable runner may opt into the larger group. A failed
		// trajectory must retry at the same seed without the group hint.
		want := "2"
		if first == 1 {
			want = ""
		}
		if group != 1 || os.Getenv("WILDIMAGE_QWEN_SERIES_GROUP") != want || os.Getenv("WILDIMAGE_QWEN_REFERENCE_GROUP") != "" {
			os.Exit(8)
		}
	}
	for i := first; i < first+count; i++ {
		var seed int64
		if _, err := fmt.Fscan(os.Stdin, &seed); err != nil || seed != 57+int64(i) {
			os.Exit(8)
		}
		if first == 0 && i == 1 {
			switch mode {
			case "series-exit-omni-final", "series-exit-ram-final":
				os.Exit(RAMBudgetExitCode)
			case "series-exit-decode-final":
				fmt.Fprintln(os.Stderr, "decoding 2 latents")
				os.Exit(GPUOutOfMemoryExitCode)
			}
		}
		if mode == "series-exit-omni-group" && first == 0 && i == 1 {
			fmt.Fprintln(os.Stderr, "sampling 1/8")
			os.Exit(GPUOutOfMemoryExitCode)
		}
		if i == 1 && group > 1 {
			switch mode {
			case "series-exit-ram-group":
				os.Exit(RAMBudgetExitCode)
			case "series-exit-decode-group":
				fmt.Fprintln(os.Stderr, "decoding 9 latents")
				fmt.Fprintln(os.Stderr, "loading VAE tensors")
				os.Exit(GPUOutOfMemoryExitCode)
			}
		}
		if mode == "series-exit-twice" && i == 1 {
			os.Exit(int(code))
		}
		file, err := os.Create(filepath.Join(filepath.Dir(args["--output"]), fmt.Sprintf("%d.png", i)))
		if err != nil || png.Encode(file, image.NewGray(image.Rect(0, 0, 64, 64))) != nil || file.Close() != nil {
			os.Exit(8)
		}
		if (mode == "series-exit-once" && i == 0) || (mode == "series-exit-at-end" && i == 9) {
			os.Exit(int(code))
		}
		if mode == "series-exit-handoff" && i+1 < total && (i+1)%250 == 0 {
			if os.Getenv("WILDIMAGE_SERIES_REOPEN") != "1" {
				os.Exit(8)
			}
			os.Exit(seriesReopenExitCode)
		}
	}
}

func TestSeriesBudgetRecoveryWithoutProgressObserver(t *testing.T) {
	for _, mode := range []string{"series-exit-decode-group", "series-exit-ram-group", "series-exit-omni-group", "series-exit-omni-final", "series-exit-ram-final", "series-exit-decode-final"} {
		t.Run(mode, func(t *testing.T) {
			dir := t.TempDir()
			p := testProfile(t, dir)
			exe, err := os.Executable()
			if err != nil {
				t.Fatal(err)
			}
			cfg := Config{RunnerPath: exe, WorkDir: filepath.Join(dir, "work"), OutputDir: filepath.Join(dir, "outputs"), ModelsDir: filepath.Join(dir, "models")}
			engine, err := NewEngine(cfg)
			if err != nil {
				t.Fatal(err)
			}
			defer engine.Close()
			trace := filepath.Join(dir, "attempts.jsonl")
			t.Setenv("WILDIMAGE_FAKE_ATTEMPTS", trace)
			t.Setenv("WILDIMAGE_FAKE_CHILD", mode)
			count := 0
			series := &ImageSeries{Publish: func(i int, result Result) error {
				if i != count || result.Seed != int64(i+57) {
					return fmt.Errorf("unexpected output %d, seed %d", i, result.Seed)
				}
				count++
				return nil
			}}
			for i := range 10 {
				series.Outputs = append(series.Outputs, SeriesOutput{fmt.Sprintf("out%d.png", i), int64(57 + i)})
			}
			cpu := mode == "series-exit-ram-group"
			req := Request{Prompt: "literal --prompt ; &", Seed: 57,
				OutputPath: filepath.Join(cfg.OutputDir, "out0.png"), Series: series, CPUOnly: cpu}
			wantAttempts := 4
			if strings.HasSuffix(mode, "-final") {
				series.Outputs = series.Outputs[:2]
				wantAttempts = 2
			}
			if strings.HasPrefix(mode, "series-exit-omni-") {
				wantAttempts = 2
				t.Setenv("WILDIMAGE_QWEN_REFERENCE_GROUP", "2")
				t.Setenv("WILDIMAGE_QWEN_SERIES_GROUP", "32")
				p.ModelID, p.VAETiling = OmniFP8RecipeID, false
				p.VisionEncoder = filepath.Join(dir, "vision.gguf")
				putModel(t, p.VisionEncoder, modelBytes())
				path := filepath.Join(dir, "turbo.safetensors")
				writeSafeFixture(t, path, []fixtureTensor{
					{"transformer_blocks.0.attn.to_q.lora_A.default.weight", "BF16", []int64{2, 4}, make([]byte, 16)},
					{"transformer_blocks.0.attn.to_q.lora_B.default.weight", "BF16", []int64{4, 2}, make([]byte, 16)},
				})
				p.LoRAs = []LoRA{{Path: path, Scale: 1, Preset: omniTurboPreset}}
				req.ReferenceImages = []string{filepath.Join(dir, "ref.png")}
				putModel(t, req.ReferenceImages[0], runnerPNGFixture(t, 64, 64, nil))
			}
			_, err = engine.Run(t.Context(), p, req, nil)
			attempts := imageAttempts(t, trace)
			if err != nil || count != len(series.Outputs) || len(attempts) != wantAttempts {
				t.Fatalf("outputs %d, attempts %d: %v", count, len(attempts), err)
			}
			for _, args := range attempts[1:] {
				if !reflect.DeepEqual(args, attempts[0]) {
					t.Fatal("retry changed the backend, budget or sampling settings")
				}
			}
		})
	}
}

func TestWindowsSeriesRecovery(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("Windows native exit status")
	}
	for _, tc := range []struct {
		mode                     string
		wantImages, wantAttempts int
	}{
		{"series-exit-once", 10, 2},
		{"series-exit-twice", 1, 2},
		{"series-exit-at-end", 10, 1},
		{"series-exit-handoff", 1000, 4},
		{"series-exit-no-progress", 0, 1},
	} {
		t.Run(tc.mode, func(t *testing.T) {
			dir := t.TempDir()
			p := testProfile(t, dir)
			exe, err := os.Executable()
			if err != nil {
				t.Fatal(err)
			}
			cfg := Config{RunnerPath: exe, WorkDir: filepath.Join(dir, "work"), OutputDir: filepath.Join(dir, "outputs"), ModelsDir: filepath.Join(dir, "models")}
			e, err := NewEngine(cfg)
			if err != nil {
				t.Fatal(err)
			}
			defer e.Close()
			trace := filepath.Join(dir, "attempts.jsonl")
			t.Setenv("WILDIMAGE_FAKE_ATTEMPTS", trace)
			t.Setenv("WILDIMAGE_FAKE_CHILD", tc.mode)
			seen := 0
			var refs []string
			series := &ImageSeries{Publish: func(index int, result Result) error {
				if index != seen || result.Seed != int64(57+index) {
					return fmt.Errorf("unexpected index or seed: %d, %d", index, result.Seed)
				}
				if index == 0 && len(refs) != 0 {
					refs[0] = filepath.Join(dir, "new-selection.png")
				}
				seen++
				return nil
			}}
			count := max(10, tc.wantImages)
			for i := 0; i < count; i++ {
				series.Outputs = append(series.Outputs, SeriesOutput{fmt.Sprintf("img%d.png", i), int64(57 + i)})
			}
			request := Request{Prompt: "literal --prompt ; &", OutputPath: filepath.Join(cfg.OutputDir, "img0.png"), Seed: 57, Series: series}
			if tc.mode == "series-exit-handoff" || tc.mode == "series-exit-no-progress" {
				p.VisionEncoder = filepath.Join(dir, "vision.gguf")
				putModel(t, p.VisionEncoder, modelBytes())
				ref := filepath.Join(dir, "reference.png")
				file, err := os.Create(ref)
				if err != nil {
					t.Fatal(err)
				}
				if err = png.Encode(file, image.NewGray(image.Rect(0, 0, 64, 64))); err != nil {
					file.Close()
					t.Fatal(err)
				}
				if err = file.Close(); err != nil {
					t.Fatal(err)
				}
				refs = []string{ref}
				request.ReferenceImages = refs
			}
			_, err = e.Run(t.Context(), p, request, nil)
			attempts := imageAttempts(t, trace)
			if (err == nil) != (tc.wantImages == count) || seen != tc.wantImages || len(attempts) != tc.wantAttempts {
				t.Fatalf("%d images, expected %d in %d attempts: %v", seen, tc.wantImages, tc.wantAttempts, err)
			}
			if len(refs) != 0 {
				for i, args := range attempts {
					if got := imageArgument(t, args, "-r"); got != filepath.Join(dir, "reference.png") {
						t.Fatalf("attempt %d lost original reference: %q", i, got)
					}
				}
			}
		})
	}
}

func TestImageSeriesUsesSubmittedOutputsThroughPublication(t *testing.T) {
	dir := t.TempDir()
	p := testProfile(t, dir)
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{RunnerPath: exe, WorkDir: filepath.Join(dir, "work"), OutputDir: filepath.Join(dir, "outputs"), ModelsDir: filepath.Join(dir, "models")}
	engine, err := NewEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()
	t.Setenv("WILDIMAGE_FAKE_CHILD", "series-exit-complete")
	plan := &ImageSeries{}
	for i := range 10 {
		plan.Outputs = append(plan.Outputs, SeriesOutput{fmt.Sprintf("out%d.png", i), int64(57 + i)})
	}
	received := 0
	plan.Publish = func(index int, result Result) error {
		if index != received || result.Seed != int64(57+index) || filepath.Base(result.Path) != fmt.Sprintf("out%d.png", index) {
			return fmt.Errorf("published output no longer matches submitted seed and name at %d: %+v", index, result)
		}
		if index == 0 {
			// The caller starts editing the next plan from its own callback.
			plan.Outputs[1] = SeriesOutput{"changed.png", 999}
		}
		received++
		return nil
	}
	_, err = engine.Run(t.Context(), p, Request{Prompt: "literal --prompt ; &", Seed: 57,
		OutputPath: filepath.Join(cfg.OutputDir, "out0.png"), Series: plan, CPUOnly: true}, nil)
	if err != nil || received != 10 {
		t.Fatalf("received %d: %v", received, err)
	}
	if _, err := os.Stat(filepath.Join(cfg.OutputDir, "changed.png")); !os.IsNotExist(err) {
		t.Fatalf("unexpected edited output: %v", err)
	}
}

func TestValidateRequestRejectsMismatchedSeriesBeforeOpeningComponents(t *testing.T) {
	p := testProfile(t, t.TempDir())
	r := Request{Prompt: "first", Seed: 1, Series: &ImageSeries{Outputs: []SeriesOutput{{"a.png", 1}, {"b.png", 2}}, Prompts: []SeriesPrompt{{Prompt: "first", Steps: p.Steps, CFGScale: p.CFGScale}}}}
	if err := ValidateRequest(p, r); err == nil || !strings.Contains(err.Error(), "one prompt per output") {
		t.Fatalf("mismatched plan: %v", err)
	}
	r.Series.Prompts = nil
	r.Series.Outputs = make([]SeriesOutput, MaxImageSeries+1)
	if err := ValidateRequest(p, r); err == nil || !strings.Contains(err.Error(), "invalid image series") {
		t.Fatalf("oversized plan: %v", err)
	}
}

func TestImageSeriesPublicationAndResume(t *testing.T) {
	dst, staging := t.TempDir(), t.TempDir()
	var published []int64
	plan := &ImageSeries{Outputs: []SeriesOutput{{"one.png", 1}, {"two.png", 8111222333444555666}, {"three.png", 3}},
		Publish: func(i int, r Result) error {
			if i != len(published) || r.Width != 64 || r.Height != 64 || filepath.Dir(r.Path) != filepath.Clean(dst) {
				t.Fatalf("bad result %+v", r)
			}
			published = append(published, r.Seed)
			return nil
		},
	}
	if err := plan.validate(filepath.Join(dst, "one.png"), 1); err != nil {
		t.Fatal(err)
	}
	stopped := false
	run := &imageSeriesRun{plan: plan, staging: staging, destination: dst, width: 64, height: 64, group: 2, stop: func() { stopped = true }, started: time.Now()}
	for _, name := range []string{"0.png", "1.png"} {
		f, err := os.Create(filepath.Join(staging, name))
		if err != nil {
			t.Fatal(err)
		}
		if err := png.Encode(f, image.NewRGBA(image.Rect(0, 0, 64, 64))); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
	run.notice("WILDIMAGE_GROUP 0 2")
	run.notice("WILDIMAGE_SAVED 0")
	if len(published) != 1 {
		t.Fatal(published)
	}
	input, err := io.ReadAll(run.seedInput())
	if err != nil || string(input) != "1 2 2\n8111222333444555666\n3\n" {
		t.Fatalf("retry protocol %q: %v", input, err)
	}
	run.collect(3) // recover the PNG that was renamed just before the native process exited
	if !reflect.DeepEqual(published, []int64{1, 8111222333444555666}) || stopped {
		t.Fatal(published, run.err)
	}
	if err := os.WriteFile(filepath.Join(staging, "2.png"), []byte("incomplete"), 0600); err != nil {
		t.Fatal(err)
	}
	run.notice("WILDIMAGE_SAVED 2")
	if !stopped || run.err == nil || len(published) != 2 {
		t.Fatalf("invalid partial accepted: %v", run.err)
	}
}

func TestEditedSeriesCollisionDuringComposition(t *testing.T) {
	dst, staging := t.TempDir(), t.TempDir()
	final := filepath.Join(dst, "one.png")
	run := &imageSeriesRun{
		plan: &ImageSeries{Outputs: []SeriesOutput{{"one.png", 1}}, Publish: func(int, Result) error {
			t.Fatal("published a colliding result")
			return nil
		}},
		staging: staging, destination: dst, width: 64, height: 64,
		compose: func(img image.Image, output string) (image.Point, error) {
			// Simulate another export winning while the mask is being composed.
			if err := os.WriteFile(final, []byte("other complete export"), 0600); err != nil {
				return image.Point{}, err
			}
			return img.Bounds().Size(), os.WriteFile(output, []byte("composed"), 0600)
		},
	}
	staged := filepath.Join(staging, "0.png")
	f, err := os.Create(staged)
	if err != nil {
		t.Fatal(err)
	}
	err = png.Encode(f, image.NewGray(image.Rect(0, 0, 64, 64)))
	if closeErr := f.Close(); closeErr != nil || err != nil {
		t.Fatal(closeErr, err)
	}
	if err := run.publish(staged); err == nil {
		t.Fatal("expected publication to fail")
	}
	data, err := os.ReadFile(final)
	if err != nil || string(data) != "other complete export" {
		t.Fatalf("lost concurrently published file: %q, %v", data, err)
	}
}

func TestImageSeriesBudgetsAndDestinations(t *testing.T) {
	p := Profile{Width: 1536, Height: 1024}
	if group := seriesGroupSize(p, Request{}); group < 5 || group > 32 {
		t.Fatal(group)
	}
	if seriesGroupSize(p, Request{ReferenceImages: []string{"ref.png"}}) != 1 {
		t.Fatal("seed-dependent references must remain independent")
	}
	p.Width, p.Height, p.MaxRAMMiB = 4096, 4096, 256
	if seriesGroupSize(p, Request{}) != 1 {
		t.Fatal("large canvas ignored memory budget")
	}
	first := filepath.Join(t.TempDir(), "first.png")
	for _, name := range []string{"../x.png", "FIRST.png", "other.txt", "x:y.png"} {
		plan := ImageSeries{Outputs: []SeriesOutput{{"first.png", 3}, {name, 4}}, Publish: func(int, Result) error { return nil }}
		if err := plan.validate(first, 3); err == nil || !strings.Contains(err.Error(), "output") {
			t.Fatal(name, err)
		}
	}
}

func TestQwenStreamGroupBudget(t *testing.T) {
	p := Profile{ModelID: OmniFP8RecipeID, Width: 1536, Height: 1024}
	legacy := seriesGroupSize(p, Request{})
	if legacy != 5 || qwenStreamGroupSize(p, Request{}, legacy) != 12 {
		t.Fatal("unexpected landscape group size")
	}
	if qwenStreamGroupSize(p, Request{ReferenceImages: []string{"ref.png"}}, 1) != 1 {
		t.Fatal("seed-dependent references grouped")
	}
	p.MaxRAMMiB = 256
	if qwenStreamGroupSize(p, Request{}, 1) != 1 {
		t.Fatal("tight RAM budget ignored")
	}
	p.ModelID = "other"
	if qwenStreamGroupSize(p, Request{}, 2) != 2 {
		t.Fatal("unknown model group changed")
	}
	s := imageSeriesRun{plan: &ImageSeries{Outputs: make([]SeriesOutput, 8)}, group: 12, legacyGroup: 5}
	b, err := io.ReadAll(s.seedInput())
	if err != nil || !strings.HasPrefix(string(b), "0 8 5\n") {
		t.Fatal(string(b), err)
	}
	s.group = 2
	b, err = io.ReadAll(s.seedInput())
	if err != nil || !strings.HasPrefix(string(b), "0 8 2\n") {
		t.Fatal(string(b), err)
	}
}

func TestOmniTurboReferenceSeriesBudget(t *testing.T) {
	p := DefaultProfile(OmniFP8RecipeID)
	p.Width, p.Height = 1536, 1024
	turbo := LoRA{Scale: 1, Preset: omniTurboPreset}
	p.LoRAs = []LoRA{turbo, {Scale: 0}}
	r := Request{ReferenceImages: []string{"ref.png"}}
	for env, want := range map[string]int{"": 2, "0": 1, "1": 1, "2": 2, "3": 3, "32": 1, "bad": 1} {
		t.Setenv("WILDIMAGE_QWEN_REFERENCE_GROUP", env)
		if got := qwenStreamGroupSize(p, r, 1); got != want {
			t.Fatalf("group %q: got %d, want %d", env, got, want)
		}
	}
	t.Setenv("WILDIMAGE_QWEN_REFERENCE_GROUP", "3")
	r.ReferenceImages = append(r.ReferenceImages, "second.png")
	p.MaxRAMMiB = 1280 // 80 MiB raster budget, 36 MiB per image
	if qwenStreamGroupSize(p, r, 1) != 2 {
		t.Fatal("two references should fit two trajectories")
	}
	for name, change := range map[string]func(*Profile, *Request){
		"model":      func(p *Profile, _ *Request) { p.ModelID = MiniMaxH3RecipeID },
		"base":       func(p *Profile, _ *Request) { p.LoRAs = nil },
		"other":      func(p *Profile, _ *Request) { p.LoRAs = []LoRA{{Scale: 1}} },
		"mixed":      func(p *Profile, _ *Request) { p.LoRAs = []LoRA{turbo, {Scale: .5}} },
		"budget":     func(p *Profile, _ *Request) { p.MaxRAMMiB = 1024 },
		"writer":     func(p *Profile, _ *Request) { p.MaxRAMMiB, p.Width, p.Height = 0, 2048, 2048 },
		"unstaged":   func(p *Profile, _ *Request) { p.StageComponents = false },
		"tiled":      func(p *Profile, _ *Request) { p.VAETiling = true },
		"cpu":        func(_ *Profile, r *Request) { r.CPUOnly = true },
		"mask":       func(_ *Profile, r *Request) { r.Inpaint = &InpaintMask{} },
		"references": func(_ *Profile, r *Request) { r.ReferenceImages = []string{"a", "b", "c"} },
	} {
		pp, rr := p, r
		change(&pp, &rr)
		if qwenStreamGroupSize(pp, rr, 1) != 1 {
			t.Errorf("unsafe reference grouping for %s", name)
		}
	}
}

func BenchmarkFirstImagePromptSeriesRead(b *testing.B) {
	text := strings.Repeat("uma paisagem; mountains 山\n", 120)
	plan := ImageSeries{Prompts: make([]SeriesPrompt, 1000), Outputs: make([]SeriesOutput, 1000)}
	for i := range plan.Outputs {
		plan.Outputs[i].Seed = int64(i)
		plan.Prompts[i] = SeriesPrompt{Prompt: text, Steps: 8, CFGScale: 1}
	}
	run := imageSeriesRun{plan: &plan, group: 1}
	buf := make([]byte, 32768)
	b.ReportAllocs()
	for b.Loop() {
		if _, err := io.ReadFull(run.seedInput(), buf); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkPromptReferenceFirstRead(b *testing.B) {
	text := "<image1> " + strings.Repeat("uma paisagem; mountains 山\n", 120)
	plan := ImageSeries{Prompts: make([]SeriesPrompt, 1000), Outputs: make([]SeriesOutput, 1000)}
	for i := range plan.Outputs {
		plan.Outputs[i].Seed = int64(i)
		plan.Prompts[i] = SeriesPrompt{Prompt: text, Steps: 8, CFGScale: 1}
	}
	for _, mode := range []string{"Eager", "Lazy"} {
		b.Run(mode, func(b *testing.B) {
			var buf [32768]byte
			b.ReportAllocs()
			for b.Loop() {
				p := plan
				p.Prompts, p.Outputs = slices.Clone(p.Prompts), slices.Clone(p.Outputs)
				run := imageSeriesRun{plan: &p, group: 1}
				if mode == "Eager" {
					for i := range p.Prompts {
						item := &p.Prompts[i]
						item.Prompt, item.NegativePrompt = formatReferencePrompts("<Picture %d>", 1, item.Prompt, item.NegativePrompt)
					}
				} else {
					run.referenceFormat, run.referenceCount = "<Picture %d>", 1
				}
				if _, err := io.ReadFull(run.seedInput(), buf[:]); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestValidateRequestChecksEverySeriesPrompt(t *testing.T) {
	p := testProfile(t, t.TempDir())
	valid := SeriesPrompt{Prompt: "first", Steps: p.Steps, CFGScale: p.CFGScale}
	plan := &ImageSeries{Outputs: []SeriesOutput{{"a.png", 1}, {"b.png", 2}}, Prompts: []SeriesPrompt{valid, valid}}
	req := Request{Prompt: valid.Prompt, Series: plan, Seed: 1}
	for _, item := range []SeriesPrompt{
		{Prompt: " ", Steps: p.Steps},
		{Prompt: "second", NegativePrompt: "bad\x00text", Steps: p.Steps},
		{Prompt: "second", Steps: p.Steps, CFGScale: math.NaN()},
		{Prompt: "second", Steps: 101},
		{Prompt: "second", Steps: p.Steps + 1}, // incompatible shared sigma schedule
	} {
		plan.Prompts[1] = item
		if err := ValidateRequest(p, req); err == nil || !strings.Contains(err.Error(), "image 2") {
			t.Fatalf("second item %+v: %v", item, err)
		}
	}
	p.Sigmas = ""
	if err := ValidateRequest(p, req); err != nil {
		t.Fatalf("independent steps should work without fixed sigmas: %v", err)
	}
}

func TestImagePromptSeriesWireResumesWithCorrectSettings(t *testing.T) {
	plan := &ImageSeries{Outputs: []SeriesOutput{{"one.png", 1}, {"two.png", 9007199254741099}},
		Prompts: []SeriesPrompt{{Prompt: "first", Steps: 6, CFGScale: 1}, {Prompt: "segunda\n\"cena\" 山", NegativePrompt: "x\ny", Steps: 12, CFGScale: 2.5}}}
	run := imageSeriesRun{plan: plan, next: 1, group: 1}
	data, err := io.ReadAll(run.seedInput())
	if err != nil {
		t.Fatal(err)
	}
	header, line, _ := strings.Cut(strings.TrimSpace(string(data)), "\n")
	var fields []json.RawMessage
	if header != "1 1 1" || json.Unmarshal([]byte(line), &fields) != nil || len(fields) != 5 || string(fields[0]) != "9007199254741099" || string(fields[3]) != "12" || string(fields[4]) != "2.5" {
		t.Fatalf("incorrect wire payload %s", data)
	}
	var prompt string
	if json.Unmarshal(fields[1], &prompt) != nil || prompt != plan.Prompts[1].Prompt {
		t.Fatal(prompt)
	}
}

func TestImagePromptSeriesFormatsReferencesOnDemandAcrossRetries(t *testing.T) {
	item := SeriesPrompt{Prompt: "apply <image2> to <image1>", NegativePrompt: "<image1>, <image3>", Steps: 8, CFGScale: 1}
	plan := &ImageSeries{Outputs: []SeriesOutput{{"one.png", 1}, {"two.png", 2}}, Prompts: []SeriesPrompt{item, item}}
	run := imageSeriesRun{plan: plan, next: 1, group: 1, referenceFormat: "<Picture %d>", referenceCount: 2}
	for range 2 {
		data, err := io.ReadAll(run.seedInput())
		if err != nil {
			t.Fatal(err)
		}
		header, line, _ := strings.Cut(string(data), "\n")
		var fields []json.RawMessage
		var prompt, negative string
		if header != "1 1 1" || json.Unmarshal([]byte(line), &fields) != nil || len(fields) != 5 ||
			json.Unmarshal(fields[1], &prompt) != nil || json.Unmarshal(fields[2], &negative) != nil ||
			prompt != "apply <Picture 2> to <Picture 1>" || negative != "<Picture 1>, <image3>" {
			t.Fatalf("unexpected reference translation %s", data)
		}
		if plan.Prompts[0] != item || plan.Prompts[1] != item {
			t.Fatal("reader rewrote the original batch")
		}
	}
}

func TestImagePromptSeriesInputIsIndependentOfPublication(t *testing.T) {
	plan := &ImageSeries{}
	for i := 0; i < 150; i++ {
		plan.Outputs = append(plan.Outputs, SeriesOutput{Seed: int64(i)})
		plan.Prompts = append(plan.Prompts, SeriesPrompt{Prompt: strings.Repeat(fmt.Sprint(i, "\n山"), 90), Steps: 8, CFGScale: 1})
	}
	run := imageSeriesRun{plan: plan, next: 12, group: 1}
	reader := run.seedInput()
	run.next = 42 // The reader may still be writing the previous process's input.
	var want strings.Builder
	fmt.Fprintln(&want, 12, 138, 1)
	enc := json.NewEncoder(&want)
	for i := 12; i < len(plan.Prompts); i++ {
		p := plan.Prompts[i]
		if err := enc.Encode([5]any{plan.Outputs[i].Seed, p.Prompt, p.NegativePrompt, p.Steps, p.CFGScale}); err != nil {
			t.Fatal(err)
		}
	}
	got, err := io.ReadAll(reader)
	if err != nil || string(got) != want.String() {
		t.Fatalf("incorrect remaining prompt stream (%d bytes), err=%v", len(got), err)
	}
}
