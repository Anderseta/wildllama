package imagegen

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"
)

func referenceBenchmarkModels(b *testing.B) (safe, gguf string) {
	const count = 2048
	names := make([]string, count)
	tensors := make([]fixtureTensor, count)
	for i := range names {
		names[i] = fmt.Sprintf("model.diffusion_model.transformer_blocks.%d.attn.to_q.weight", i)
		tensors[i] = fixtureTensor{names[i], "F32", []int64{1}, make([]byte, 4)}
	}
	safe = filepath.Join(b.TempDir(), "model.safetensors")
	writeSafeFixture(b, safe, tensors)
	gguf, _ = writeGGUFTensorFixture(b, append(names, "video_patch_proj.weight", "condition_proj.weight"))
	return safe, gguf
}

func BenchmarkImageSeriesAdmission(b *testing.B) {
	base := filepath.Join(b.TempDir(), "fixture.gguf")
	putModel(b, base, modelBytes())
	p := Profile{ModelID: OmniFP8RecipeID, DiffusionModel: base, VAE: base, TextEncoder: base,
		Width: 1024, Height: 1024, Steps: 8, Sampler: "euler", CFGScale: 1, Sigmas: omniTurboSigmas(1024, 1024, 8)}
	for _, count := range []int{10, MaxImageSeries} {
		b.Run(fmt.Sprint(count), func(b *testing.B) {
			r := Request{Prompt: "Lago azul", Series: &ImageSeries{Prompts: make([]SeriesPrompt, count), Outputs: make([]SeriesOutput, count)}}
			for i := range r.Series.Prompts {
				r.Series.Prompts[i] = SeriesPrompt{Steps: 8, CFGScale: 1, Prompt: fmt.Sprintf("Tomada %d. ", i) + strings.Repeat("Água azul, nuvens e céu. ", 50), NegativePrompt: "Desfocado"}
			}
			b.ReportAllocs()
			for b.Loop() {
				if err := ValidateRequest(p, r); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkReferenceAdapterAcrossRuns(b *testing.B) {
	safe, gguf := referenceBenchmarkModels(b)
	// The NTFS change-time guard conservatively bypasses very recent files.
	time.Sleep(1100 * time.Millisecond)
	for _, tc := range []struct{ format, path, want string }{
		{"safetensors", safe, "<image1>"}, {"GGUF", gguf, "<Picture 1>"},
	} {
		b.Run(tc.format, func(b *testing.B) {
			p := Profile{DiffusionModel: tc.path}
			for b.Loop() {
				got, _ := p.withReferenceProbe().runnerReferencePrompts(1, "<image1>", "")
				if got != tc.want {
					b.Fatal(got)
				}
			}
		})
	}
}

// Rotate through more diffusion models than the small uninspected-file
// probe cache holds. A catalog inspection has already validated each header.
func BenchmarkReferenceAfterInspection(b *testing.B) {
	safe, gguf := referenceBenchmarkModels(b)
	for _, tc := range []struct{ format, path, want string }{
		{"safetensors", safe, "<image1>"}, {"GGUF", gguf, "<Picture 1>"},
	} {
		b.Run(tc.format, func(b *testing.B) {
			data, err := os.ReadFile(tc.path)
			if err != nil {
				b.Fatal(err)
			}
			paths := make([]string, len(referenceProbes.recent)+1)
			for i := range paths {
				paths[i] = filepath.Join(b.TempDir(), filepath.Base(tc.path))
				putModel(b, paths[i], data)
			}
			time.Sleep(1100 * time.Millisecond)
			for _, path := range paths {
				got, err := InspectLocalComponent(path, "diffusion_model")
				if err != nil || got.Compatibility != "supported" {
					b.Fatal(got, err)
				}
			}
			b.ReportAllocs()
			i := 0
			for b.Loop() {
				p := Profile{DiffusionModel: paths[i]}
				got, _ := p.withReferenceProbe().runnerReferencePrompts(1, "<image1>", "")
				if got != tc.want {
					b.Fatal(got)
				}
				i = (i + 1) % len(paths)
			}
		})
	}
}

func BenchmarkVerifiedEncoderConditioning(b *testing.B) {
	data := make([]byte, 32<<20)
	path := filepath.Join(b.TempDir(), "encoder.gguf")
	putModel(b, path, data)
	want := digest(data)
	time.Sleep(1100 * time.Millisecond)
	var hashed int64
	for b.Loop() {
		forgetConditioningDigest(path)
		if err := VerifyComponentFile(b.Context(), path, int64(len(data)), want, nil); err != nil {
			b.Fatal(err)
		}
		got, err := conditioningFileIdentity(b.Context(), path, true, func(done, total int64) {
			if done == total {
				hashed += done
			}
		})
		if err != nil || got != want {
			b.Fatal(got, err)
		}
	}
	b.ReportMetric(float64(hashed)/float64(b.N), "rehashed-B/op")
}

// Repeated inventory scans visit the same files in directory order.
func BenchmarkLoRALibraryScan(b *testing.B) {
	dir := b.TempDir()
	var pairs []fixtureTensor
	for i := range 64 {
		name := fmt.Sprintf("transformer_blocks.%d.attn.to_q", i)
		pairs = append(pairs,
			fixtureTensor{name + ".lora_A.weight", "BF16", []int64{2, 4}, make([]byte, 16)},
			fixtureTensor{name + ".lora_B.weight", "BF16", []int64{4, 2}, make([]byte, 16)})
	}
	const count = 80
	for i := range count {
		id := fmt.Sprintf("%064x", i)
		folder := filepath.Join(dir, "loras", id)
		path := filepath.Join(folder, "adapter.safetensors")
		writeSafeFixture(b, path, pairs)
		info, err := os.Stat(path)
		if err != nil {
			b.Fatal(err)
		}
		record, err := json.Marshal(LoRAAsset{ID: id, SHA256: id, Filename: "test.safetensors", Path: path, Size: info.Size()})
		if err != nil {
			b.Fatal(err)
		}
		putModel(b, filepath.Join(folder, loraManifestName), record)
	}
	// Wait out the conservative NTFS stamp guard before warming the cache.
	time.Sleep(1100 * time.Millisecond)
	scan := func() {
		library, err := LoRALibrary(dir)
		if err != nil || len(library) != count {
			b.Fatalf("got %d adapters: %v", len(library), err)
		}
		for _, c := range library {
			if !c.Ready {
				b.Fatal(c.Error)
			}
		}
	}
	scan()
	for b.Loop() {
		scan()
	}
}

// Set WILDLLAMA_BENCH_ENCODER to measure repeated validation of an installed encoder.
func BenchmarkInspectInstalledEncoder(b *testing.B) {
	path := os.Getenv("WILDLLAMA_BENCH_ENCODER")
	if path == "" {
		b.Skip("supply a local encoder")
	}
	first, err := InspectLocalComponent(path, "text_encoder")
	if err != nil || first.Compatibility != "supported" || first.TensorCount == 0 {
		b.Fatal(first, err)
	}
	b.ReportAllocs()
	for b.Loop() {
		got, err := InspectLocalComponent(path, "text_encoder")
		if err != nil || got.TensorCount != first.TensorCount || got.SupportsEditing != first.SupportsEditing {
			b.Fatal(got, err)
		}
	}
}

func BenchmarkInstalledImageRunnerStatus(b *testing.B) {
	path := os.Getenv("WILDLLAMA_BENCH_IMAGE_RUNNER")
	if path == "" {
		b.Skip("supply a pinned image runner")
	}
	b.ReportAllocs()
	for b.Loop() {
		status := (&Engine{config: Config{RunnerPath: path}}).Status()
		if !status.Ready {
			b.Fatal(status.Error)
		}
	}
}

func BenchmarkImageRunnerEnvironment(b *testing.B) {
	// Exercise the cost of forwarding ordinary process settings and long paths.
	for i := range 32 {
		b.Setenv(fmt.Sprintf("WILDLLAMA_BENCH_EXTRA_%d", i), strings.Repeat("CasedValue/", 12))
	}
	dir := b.TempDir()
	cfg := Config{WorkDir: dir, RunnerPath: filepath.Join(dir, "sd-cli")}
	b.ReportAllocs()
	for b.Loop() {
		if !slices.Contains(isolatedEnvironment(cfg, dir), "TEMP="+dir) {
			b.Fatal("missing job TEMP")
		}
	}
}
