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
