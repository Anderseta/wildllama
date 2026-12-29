package llm

import (
	"context"
	"fmt"
	"io"
	"strings"
	"testing"

	"github.com/ollama/ollama/ml"
)

func BenchmarkMoEPlacementSnapshot(b *testing.B) {
	runner, w := kvRuntimeFixture()
	_, _ = io.WriteString(w, "moe_ram: host weight budget = 48318382080 bytes\n"+
		"load_tensors: CUDA0 model buffer size = 4612.00 MiB\n"+
		"load_tensors: CPU_Mapped model buffer size = 27136.00 MiB\n"+
		"llama_context: constructing llama_context\n"+
		"impl: CUDA0 MoE cache size = 5376.00 MiB for 27136.00 MiB of host experts\n"+
		"llama_kv_cache: CUDA0 KV buffer size = 512.00 MiB\n"+
		"llama_kv_cache: CPU KV buffer size = 64.00 MiB\n"+
		"llama_memory_recurrent: CUDA0 RS buffer size = 128.00 MiB\n"+
		"operator (): creating indexer KV cache, size = 131072 cells\n"+
		"llama_kv_cache: CUDA0 KV buffer size = 128.00 MiB\n"+
		"sched_reserve: CUDA0 compute buffer size = 288.00 MiB\n"+
		"common_speculative_init_result: loading draft model 'draft'\n"+
		"load_tensors: CUDA0 model buffer size = 768.00 MiB\n"+
		"llama_context: constructing llama_context\n"+
		"llama_kv_cache: CUDA0 KV buffer size = 64.00 MiB\n"+
		"srv llama_server: model loaded\n"+
		"wildllama_activity "+`{"kind":"kv_memory","scope":"target","gpu_bytes":1073741824,"host_bytes":134217728,"capacity_bytes":2147483648}`+"\n")
	b.ReportAllocs()
	for b.Loop() {
		total, gpu := runner.MemorySize()
		snapshot := runner.RuntimeMemory()
		if gpu != 12260<<20 || total != gpu+27264<<20 || snapshot.AllocatedVRAMBytes != gpu || snapshot.GPU.KVBytes != 704<<20 {
			b.Fatalf("unexpected placement %d/%d %+v", total>>20, gpu>>20, snapshot)
		}
	}
}

func TestMemoryAccountingReplacesContextWorkspaces(t *testing.T) {
	const mib = 1 << 20
	for _, tc := range []struct {
		name, replacement string
	}{
		{"explicit", "llama_context: constructing llama_context\n"},
		{"legacy recurrent", "load_tensors: CUDA0 model buffer size = 256.00 MiB\n"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			runner, w := kvRuntimeFixture()
			_, _ = io.WriteString(w, "load_tensors: CUDA0 model buffer size = 256.00 MiB\n"+
				"llama_memory_recurrent: CPU RS buffer size = 128.00 MiB\n"+
				"sched_reserve: CPU compute buffer size = 64.00 MiB\n"+
				"llama_context: CUDA0 output buffer size = 12.00 MiB\n"+
				"wildllama_mmproj state=loading\n"+
				"reserve_compute_meta: CPU compute buffer size = 24.00 MiB\n"+
				"wildllama_mmproj state=loaded\n")
			if total, gpu := runner.MemorySize(); total != (256+128+64+12+24)*mib || gpu != (256+12)*mib {
				t.Fatalf("probe: %d/%d MiB", total/mib, gpu/mib)
			}
			_, _ = io.WriteString(w, tc.replacement+
				"load_tensors: offloaded 5/5 layers to GPU\n"+
				"llama_memory_recurrent: CUDA0 RS buffer size = 128.00 MiB\n"+
				"sched_reserve: CUDA0 compute buffer size = 80.00 MiB\n"+
				"llama_context: CPU output buffer size = 16.00 MiB\n")
			got := runner.RuntimeMemory()
			if got.Placement != "gpu" || got.Host.RecurrentBytes != 0 || got.Host.ComputeBytes != 24*mib ||
				got.GPU.OutputBytes != 0 || got.Host.OutputBytes != 16*mib || got.GPU.ComputeBytes != 80*mib {
				t.Fatalf("replacement: %+v", got)
			}
			// Fully offloaded targets do not bill host I/O as weight RAM.
			if total, gpu := runner.MemorySize(); gpu != (256+128+80)*mib || total != gpu+24*mib {
				t.Fatalf("replacement: %d/%d MiB", total/mib, gpu/mib)
			}
		})
	}
}

func TestMemoryAccountingReplacesRefittedWeights(t *testing.T) {
	const mib = 1 << 20
	runner, w := kvRuntimeFixture()
	runner.gpus = []ml.DeviceInfo{{Name: "CUDA0"}, {Name: "CUDA1"}}
	_, _ = io.WriteString(w, "load_tensors: CUDA0 model buffer size = 512.00 MiB\n"+
		"load_tensors: CPU_Mapped model buffer size = 1024.00 MiB\n"+
		"llama_kv_cache: CUDA0 KV buffer size = 32.00 MiB\n"+
		"wildllama_mmproj state=loading\n"+
		"load_tensors: CPU model buffer size = 16.00 MiB\n"+
		"wildllama_mmproj state=loaded\n")
	// Only a new weight load retires the old mappings. Recreating the
	// context on the same model must retain its weights.
	_, _ = io.WriteString(w, "llama_context: constructing llama_context\n"+
		"llama_memory_recurrent: CUDA0 RS buffer size = 24.00 MiB\n")
	if total, gpu := runner.MemorySize(); total != (512+1024+16+24)*mib || gpu != (512+24)*mib {
		t.Fatalf("context-only reset: %d/%d MiB", total/mib, gpu/mib)
	}
	_, _ = io.WriteString(w, "load_tensors: CUDA1 model buffer size = 1500.00 MiB\n"+
		"load_tensors: CPU model buffer size = 36.00 MiB\n"+
		"llama_kv_cache: CUDA1 KV buffer size = 8.00 MiB\n")
	if total, gpu := runner.MemorySize(); total != (1500+36+16+8)*mib || gpu != (1500+8)*mib {
		t.Fatalf("refitted weights: %d/%d MiB", total/mib, gpu/mib)
	}
	if got := runner.RuntimeMemory(); got.Host.WeightsBytes != (36+16)*mib || got.GPU.WeightsBytes != 1500*mib {
		t.Fatalf("stale probe weights: %+v", got)
	}
	if devices := runner.GetDeviceInfos(t.Context()); len(devices) != 1 || devices[0].Name != "CUDA1" {
		t.Fatalf("obsolete device after refit: %+v", devices)
	}
}

func TestMemoryAccountingRefitWithoutKV(t *testing.T) {
	// Whole-prompt models can finish a fit probe without a KV or RS bank.
	// The real load may move weights and workspace to a different device.
	for _, tc := range []struct{ component, kind string }{
		{"sched_reserve", "compute"}, {"llama_context", "output"},
	} {
		t.Run(tc.kind, func(t *testing.T) {
			runner, w := kvRuntimeFixture()
			runner.gpus = []ml.DeviceInfo{{Name: "CUDA0"}, {Name: "CUDA1"}}
			for _, device := range []string{"CUDA0", "CUDA1"} {
				fmt.Fprintf(w, "load_tensors: %s model buffer size = 256.00 MiB\n", device)
				fmt.Fprintf(w, "%s: %s %s buffer size = 32.00 MiB\n", tc.component, device, tc.kind)
			}
			if total, gpu := runner.MemorySize(); total != 288<<20 || gpu != total {
				t.Fatalf("stale probe allocations: %d/%d MiB", total>>20, gpu>>20)
			}
			if devices := runner.GetDeviceInfos(t.Context()); len(devices) != 1 || devices[0].Name != "CUDA1" {
				t.Fatalf("obsolete device after refit: %+v", devices)
			}
		})
	}
}

func TestMemoryAccountingDelayedGrowthAndReset(t *testing.T) {
	runner, w := kvRuntimeFixture()
	_, _ = io.WriteString(w, "llama_kv_cache: CUDA0 KV buffer size = 32.00 MiB\n")
	if got := runner.RuntimeMemory(); got.KVGrowthObserved || got.KVCapacityBytes != 32<<20 {
		t.Fatalf("initial snapshot: %+v", got)
	}
	_, _ = io.WriteString(w, "KV growth: 2048 initial cells, 65536 logical cells, 1024.00 MiB virtual capacity\n")
	if got := runner.RuntimeMemory(); !got.KVGrowthObserved || got.KVCapacityBytes != 1024<<20 || got.GPU.KVBytes != 32<<20 {
		t.Fatalf("delayed capacity: %+v", got)
	}
	runner.resetLoadAccounting()
	if got := runner.RuntimeMemory(); got.KVGrowthObserved || got.KVCapacityBytes != 0 || got.GPU.KVBytes != 0 {
		t.Fatalf("stale snapshot after restart: %+v", got)
	}
}

func TestMemoryAccountingTargetRefitAfterDraft(t *testing.T) {
	const target = "load_tensors: CUDA0 model buffer size = 512.00 MiB\n" +
		"llama_kv_cache: CUDA0 KV buffer size = 64.00 MiB\n" +
		"wildllama_activity " + `{"kind":"kv_memory","scope":"target","gpu_bytes":33554432,"host_bytes":0,"capacity_bytes":67108864}` + "\n"
	const draft = "common_speculative_init_result: loading draft model 'd'\n" +
		"load_tensors: CUDA0 model buffer size = 64.00 MiB\n" +
		"llama_kv_cache: CUDA0 KV buffer size = 8.00 MiB\n"
	for name, end := range map[string]string{
		"attached": "srv load_model: speculative decoding context initialized\n",
		"failed":   "common_speculative_init_result: failed to load draft model, 'd'\n",
	} {
		t.Run(name, func(t *testing.T) {
			runner, w := kvRuntimeFixture()
			_, _ = io.WriteString(w, target+draft+end)
			if got := runner.RuntimeMemory(); got.KVCommitted == nil || got.GPU.WeightsBytes < 512<<20 {
				t.Fatalf("draft disturbed target: %+v", got)
			}
			// The new target omits both the old device and the explicit
			// construction line, as on the legacy refit path.
			_, _ = io.WriteString(w, "load_tensors: CUDA1 model buffer size = 256.00 MiB\n"+
				"llama_kv_cache: CUDA1 KV buffer size = 16.00 MiB\n")
			if got := runner.RuntimeMemory(); got.KVCommitted != nil || got.GPU.WeightsBytes != 256<<20 || got.GPU.KVBytes != 16<<20 || got.AllocatedVRAMBytes != 272<<20 {
				t.Fatalf("refit retained stale target or draft: %+v", got)
			}
		})
	}
}

func TestMoESlidingWindowBanks(t *testing.T) {
	const mib = 1 << 20
	const full = "llama_kv_cache_iswa: creating non-SWA KV cache, size = 65536 cells\n"
	const window = "llama_kv_cache_iswa: creating     SWA KV cache, size = 2560 cells\n"
	const begin = "llama_context: constructing llama_context\n"
	const draft = "common_speculative_init_result: loading draft model 'dflash'\n"
	const ready = "srv load_model: speculative decoding context initialized\n"
	const snapshot = "llama_kv_cache: CUDA0 KV buffer size = 20.00 MiB\n"
	const transcript = "load_tensors: CUDA0 model buffer size = 200.00 MiB\n" + begin +
		"impl: CUDA0 MoE cache size = 32.00 MiB for 8192.00 MiB of host experts\n" +
		full + snapshot + "KV growth: 2048 initial cells, 65536 logical cells, 80.00 MiB virtual capacity\n" +
		window + snapshot + snapshot + "llama_kv_cache: CPU KV buffer size = 10.00 MiB\n" +
		draft + begin + full + snapshot + window + snapshot + ready
	for _, step := range []int{1, 21, len(transcript)} {
		runner, w := kvRuntimeFixture()
		for range 2 {
			for at := 0; at < len(transcript); at += step {
				_, _ = io.WriteString(w, transcript[at:min(at+step, len(transcript))])
			}
			got := runner.RuntimeMemory()
			if got.GPU.KVBytes != 80*mib || got.Host.KVBytes != 10*mib || got.KVCapacityBytes != 150*mib {
				t.Fatalf("width %d: %+v", step, got)
			}
			if total, gpu := runner.MemorySize(); total != 322*mib || gpu != 312*mib {
				t.Fatalf("width %d: %d/%d", step, total/mib, gpu/mib)
			}
		}
		_, _ = io.WriteString(w, "wildllama_activity {\"kind\":\"kv_memory\",\"scope\":\"target\",\"gpu_bytes\":10485760,\"host_bytes\":0,\"capacity_bytes\":104857600}\n")
		if total, gpu := runner.MemorySize(); gpu != 282*mib || total != gpu {
			t.Fatalf("target commitment lost draft or counted SWA twice: %d/%d", total/mib, gpu/mib)
		}
		_, _ = io.WriteString(w, begin+snapshot)
		if total, gpu := runner.MemorySize(); gpu != 220*mib || total != gpu {
			t.Fatalf("old banks survived replacement: %d/%d", total/mib, gpu/mib)
		}
	}
}

func TestManagedExpertReplaceDraft(t *testing.T) {
	const mib = 1 << 20
	runner, w := kvRuntimeFixture()
	const start = "common_speculative_init_result: loading draft model 'external'\n"
	const ready = "srv load_model: speculative decoding context initialized\n"
	_, _ = io.WriteString(w, "load_tensors: CUDA0 model buffer size = 4096.00 MiB\n"+
		"llama_context: constructing llama_context\n"+
		"impl: CUDA0 MoE cache size = 2048.00 MiB for 8192.00 MiB of host experts\n"+
		"llama_kv_cache: CUDA0 KV buffer size = 128.00 MiB\n"+
		start+"moe_ram: host weight budget = 268435456 bytes\n"+
		"load_tensors: CPU_Mapped model buffer size = 512.00 MiB\n"+
		"llama_context: constructing llama_context\n"+
		"llama_kv_cache: CPU KV buffer size = 48.00 MiB\n"+
		"sched_reserve: CPU compute buffer size = 32.00 MiB\n"+ready)
	if total, gpu := runner.MemorySize(); gpu != 6272*mib || total != gpu+336*mib {
		t.Fatalf("initial draft: %d/%d", total/mib, gpu/mib)
	}
	_, _ = io.WriteString(w, start+"load_tensors: CUDA0 model buffer size = 320.00 MiB\n"+
		"llama_context: constructing llama_context\n"+
		"llama_kv_cache: CUDA0 KV buffer size = 8.00 MiB\n"+ready)
	if total, gpu := runner.MemorySize(); gpu != 6600*mib || total != gpu {
		t.Fatalf("replacement retained old buffers: %d/%d", total/mib, gpu/mib)
	}
	if got := runner.RuntimeMemory(); got.Host.WeightsBytes != 0 || got.Host.ComputeBytes != 0 || got.GPU.KVBytes != 136*mib {
		t.Fatalf("wrong replacement: %+v", got)
	}
}

func TestManagedExpertFailedDraft(t *testing.T) {
	runner, w := kvRuntimeFixture()
	_, _ = io.WriteString(w, "load_tensors: CUDA0 model buffer size = 256.00 MiB\n"+
		"common_speculative_init_result: loading draft model 'aux'\n"+
		"moe_ram: host weight budget = 67108864 bytes\n"+
		"load_tensors: CPU_Mapped model buffer size = 128.00 MiB\n"+
		"common_speculative_init_result: failed to load draft model, 'aux'\n"+
		"llama_kv_cache: CUDA0 KV buffer size = 8.00 MiB\n")
	if total, gpu := runner.MemorySize(); total != 264<<20 || gpu != total || w.draftLoading || w.draftWeightLimit != 0 {
		t.Fatalf("failed draft retained: %d/%d", total, gpu)
	}
}

func TestManagedExpertRangeFraming(t *testing.T) {
	input := "moe_ram: host weight budget = 48318382080 bytes\n" +
		"0.03.312.233 I load_tensors:   CPU_Mapped model buffer size =   128.50 MiB\r\n" +
		"load_tensors: CPU_Mapped  model buffer size  = 0.25 MiB\n" +
		"load_tensors: CPU_Mapped model buffer size = 3.00 MiB\n" +
		"other: load_tensors: CPU_Mapped model buffer size = 200.00 MiB\n" +
		"load_tensors: CPU_Mapped model buffer size = NaN MiB\n" +
		"load_tensors: CUDA0 model buffer size = 256.00 MiB\n"
	for _, width := range []int{1, 7, 63, len(input)} {
		runner, w := kvRuntimeFixture()
		for start := 0; start < len(input); start += width {
			_, _ = io.WriteString(w, input[start:min(len(input), start+width)])
		}
		if total, gpu := runner.MemorySize(); gpu != 256<<20 || total != gpu+131<<20+768<<10 {
			t.Fatalf("width %d, got %d/%d", width, total, gpu)
		}
	}
}

func BenchmarkMoEManagedRanges(b *testing.B) {
	runner, w := kvRuntimeFixture()
	lines := []byte("moe_ram: host weight budget = 48318382080 bytes\n" +
		"load_tensors: CUDA0 model buffer size = 5880.00 MiB\n" +
		strings.Repeat("0.03.312.233 I load_tensors:   CPU_Mapped model buffer size = 128.00 MiB\n", 256))
	b.ReportAllocs()
	for b.Loop() {
		_, _ = w.Write(lines)
	}
	if total, gpu := runner.MemorySize(); total != (32768+5880)<<20 || gpu != 5880<<20 {
		b.Fatal("incorrect totals")
	}
}

func TestMemoryAccountingFlashCachesAndAutoGrowth(t *testing.T) {
	const mib = uint64(1024 * 1024)
	for _, step := range []int{1, 37, 32768} {
		t.Run(fmt.Sprintf("pipe_chunk_%d", step), func(t *testing.T) {
			runner := &llamaServerRunner{gpus: []ml.DeviceInfo{{Name: "CUDA0"}}}
			w := &memoryParsingWriter{runner: runner, inner: io.Discard}
			runner.output = w
			transcript := "load_tensors: CUDA0 model buffer size = 2000.00 MiB\n" +
				"llama_context: constructing llama_context\n" +
				"llama_kv_cache: CUDA0 KV buffer size = 1632.00 MiB\n" +
				"llama_memory_recurrent: CUDA0 RS buffer size = 112.00 MiB\n" +
				"operator (): creating indexer KV cache, size = 131072 cells\n" +
				"llama_kv_cache: CUDA0 KV buffer size = 408.00 MiB\n" +
				"gpu-exclusive: 1021.00 MiB bounded expert cache, 3 layouts, 144 output-row tiles\n" +
				"sched_reserve: CUDA0 compute buffer size = 278.00 MiB\n" +
				"alloc_compute_meta: CUDA0 compute buffer size = 10.00 MiB\n" +
				"sched_reserve: CUDA_Host compute buffer size = 5.00 MiB\n" +
				"gpu-exclusive: 6688.00 MiB bounded expert cache, 3 layouts, 144 output-row tiles\n" +
				"sched_reserve: CUDA0 compute buffer size = 278.00 MiB\n"
			// Re-reading a complete startup transcript must not count another
			// allocation; each cache and graph component replaces its snapshot.
			for range 2 {
				for at := 0; at < len(transcript); at += step {
					if _, err := w.Write([]byte(transcript[at:min(at+step, len(transcript))])); err != nil {
						t.Fatal(err)
					}
				}
			}
			wantGPU := uint64(2000+1632+112+408+6688+278+10) * mib
			if total, gpu := runner.MemorySize(); total != wantGPU+5*mib || gpu != wantGPU {
				t.Fatalf("memory = %d/%d, want %d/%d", total, gpu, wantGPU+5*mib, wantGPU)
			}
			if runner.vramByDevice["CUDA0"] != wantGPU || runner.memModelFileBacked != 2000*mib {
				t.Fatal("expert cache lost from device accounting or counted as mirrored model weights")
			}
			if got := runner.RuntimeMemory().GPU.WeightsBytes; got != (2000+6688)*mib {
				t.Fatalf("bounded experts missing from GPU weights: %d MiB", got/mib)
			}
		})
	}
}

func TestMemoryAccountingEqualKVAndContextReplacement(t *testing.T) {
	const mib = uint64(1024 * 1024)
	runner := &llamaServerRunner{}
	w := &memoryParsingWriter{runner: runner, inner: io.Discard}
	_, _ = w.Write([]byte("llama_context: constructing llama_context\n" +
		"llama_kv_cache: CUDA0 KV buffer size = 408.00 MiB\n" +
		"operator (): creating indexer KV cache, size = 131072 cells\n" +
		"llama_kv_cache: CUDA0 KV buffer size = 408.00 MiB\n" +
		"llama_kv_cache: CUDA0 KV buffer size = 408.00 MiB\n" +
		"gpu-exclusive: 1021.00 MiB bounded expert cache, 3 layouts, 144 output-row tiles\n" +
		"sched_reserve: CUDA0 compute buffer size = 278.00 MiB\n"))
	if runner.memGPU != (408+408+1021+278)*mib {
		t.Fatal("distinct equal-sized KV caches were merged or repeated snapshot was added twice")
	}
	_, _ = w.Write([]byte("llama_context: constructing llama_context\n" +
		"llama_kv_cache: CUDA0 KV buffer size = 100.00 MiB\n"))
	if runner.memGPU != (100+278)*mib {
		t.Fatal("new context retained stale KV/expert banks or lost the graph buffer")
	}
}

func TestMemoryAccountingNativeManagedVRAM(t *testing.T) {
	const mib = uint64(1024 * 1024)
	id := ml.DeviceID{ID: "0", Library: "CUDA"}
	status := NewStatusWriter(io.Discard)
	runner := &llamaServerRunner{
		status: status,
		gpus:   []ml.DeviceInfo{{DeviceID: id, Name: "CUDA0", TotalMemory: 16384 * mib}},
	}
	w := &memoryParsingWriter{runner: runner, inner: status}
	_, _ = w.Write([]byte("using device CUDA0 (NVIDIA GPU) (0000:01:00.0) - 15000 MiB free\n" +
		"load_tensors: CUDA0 model buffer size = 2000.00 MiB\n" +
		"load_tensors: CPU model buffer size = 128.00 MiB\n" +
		"wildllama_activity {\"kind\":\"memory\",\"stage\":\"ram\",\"memory\":{\"ram_bytes\":4096}}\n"))
	if _, gpu := runner.MemorySize(); gpu != 2000*mib {
		t.Fatal("RAM-only telemetry suppressed the legacy GPU accounting")
	}
	for _, sample := range []struct{ used, limit uint64 }{
		{12616745344, 12884901888}, // first Flash snapshot after auto growth
		{12658688384, 12884901888}, // graph pool grows during generation
		{11000 * mib, 0},           // physical-only policy still reports real bytes
		{0, 0},                     // an observed zero is not a missing snapshot
	} {
		_, _ = w.Write([]byte(fmt.Sprintf("wildllama_activity {\"kind\":\"memory\",\"stage\":\"cuda\",\"memory\":{\"vram_bytes\":%d,\"vram_limit_bytes\":%d}}\n", sample.used, sample.limit)))
		// A later RAM event must preserve the observed CUDA bytes.
		_, _ = w.Write([]byte("wildllama_activity {\"kind\":\"memory\",\"stage\":\"ram\",\"memory\":{\"ram_bytes\":8192}}\n"))
		if total, gpu := runner.MemorySize(); gpu != sample.used || total != sample.used+128*mib {
			t.Fatalf("managed snapshot double-counted/missed memory: %d/%d", total, gpu)
		}
		if got := runner.VRAMByGPU(id); got != sample.used {
			t.Fatalf("scheduler device usage = %d, want observed %d", got, sample.used)
		}
		infos := runner.GetDeviceInfos(context.Background())
		if infos[0].FreeMemory != 15000*mib-sample.used {
			t.Fatalf("scheduler free memory = %d, want %d", infos[0].FreeMemory, 15000*mib-sample.used)
		}
	}
	if runner.VRAMByGPU(ml.DeviceID{ID: "unknown", Library: "CUDA"}) != 0 {
		t.Fatal("aggregate snapshot attributed to an unrelated GPU")
	}
}

func TestDeviceRefreshSkipsMissingAllocationSamples(t *testing.T) {
	runner, writer := kvRuntimeFixture()
	runner.status = NewStatusWriter(io.Discard)
	writer.inner = runner.status
	runner.gpus = []ml.DeviceInfo{{
		DeviceID: ml.DeviceID{ID: "3", Library: "CUDA"}, Name: "CUDA3",
		TotalMemory: 8 << 30, FreeMemory: 6 << 30,
	}}
	for _, line := range []string{
		"",
		"using device CUDA0 (GPU) - 6000 MiB free\n",
		"load_tensors: CPU_Mapped model buffer size = 12288.00 MiB\n",
		"wildllama_activity {\"kind\":\"kv_memory\",\"scope\":\"target\",\"gpu_bytes\":1048576,\"host_bytes\":0,\"capacity_bytes\":2097152}\n",
	} {
		_, _ = io.WriteString(writer, line)
		if got := runner.GetDeviceInfos(t.Context()); len(got) != 0 || runner.hasParsedVRAM() {
			t.Fatalf("missing allocation data suppressed live discovery after %q: %+v", line, got)
		}
	}
	// A complete log or a native allocator sample can establish real usage.
	_, _ = io.WriteString(writer, "load_tensors: CUDA0 model buffer size = 5120.00 MiB\n")
	if got := runner.GetDeviceInfos(t.Context()); len(got) != 1 || got[0].FreeMemory != (6000-5120-1)<<20 || got[0].ID != "3" {
		t.Fatalf("renumbered GPU: %+v", got)
	}
	runner.resetLoadAccounting()
	if got := runner.GetDeviceInfos(t.Context()); len(got) != 0 {
		t.Fatalf("replacement process inherited measurements: %+v", got)
	}
	_, _ = io.WriteString(writer, "wildllama_activity {\"kind\":\"memory\",\"stage\":\"cuda\",\"memory\":{\"vram_bytes\":0}}\n")
	if got := runner.GetDeviceInfos(t.Context()); len(got) != 1 || got[0].FreeMemory != 8<<30 {
		t.Fatalf("explicit zero allocation was lost: %+v", got)
	}
}

func TestDeviceRefreshOnlyReportsMeasuredGPUs(t *testing.T) {
	runner, writer := kvRuntimeFixture()
	runner.gpus = []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "CUDA0", TotalMemory: 8 << 30},
		{DeviceID: ml.DeviceID{ID: "1", Library: "CUDA"}, Name: "CUDA1", TotalMemory: 8 << 30},
	}
	_, _ = io.WriteString(writer, "load_tensors: CUDA1 model buffer size = 5120.00 MiB\n")
	if got := runner.GetDeviceInfos(t.Context()); len(got) != 1 || got[0].ID != "1" || got[0].FreeMemory != 3<<30 {
		t.Fatalf("incomplete multi-device refresh: %+v", got)
	}
}

func TestDeviceRefreshFilteredGroup(t *testing.T) {
	for _, library := range []string{"CUDA", "ROCm"} {
		t.Run(library, func(t *testing.T) {
			runner, writer := kvRuntimeFixture()
			// Discovery removed devices 0 and 2. ml.GetDevicesEnv exposes
			// the survivors as 0 and 1 in the child, in selection order.
			runner.gpus = []ml.DeviceInfo{
				{DeviceID: ml.DeviceID{ID: "0", Library: library}, FilterID: "1", Name: library + "1", TotalMemory: 8 << 30},
				{DeviceID: ml.DeviceID{ID: "1", Library: library}, FilterID: "3", Name: library + "3", TotalMemory: 12 << 30},
			}
			fmt.Fprintf(writer, "using device %[1]s0 (GPU) - 6000 MiB free\n"+
				"using device %[1]s1 (GPU) - 9000 MiB free\n"+
				"load_tensors: %[1]s0 model buffer size = 2048.00 MiB\n"+
				"load_tensors: %[1]s1 model buffer size = 4096.00 MiB\n"+
				"llama_kv_cache: %[1]s1 KV buffer size = 128.00 MiB\n", library)
			for i, want := range []uint64{2048 << 20, 4224 << 20} {
				if got := runner.VRAMByGPU(runner.gpus[i].DeviceID); got != want {
					t.Errorf("device %d got %d bytes, want %d", i, got, want)
				}
			}
			got := runner.GetDeviceInfos(t.Context())
			if len(got) != 2 || got[0].Name != library+"1" || got[1].Name != library+"3" ||
				got[0].FreeMemory != (6000-2048)<<20 || got[1].FreeMemory != (9000-4224)<<20 {
				t.Fatalf("filtered device headroom: %+v", got)
			}
		})
	}
}

func TestDeviceRefreshMixedLibraries(t *testing.T) {
	runner, writer := kvRuntimeFixture()
	runner.gpus = []ml.DeviceInfo{
		{DeviceID: ml.DeviceID{ID: "3", Library: "CUDA"}, Name: "CUDA3", TotalMemory: 8 << 30},
		{DeviceID: ml.DeviceID{ID: "1", Library: "ROCm"}, Name: "ROCm1", TotalMemory: 8 << 30},
		{DeviceID: ml.DeviceID{ID: "4", Library: "ROCm"}, Name: "ROCm4", TotalMemory: 8 << 30},
	}
	// Mixed groups leave CUDA unfiltered. ROCm still filters and numbers
	// only its own devices, independent of the position of the CUDA card.
	_, _ = io.WriteString(writer, "load_tensors: CUDA3 model buffer size = 512.00 MiB\n"+
		"load_tensors: ROCm0 model buffer size = 1024.00 MiB\n"+
		"load_tensors: ROCm1 model buffer size = 2048.00 MiB\n")
	for i, want := range []uint64{512 << 20, 1024 << 20, 2048 << 20} {
		if got := runner.VRAMByGPU(runner.gpus[i].DeviceID); got != want {
			t.Errorf("device %d got %d bytes, want %d", i, got, want)
		}
	}
}

func TestMemoryAccountingManagedAggregateDoesNotInventDeviceSplit(t *testing.T) {
	status := NewStatusWriter(io.Discard)
	runner := &llamaServerRunner{
		status:   status,
		memTotal: 350, memGPU: 300,
		vramByDevice: map[string]uint64{"CUDA0": 100, "CUDA1": 200},
		gpus: []ml.DeviceInfo{
			{DeviceID: ml.DeviceID{ID: "0", Library: "CUDA"}, Name: "CUDA0", TotalMemory: 1000},
			{DeviceID: ml.DeviceID{ID: "1", Library: "CUDA"}, Name: "CUDA1", TotalMemory: 1000},
		},
	}
	_, _ = status.Write([]byte("wildllama_activity {\"kind\":\"memory\",\"stage\":\"cuda\",\"memory\":{\"vram_bytes\":600,\"vram_limit_bytes\":800}}\n"))
	if total, gpu := runner.MemorySize(); total != 650 || gpu != 600 {
		t.Fatalf("aggregate usage = %d/%d, want 650/600", total, gpu)
	}
	for _, gpu := range runner.gpus {
		if runner.VRAMByGPU(gpu.DeviceID) != runner.vramByDevice[gpu.Name] {
			t.Fatal("aggregate native value was duplicated across devices")
		}
	}
}

func TestMemoryAccountingRefittedDevices(t *testing.T) {
	runner, writer := kvRuntimeFixture()
	const fit = "common_params_fit_impl:   - %s (GPU): 20 layers ( %d overflowing), 100 MiB used, 200 MiB free\n"
	for _, step := range []struct {
		name         string
		count, total int
	}{
		{"CUDA0", 2, 2}, {"CUDA1", 1, 3}, {"CUDA0", 2, 3},
		{"CUDA1", 0, 2}, {"CUDA0", 0, 0},
	} {
		fmt.Fprintf(writer, fit, step.name, step.count)
		if got := runner.RuntimeMemory().OverflowLayers; got != step.total {
			t.Fatalf("%+v: overflow layers = %d", step, got)
		}
	}
	fmt.Fprintf(writer, fit, "CUDA0", 4)
	runner.resetLoadAccounting()
	fmt.Fprintf(writer, fit, "CUDA0", 1)
	if got := runner.RuntimeMemory().OverflowLayers; got != 1 {
		t.Fatalf("retained stale devices after restart: %d", got)
	}
}

func TestMemoryAccountingInvalidNativeSamples(t *testing.T) {
	runner, writer := kvRuntimeFixture()
	runner.gpus = []ml.DeviceInfo{{Name: "CUDA0", TotalMemory: 8192 << 20}}
	_, _ = io.WriteString(writer, "using device CUDA0 (GPU) - 4096 MiB free\n"+
		"load_tensors: offloaded 15/25 layers to GPU\n"+
		"load_tensors: CUDA0 model buffer size = 256.00 MiB\n"+
		"llama_kv_cache: CUDA0 KV buffer size = 64.00 MiB\n"+
		"using device CUDA0 (GPU) - 17592186044416 MiB free\n"+
		"load_tensors: offloaded 26/25 layers to GPU\n"+
		"KV growth: 2048 initial cells, 65536 logical cells, 17592186044416.00 MiB virtual capacity\n"+
		"load_tensors: CUDA0 model buffer size = 17592186044416.00 MiB\n"+
		"impl: CUDA0 MoE cache size = 17592186044416.00 MiB for 64.00 MiB of host experts\n"+
		"gpu-exclusive: 17592186044416.00 MiB bounded expert cache\n")
	if got := runner.RuntimeMemory(); got.GPULayers != 15 || got.AllocatedVRAMBytes != 320<<20 ||
		got.KVCapacityBytes != 64<<20 || got.KVGrowthObserved || got.WeightStreaming {
		t.Fatalf("invalid samples replaced valid counters: %+v", got)
	}
	if free := runner.GetDeviceInfos(t.Context())[0].FreeMemory; free != (4096-320)<<20 {
		t.Fatalf("invalid free memory replaced valid counter: %d", free)
	}
}

func TestMemoryAccountingLiveGPUContextWithoutAllocator(t *testing.T) {
	const mib = uint64(1 << 20)
	runner, writer := kvRuntimeFixture()
	id := ml.DeviceID{ID: "0", Library: "CUDA"}
	runner.gpus = []ml.DeviceInfo{{DeviceID: id, Name: "CUDA0", TotalMemory: 8192 * mib}}
	_, _ = io.WriteString(writer, "using device CUDA0 (GPU) (0000:01:00.0) - 8000 MiB free\n"+
		"load_tensors: CUDA0 model buffer size = 2000.00 MiB\n"+
		"llama_kv_cache: CUDA0 KV buffer size = 320.00 MiB\n"+
		"operator (): creating indexer KV cache, size = 131072 cells\n"+
		"llama_kv_cache: CUDA0 KV buffer size = 80.00 MiB\n"+
		"llama_memory_recurrent: CUDA0 RS buffer size = 50.00 MiB\n"+
		"gpu-exclusive: 500.00 MiB bounded expert cache\n")
	check := func(gpuMiB, hostMiB uint64) {
		t.Helper()
		want := gpuMiB * mib
		total, gpu := runner.MemorySize()
		device := runner.VRAMByGPU(id)
		free := runner.GetDeviceInfos(t.Context())[0].FreeMemory
		report := runner.RuntimeMemory()
		if gpu != want || total != want+hostMiB*mib || device != want || free != 8000*mib-want ||
			report.AllocatedVRAMBytes != want || report.GPU.KVBytes != 400*mib {
			t.Fatalf("want %d MiB GPU + %d MiB host; total=%d gpu=%d device=%d free=%d report=%+v",
				gpuMiB, hostMiB, total/mib, gpu/mib, device/mib, free/mib, report)
		}
	}
	check(2950, 0)
	for _, kv := range []uint64{1200, 200, 0} {
		fmt.Fprintf(writer, "wildllama_activity {\"kind\":\"kv_memory\",\"scope\":\"target\",\"gpu_bytes\":%d,\"host_bytes\":%d,\"capacity_bytes\":%d}\n", kv*mib, 128*mib, 2048*mib)
		check(2550+kv, 128)
	}
	runner.gpus[0].Name = "CUDA1"
	if got := runner.VRAMByGPU(id); got != 2550*mib {
		t.Fatalf("single device renumbered by the child lost non-KV allocations: %d MiB", got/mib)
	}
	check(2550, 128)
	runner.gpus[0].Name = "CUDA0"
	// An aggregate allocator counter already includes all cache pages.
	runner.status = NewStatusWriter(io.Discard)
	fmt.Fprintf(runner.status, "wildllama_activity {\"kind\":\"memory\",\"stage\":\"cuda\",\"memory\":{\"vram_bytes\":%d}}\n", 3333*mib)
	check(3333, 128)
}

func TestMemoryAccountingHostContextWithAllLayersOnGPU(t *testing.T) {
	const mib = uint64(1 << 20)
	runner, writer := kvRuntimeFixture()
	_, _ = io.WriteString(writer, "load_tensors: offloaded 33/33 layers to GPU\n"+
		"load_tensors: CUDA0 model buffer size = 500.00 MiB\n"+
		"llama_kv_cache: CPU KV buffer size = 100.00 MiB\n"+
		"llama_memory_recurrent: CPU RS buffer size = 20.00 MiB\n")
	check := func(want uint64) {
		t.Helper()
		if total, gpu := runner.MemorySize(); total != want*mib || gpu != 500*mib {
			t.Fatalf("memory = %d/%d MiB, want %d/500", total/mib, gpu/mib, want)
		}
	}
	check(620)
	// A later native counter includes the initial bytes, and can grow as
	// pages spill to host RAM. Do not charge the initial buffer twice.
	_, _ = io.WriteString(writer, "wildllama_activity {\"kind\":\"kv_memory\",\"scope\":\"target\",\"gpu_bytes\":0,\"host_bytes\":157286400,\"capacity_bytes\":209715200}\n")
	check(670)
	_, _ = io.WriteString(writer, "load_tensors: offloaded 20/33 layers to GPU\n")
	check(670)
	_, _ = io.WriteString(writer, "wildllama_activity {\"kind\":\"kv_memory\",\"scope\":\"target\",\"gpu_bytes\":0,\"host_bytes\":0,\"capacity_bytes\":209715200}\n")
	check(520)
	_, _ = io.WriteString(writer, "llama_context: constructing llama_context\n")
	check(500)
}

func TestMemoryAccountingKVOnlyPreservesWeightEstimate(t *testing.T) {
	runner, writer := kvRuntimeFixture()
	runner.options.NumGPU = -1
	runner.gpus = []ml.DeviceInfo{{TotalMemory: 8 << 30}}
	runner.metadata = loadTestGGUF(t, map[string]any{"general.architecture": "llama"})
	weights := runner.metadata.FileSize()
	if weights == 0 {
		t.Fatal("fixture must have a known weight estimate")
	}
	// A KV counter can arrive without any parseable buffer or allocator logs.
	// Growing and reclaiming host pages should leave the weight estimate intact.
	for _, kv := range []struct{ gpu, host uint64 }{{0, 16}, {0, 32}, {16, 16}, {32, 0}, {0, 0}} {
		fmt.Fprintf(writer, "wildllama_activity {\"kind\":\"kv_memory\",\"scope\":\"target\",\"gpu_bytes\":%d,\"host_bytes\":%d,\"capacity_bytes\":64}\n", kv.gpu, kv.host)
		if total, gpu := runner.MemorySize(); total != weights+kv.host+kv.gpu || gpu != weights+kv.gpu {
			t.Fatalf("KV-only memory = %d/%d, want %d/%d", total, gpu, weights+kv.host+kv.gpu, weights+kv.gpu)
		}
	}
}

func TestMemoryAccountingFileEstimateRespectsPlacement(t *testing.T) {
	runner, writer := kvRuntimeFixture()
	runner.metadata = loadTestGGUF(t, map[string]any{"general.architecture": "llama"})
	weights := runner.metadata.FileSize()
	check := func(want uint64) {
		t.Helper()
		total, gpu := runner.MemorySize()
		if total != weights || gpu != want {
			t.Fatalf("file estimate = %d/%d, want %d/%d", total, gpu, weights, want)
		}
	}
	runner.options.NumGPU = -1
	check(0) // no supported GPU
	runner.gpus = []ml.DeviceInfo{{TotalMemory: weights / 2}}
	check(weights / 2)
	runner.gpus = append(runner.gpus, ml.DeviceInfo{TotalMemory: weights})
	check(weights)
	main := 0
	runner.options.MainGPU = &main
	check(weights / 2)
	runner.options.MainGPU = nil
	runner.options.NumGPU = 0
	check(0)
	runner.options.NumGPU = -1
	_, _ = io.WriteString(writer, "load_tensors: offloaded 0/33 layers to GPU\n")
	check(0)
	// The estimate must never override a real allocation.
	_, _ = io.WriteString(writer, "load_tensors: CUDA0 model buffer size = 4.00 MiB\n")
	if total, gpu := runner.MemorySize(); total != 4<<20 || gpu != total {
		t.Fatalf("estimate replaced measured allocation: %d/%d", total, gpu)
	}
}

func TestMemoryAccountingFileEstimateHonorsLimitWithoutClippingMeasuredKV(t *testing.T) {
	runner, writer := kvRuntimeFixture()
	runner.metadata = loadTestGGUF(t, map[string]any{"general.architecture": "llama"})
	limit := 1
	runner.options.NumGPU = -1
	runner.options.GPUVRAMLimitMiB = &limit
	runner.gpus = []ml.DeviceInfo{{TotalMemory: 8 << 30}}
	for _, measured := range []uint64{bytesPerMiB - 1, bytesPerMiB + 1} {
		fmt.Fprintf(writer, "wildllama_activity {\"kind\":\"kv_memory\",\"scope\":\"target\",\"gpu_bytes\":%d,\"host_bytes\":0,\"capacity_bytes\":2097152}\n", measured)
		total, gpu := runner.MemorySize()
		if total != runner.metadata.FileSize()+measured || gpu != max(bytesPerMiB, measured) {
			t.Fatalf("estimate with %d measured KV bytes = %d/%d", measured, total, gpu)
		}
	}
}

func TestMemoryAccountingRejectsIncompleteAllocatorSamples(t *testing.T) {
	status := NewStatusWriter(io.Discard)
	runner := &llamaServerRunner{status: status, memTotal: 200, memGPU: 100}
	for _, fields := range []string{`{}`, `{"vram_limit_bytes":200}`, `{"vram_bytes":null}`} {
		fmt.Fprintf(status, "wildllama_activity {\"kind\":\"memory\",\"stage\":\"cuda\",\"memory\":%s}\n", fields)
		if total, gpu := runner.MemorySize(); total != 200 || gpu != 100 {
			t.Fatalf("incomplete GPU record %s replaced log accounting: %d/%d", fields, total, gpu)
		}
	}
	_, _ = io.WriteString(status, "wildllama_activity {\"kind\":\"memory\",\"stage\":\"cuda\",\"memory\":{\"vram_bytes\":55}}\n"+
		"wildllama_activity {\"kind\":\"memory\",\"stage\":\"cuda\",\"memory\":{\"ram_bytes\":9}}\n")
	if total, gpu := runner.MemorySize(); total != 155 || gpu != 55 {
		t.Fatalf("incomplete sample erased last allocator reading: %d/%d", total, gpu)
	}
}

func TestMemoryAccountingIgnoresOversizedPartialLine(t *testing.T) {
	runner := &llamaServerRunner{}
	w := &memoryParsingWriter{runner: runner, inner: io.Discard}
	_, _ = w.Write([]byte(strings.Repeat("x", 40000)))
	_, _ = w.Write([]byte("load_tensors: CUDA0 model buffer size = 9999.00 MiB\n"))
	_, _ = w.Write([]byte("load_tensors: CUDA0 model buffer size = 10.00 MiB\n"))
	if len(w.tail) > 32768 || runner.memGPU != 10*1024*1024 {
		t.Fatal("oversized line consumed memory or its suffix was parsed as a fresh record")
	}
}

func TestMemoryAccountingSpeculativeSidecarDoesNotReplaceTarget(t *testing.T) {
	const mib = uint64(1024 * 1024)
	id := ml.DeviceID{ID: "0", Library: "CUDA"}
	runner, w := kvRuntimeFixture()
	runner.gpus = []ml.DeviceInfo{{DeviceID: id, Name: "CUDA0", TotalMemory: 16384 * mib}}
	transcript := "using device CUDA0 (RTX) (0000:09:00.0) - 15174 MiB free\n" +
		"moe_ram: host weight budget = 48318382080 bytes\n" +
		"load_tensors: offloaded 41/41 layers to GPU\n" +
		"load_tensors: CPU_Mapped model buffer size = 144.00 MiB\n" +
		"0.03.312.233 I load_tensors:   CPU_Mapped model buffer size = 13428.00 MiB\n" +
		"load_tensors: CUDA0 model buffer size = 5880.00 MiB\n" +
		"moe_ram: locked all 28448.00 MiB of managed host weights; no weight reads during inference\n" +
		"llama_context: constructing llama_context\n" +
		"llama_kv_cache: CUDA0 KV buffer size = 40.00 MiB\n" +
		"KV growth: 1024 initial cells, 81920 logical cells, 800.00 MiB virtual capacity\n" +
		"llama_memory_recurrent: CUDA0 RS buffer size = 189.00 MiB\n" +
		"operator (): creating indexer KV cache, size = 81920 cells\n" +
		"llama_kv_cache: CUDA0 KV buffer size = 20.00 MiB\n" +
		"KV growth: 1024 initial cells, 81920 logical cells, 200.00 MiB virtual capacity\n" +
		"impl: CUDA0 MoE cache size = 200.00 MiB for 14748.00 MiB of host experts\n" +
		"1.51.326.485 I impl:      CUDA0 MoE cache size =  5658.00 MiB for 14748.00 MiB of host experts\n" +
		"sched_reserve: CUDA0 compute buffer size = 463.00 MiB\n" +
		"common_speculative_init_result: loading draft model 'sidecar'\n" +
		"using device CUDA0 (RTX) (0000:09:00.0) - 2797 MiB free\n" +
		"load_tensors: offloaded 42/42 layers to GPU\n" +
		"load_tensors: CUDA0 model buffer size = 548.00 MiB\n" +
		"moe_ram: locked all 0.00 MiB of managed host weights; no weight reads during inference\n" +
		"llama_context: constructing llama_context\n" +
		"llama_kv_cache: CUDA0 KV buffer size = 6.00 MiB\n" +
		"KV growth: 1024 initial cells, 81920 logical cells, 100.00 MiB virtual capacity\n" +
		"sched_reserve: CUDA0 compute buffer size = 221.00 MiB\n" +
		"srv load_model: speculative decoding context initialized\n" +
		"sched_reserve: CUDA0 compute buffer size = 463.00 MiB\n" +
		"wildllama_activity " + `{"kind":"kv_memory","scope":"target","gpu_bytes":104857600,"host_bytes":0,"capacity_bytes":1048576000}` + "\n"
	for range 2 {
		for i := 0; i < len(transcript); i += 19 {
			_, _ = io.WriteString(w, transcript[i:min(i+19, len(transcript))])
		}
		got := runner.RuntimeMemory()
		want := uint64(5880+189+5658+463+548+6+221+100) * mib
		if got.GPULayers != 41 || got.TotalLayers != 41 || got.GPU.KVBytes != 66*mib || got.KVCapacityBytes != 1100*mib || got.AllocatedVRAMBytes != want || got.Host.WeightsBytes != 28448*mib {
			t.Fatalf("draft replaced target or expert cache missing: %+v", got)
		}
		if total, gpu := runner.MemorySize(); gpu != want || total != want+28448*mib {
			t.Fatalf("memory=%d/%d MiB, want %d/%d", total/mib, gpu/mib, want/mib+28448, want/mib)
		}
		if free := runner.GetDeviceInfos(t.Context())[0].FreeMemory; free != 15174*mib-want {
			t.Fatalf("target allocations subtracted twice: free=%d MiB", free/mib)
		}
	}
	// With allocator telemetry, managed VRAM already includes both contexts
	// and the expert bank. The scheduler must never add those a second time.
	runner.status = NewStatusWriter(io.Discard)
	_, _ = io.WriteString(runner.status, "wildllama_activity {\"kind\":\"memory\",\"stage\":\"cuda\",\"memory\":{\"vram_bytes\":13958643712}}\n")
	if total, gpu := runner.MemorySize(); gpu != 13312*mib || total != (13312+28448)*mib ||
		runner.GetDeviceInfos(t.Context())[0].FreeMemory != (15174-13312)*mib || runner.VRAMByGPU(id) != gpu {
		t.Fatalf("allocator memory counted twice: %d/%d MiB", total/mib, gpu/mib)
	}
}

func TestMemoryAccountingAuxiliaryWeightsAreNotTargetMirrors(t *testing.T) {
	const mib = uint64(1 << 20)
	runner, w := kvRuntimeFixture()
	_, _ = io.WriteString(w, "load_tensors: offloaded 41/41 layers to GPU\n"+
		"load_tensors: CUDA0 model buffer size = 8000.00 MiB\n"+
		"common_speculative_init_result: loading draft model 'sidecar'\n"+
		"load_tensors: CUDA0 model buffer size = 320.00 MiB\n"+
		"load_tensors: CPU_Mapped model buffer size = 128.00 MiB\n"+
		"llama_kv_cache: CPU KV buffer size = 15.00 MiB\n"+
		"srv load_model: speculative decoding context initialized\n"+
		"wildllama_mmproj state=loading progress=0.5\n"+
		"clip_model_loader: CUDA0 model buffer size = 256.00 MiB\n"+
		"reserve_compute_meta: CPU compute buffer size = 24.00 MiB\n"+
		"wildllama_mmproj state=loaded\n")
	if runner.memModelFileBacked != 8000*mib || runner.memCPUMappedModel != 0 {
		t.Fatal("draft/projector buffers were charged against the target file")
	}
	if total, gpu := runner.MemorySize(); gpu != 8576*mib || total != gpu+(128+15+24)*mib {
		t.Fatalf("target masked auxiliary host buffers: total=%d gpu=%d MiB", total/mib, gpu/mib)
	}
	_, _ = io.WriteString(w, "wildllama_mmproj state=unloaded\n")
	if total, gpu := runner.MemorySize(); gpu != 8320*mib || total != gpu+(128+15)*mib {
		t.Fatalf("unloading projector changed draft: total=%d gpu=%d MiB", total/mib, gpu/mib)
	}
}

func TestManagedExpertRangesAndTelemetry(t *testing.T) {
	const mib = uint64(1 << 20)
	runner, w := kvRuntimeFixture()
	const budget = "moe_ram: host weight budget = 268435456 bytes\n"
	const first = "load_tensors: CPU_Mapped model buffer size = 192.00 MiB\n"
	const last = "load_tensors: CPU_Mapped model buffer size = 96.00 MiB\n"
	const activity = "wildllama_activity {\"kind\":\"phase\",\"message\":\"load_tensors: CPU_Mapped model buffer size = 999.00 MiB\"}\n"
	for _, part := range []string{budget, first[:6], first[6:] + last + activity, "load_tensors: CUDA0 model buffer size = 512.00 MiB\n"} {
		_, _ = io.WriteString(w, part)
	}
	if total, gpu := runner.MemorySize(); total != 768*mib || gpu != 512*mib {
		t.Fatalf("managed buffers should charge only the weight budget: %d/%d", total, gpu)
	}
	if got := runner.RuntimeMemory().Host.WeightsBytes; got != 288*mib {
		t.Fatalf("mapped ranges = %d", got)
	}
	_, _ = io.WriteString(w, budget+last)
	if total, _ := runner.MemorySize(); total != (512+96)*mib {
		t.Fatalf("previous load leaked into new weight budget: %d", total)
	}
	_, _ = io.WriteString(w, first+"moe_ram: locked all 240.00 MiB of managed host weights; no weight reads during inference\n")
	if total, _ := runner.MemorySize(); total != (512+240)*mib {
		t.Fatalf("locked aggregate did not replace ranges: %d", total)
	}
}

func TestManagedExpertDraftRanges(t *testing.T) {
	const mib = uint64(1 << 20)
	runner, w := kvRuntimeFixture()
	const start = "common_speculative_init_result: loading draft model 'sidecar'\n"
	_, _ = io.WriteString(w, "moe_ram: host weight budget = 1073741824 bytes\n"+
		"load_tensors: CPU_Mapped model buffer size = 300.00 MiB\n"+
		"load_tensors: CPU_Mapped model buffer size = 200.00 MiB\n"+
		"load_tensors: CUDA0 model buffer size = 512.00 MiB\n"+start+
		"moe_ram: host weight budget = 268435456 bytes\n"+
		"load_tensors: CPU_Mapped model buffer size = 144.00 MiB\n"+
		"load_tensors: CPU_Mapped model buffer size = 192.00 MiB\n")
	if got := runner.RuntimeMemory().Host.WeightsBytes; got != (500+144+192)*mib {
		t.Fatalf("mapped ranges including draft = %d", got)
	}
	if total, gpu := runner.MemorySize(); total != (500+256+512)*mib || gpu != 512*mib {
		t.Fatalf("draft and target have independent budgets: %d/%d", total, gpu)
	}
	_, _ = io.WriteString(w, "moe_ram: locked all 208.00 MiB of managed host weights; no weight reads during inference\n"+
		"speculative decoding context initialized\n")
	if total, _ := runner.MemorySize(); total != (500+208+512)*mib {
		t.Fatalf("draft resident total = %d", total)
	}
	_, _ = io.WriteString(w, "llama_context: constructing llama_context\n"+start+
		"load_tensors: CPU_Mapped model buffer size = 320.00 MiB\n")
	if total, _ := runner.MemorySize(); total != (500+320+512)*mib {
		t.Fatalf("replacement draft inherited a previous budget: %d", total)
	}
}

func TestMemoryAccountingExpertStreamingWithoutBudget(t *testing.T) {
	const mib = uint64(1 << 20)
	runner, w := kvRuntimeFixture()
	_, _ = io.WriteString(w, "load_tensors: offloaded 41/41 layers to GPU\n"+
		"load_tensors: CPU_Mapped model buffer size = 256.00 MiB\n"+
		"impl: CUDA0 MoE cache size = 32.00 MiB for 256.00 MiB of host experts\n")
	if total, gpu := runner.MemorySize(); gpu != 32*mib || total != gpu+256*mib {
		t.Fatalf("host experts masked by layer count: total=%d gpu=%d MiB", total/mib, gpu/mib)
	}
}

func TestMemoryAccountingEmbeddedMTPAndHostKV(t *testing.T) {
	const mib = uint64(1024 * 1024)
	runner, w := kvRuntimeFixture()
	_, _ = io.WriteString(w, "load_tensors: offloaded 42/42 layers to GPU\n"+
		"load_tensors: CUDA0 model buffer size = 8000.00 MiB\n"+
		"llama_context: constructing llama_context\n"+
		"llama_kv_cache: CPU KV buffer size = 25.00 MiB\n"+
		"common_speculative_init_result: creating MTP draft context against the target model 'target'\n"+
		"llama_context: constructing llama_context\n"+
		"llama_kv_cache: CPU KV buffer size = 3.00 MiB\n"+
		"srv llama_server: model loaded\n"+
		"wildllama_activity "+`{"kind":"kv_memory","scope":"target","gpu_bytes":0,"host_bytes":52428800,"capacity_bytes":1048576000}`+"\n")
	if total, gpu := runner.MemorySize(); gpu != 8000*mib || total != 8053*mib || runner.RuntimeMemory().Host.KVBytes != 28*mib {
		t.Fatalf("target commitment replaced draft: %d/%d, %+v", total, gpu, runner.RuntimeMemory())
	}
	_, _ = io.WriteString(w, "wildllama_activity {\"kind\":\"kv_memory\",\"scope\":\"target\",\"gpu_bytes\":0,\"host_bytes\":0,\"capacity_bytes\":1048576000}\n")
	if total, _ := runner.MemorySize(); total != 8003*mib || runner.RuntimeMemory().Placement != "offload" {
		t.Fatal("target released its host KV, but draft host KV is still active")
	}
	_, _ = io.WriteString(w, "llama_context: constructing llama_context\n")
	if total, _ := runner.MemorySize(); total != 8000*mib {
		t.Fatal("replacement retained previous draft")
	}
}

func TestNemoChonkPreloadedDraftMemory(t *testing.T) {
	const mib = 1 << 20
	const begin = "llama_context: constructing llama_context\n"
	const target = "load_tensors: offloaded 41/41 layers to GPU\n" +
		"load_tensors: CUDA0 model buffer size = 4379.00 MiB\n" +
		"load_tensors: CUDA_Host model buffer size = 46512.00 MiB\n"
	const preload = "MTP: preloading NemoChonk draft weights\n" +
		"MTP: reusing verified output.weight (816.00 MiB on device)\n" +
		"load_tensors: offloaded 42/42 layers to GPU\n" +
		"load_tensors: CUDA0 model buffer size = 1717.00 MiB\n"
	const success = "MTP: NemoChonk draft weights ready\n"
	const idx = "operator (): creating indexer KV cache, size = 81920 cells\n"
	const mainContext = begin + "llama_kv_cache: CUDA0 KV buffer size = 320.00 MiB\n" +
		"llama_memory_recurrent: CUDA0 RS buffer size = 63.00 MiB\n" +
		idx + "llama_kv_cache: CUDA0 KV buffer size = 80.00 MiB\n" +
		"impl: CUDA0 MoE cache size = 3121.00 MiB for 45696.00 MiB of host experts\n" +
		"sched_reserve: CUDA0 compute buffer size = 4030.00 MiB\n"
	const auxiliary = "common_speculative_init_result: reusing draft model 'paired'\n" +
		begin + "llama_kv_cache: CUDA0 KV buffer size = 40.00 MiB\n" +
		idx + "llama_kv_cache: CUDA0 KV buffer size = 10.00 MiB\n" +
		"sched_reserve: CUDA0 compute buffer size = 274.00 MiB\n" +
		"h_nextn_dev_alloc: CUDA0 h_nextn buffer size = 72.00 MiB\n" +
		"sched_reserve: CUDA0 compute buffer size = 274.00 MiB\n" +
		"srv load_model: speculative decoding context initialized\n" +
		"sched_reserve: CUDA0 compute buffer size = 4030.00 MiB\n"
	runner, w := kvRuntimeFixture()
	_, _ = io.WriteString(w, target+preload+success+mainContext+auxiliary)
	const weights = (4379 + 1717 + 3121) * mib
	const compute = (4030 + 274 + 72) * mib
	const allocated = weights + compute + (450+63)*mib
	got := runner.RuntimeMemory()
	if got.TotalLayers != 41 || got.GPULayers != 41 || got.GPU.WeightsBytes != weights ||
		got.GPU.ComputeBytes != compute || got.GPU.KVBytes != 450*mib || got.GPU.RecurrentBytes != 63*mib ||
		got.AllocatedVRAMBytes != allocated || got.Host.WeightsBytes != 46512*mib {
		t.Fatalf("lost target or draft buffers: %+v", got)
	}
	if total, gpu := runner.MemorySize(); gpu != allocated || total != gpu+46512*mib {
		t.Fatalf("scheduler got %d/%d MiB", total/mib, gpu/mib)
	}
	_, _ = io.WriteString(w, mainContext)
	got = runner.RuntimeMemory()
	if got.GPU.KVBytes != 400*mib || got.GPU.WeightsBytes != (4379+3121)*mib || got.GPU.ComputeBytes != 4030*mib {
		t.Fatalf("target replacement retained a stale draft: %+v", got)
	}
	runner.resetLoadAccounting()
	_, _ = io.WriteString(w, target+preload+"common_init_result: failed to load NemoChonk MTP head\n"+mainContext)
	got = runner.RuntimeMemory()
	if got.GPU.WeightsBytes != (4379+3121)*mib || got.TotalLayers != 41 || w.draftLoading || w.draftPreloaded {
		t.Fatalf("failed preload retained: %+v", got)
	}
	_, _ = io.WriteString(w, preload+success)
	runner.resetLoadAccounting()
	if w.draftPreloaded || w.draftLoading || runner.RuntimeMemory().AllocatedVRAMBytes != 0 {
		t.Fatal("preloaded weights survived a runner restart")
	}
}
