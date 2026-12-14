package llm

import (
	"bytes"
	"errors"
	"io"
	"strings"
	"testing"
)

type logRangeWriter struct {
	bytes.Buffer
	calls int
	limit int
}

func (w *logRangeWriter) Write(p []byte) (int, error) {
	w.calls++
	if w.limit > 0 {
		p = p[:min(len(p), w.limit)]
	}
	return w.Buffer.Write(p)
}

func TestMoELogRanges(t *testing.T) {
	kept := strings.Repeat("load_tensors: CPU_Mapped model buffer size = 25.00 MiB\n", 50)
	filtered := nativeGraphLogPrefix + " hidden\n"
	out := &logRangeWriter{}
	w := nativeLogFilter{inner: out}
	data := []byte(kept + filtered + filtered + kept)
	if n, err := w.Write(data); err != nil || n != len(data) || out.calls != 2 || out.String() != kept+kept {
		t.Fatalf("contiguous writes %d, bytes %d, err %v", out.calls, n, err)
	}
	out.Reset()
	out.limit = 4
	data = []byte(filtered + "err " + filtered)
	n, err := w.Write(data)
	if !errors.Is(err, io.ErrShortWrite) || n != len(filtered)+4 {
		t.Fatalf("consumed %d: %v", n, err)
	}
	out.limit = 0
	if _, err := w.Write(data[n:]); err != nil || out.String() != "err "+filtered {
		t.Fatalf("retry changed partial line: %q", out.String())
	}
}

func TestMoELogPreservesMixedErrors(t *testing.T) {
	for _, line := range []string{
		"out of memory load_tensors: CPU_Mapped model buffer size = 10.00 MiB",
		"CUDA error: out of memory load_tensors: CPU_Mapped model buffer size = 10.00 MiB",
		"load_tensors: CPU_Mapped model buffer size = 10.00 MiB CUDA error: out of memory",
	} {
		status := NewStatusWriter(io.Discard)
		_, _ = io.WriteString(status, line+"\n")
		if !IsOutOfMemoryMessage(status.LastError()) || !IsOutOfMemoryMessage(status.memoryFailureSince(0)) {
			t.Fatalf("missed error on buffer line %q", line)
		}
	}
}

func TestNativeLogFilterChunks(t *testing.T) {
	graph := nativeGraphLogPrefix + " nodes = 70 (changed = 0), splits = 1\n"
	before := "load_tensors: offloaded 66/66 layers to GPU\n"
	after := "llama_context: CUDA0 compute buffer size = 64.00 MiB\n" +
		"wildllama_activity {\"kind\":\"phase\",\"phase\":\"ready\"}\n" +
		"CUDA error: out of memory\npartial error without newline"
	input := before + graph + after
	for split := 0; split <= len(input); split++ {
		var output bytes.Buffer
		w := &nativeLogFilter{inner: &output}
		for _, part := range []string{input[:split], input[split:]} {
			if n, err := w.Write([]byte(part)); err != nil || n != len(part) {
				t.Fatalf("split %d: Write = %d, %v", split, n, err)
			}
		}
		// Only a prefix split across pipe writes is deliberately passed through.
		want := before + after
		if split > len(before) && split < len(before)+len(nativeGraphLogPrefix) {
			want = input
		}
		if output.String() != want {
			t.Fatalf("split %d: output %q, want %q", split, output.String(), want)
		}
	}
}

func TestNativeLogFilterPreservesUnterminatedAndLongLines(t *testing.T) {
	for _, line := range []string{"s", "sched_graph_realloc:", "error: " + strings.Repeat("x", 128*1024)} {
		var output bytes.Buffer
		w := &nativeLogFilter{inner: &output}
		for _, b := range []byte(line) {
			if _, err := w.Write([]byte{b}); err != nil {
				t.Fatal(err)
			}
		}
		if output.String() != line {
			t.Fatal("partial line changed")
		}
	}
}

func TestNativeLogFilterDebug(t *testing.T) {
	t.Setenv("OLLAMA_DEBUG", "1")
	var output bytes.Buffer
	if newNativeLogFilter(&output) != &output {
		t.Fatal("debug logs must bypass filtering")
	}
}

type nativeLogFailWriter struct{ err error }

func (w nativeLogFailWriter) Write([]byte) (int, error) { return 0, w.err }

func TestNativeLogFilterWriteError(t *testing.T) {
	failed := errors.New("disk write failed")
	for _, failure := range []error{failed, nil} {
		w := &nativeLogFilter{inner: nativeLogFailWriter{failure}}
		want := failure
		if want == nil {
			want = io.ErrShortWrite
		}
		if n, err := w.Write([]byte("CUDA error: failure\n")); n != 0 || !errors.Is(err, want) {
			t.Fatalf("Write = %d, %v, want 0, %v", n, err, want)
		}
	}
}

func BenchmarkExpertLoadLog(b *testing.B) {
	runner, writer := kvRuntimeFixture()
	writer.inner = NewStatusWriter(io.Discard)
	filter := &nativeLogFilter{inner: writer}
	data := []byte("moe_ram: host weight budget = 48318382080 bytes\n" +
		"load_tensors: CUDA0 model buffer size = 5880.00 MiB\n" +
		strings.Repeat("0.03.312.233 I load_tensors:   CPU_Mapped model buffer size = 128.00 MiB\n", 256))
	b.ReportAllocs()
	for b.Loop() {
		if _, err := filter.Write(data); err != nil {
			b.Fatal(err)
		}
	}
	if total, gpu := runner.MemorySize(); total != (32768+5880)<<20 || gpu != 5880<<20 {
		b.Fatal("incorrect totals")
	}
}

func BenchmarkMoEMemoryTelemetry(b *testing.B) {
	// The status writer consumes the activity records independently. Measure
	// only the incremental cost of maintaining the buffer ledger.
	w := &memoryParsingWriter{inner: io.Discard, runner: &llamaServerRunner{}}
	lines := []byte("wildllama_activity {\"kind\":\"phase\",\"phase\":\"decode\"}\n" +
		"moe_ram: hits = 2048, misses = 128, staged = 4.00 MiB\n" +
		"srv update_slots: processing task, n_tokens = 1024\n")
	b.ReportAllocs()
	for b.Loop() {
		_, _ = w.Write(lines)
	}
}

func BenchmarkNativeLogFilter(b *testing.B) {
	line := []byte(nativeGraphLogPrefix + " nodes = 70 (changed = 0), splits = 1\n")
	for _, filtered := range []bool{false, true} {
		name := "unfiltered"
		if filtered {
			name = "filtered"
		}
		b.Run(name, func(b *testing.B) {
			var w io.Writer = &memoryParsingWriter{inner: NewStatusWriter(io.Discard), runner: &llamaServerRunner{}}
			if filtered {
				w = &nativeLogFilter{inner: w}
			}
			b.ReportAllocs()
			for b.Loop() {
				_, _ = w.Write(line)
			}
		})
	}
}
