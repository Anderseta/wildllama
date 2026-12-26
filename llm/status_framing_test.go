package llm

import (
	"bytes"
	"io"
	"math"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestStatusWriterReassemblesPipeDiagnostics(t *testing.T) {
	const retry = "gpu-exclusive: retrying with 512.00 MiB expert cache after allocation failure; context unchanged"
	const failure = "ggml_backend_sched_reserve: compute buffer allocation failed"
	for _, test := range []struct{ name, stream, want string }{
		{"library failure", cuda303TestLog, "CUDA error: shared object initialization failed\nCUDA error"},
		{"recovered reservation", failure + "\n" + retry + "\r\n", failure + "\n" + retry},
		{"terminal", "info\nerror: diagnóstico após carregamento", "error: diagnóstico após carregamento"},
		{"final reservation", "gpu: CUDA error: out of memory\n", "CUDA error: out of memory"},
		{"telemetry", "wildllama_activity {\"kind\":\"phase\",\"phase\":\"loading\",\"ignored\":\"error: out of memory\"}\n", ""},
	} {
		t.Run(test.name, func(t *testing.T) {
			for split := 0; split <= len(test.stream); split++ {
				var output bytes.Buffer
				w := NewStatusWriter(&output)
				_, _ = io.WriteString(w, test.stream[:split])
				_ = w.LastError() // polling must not commit a half-line
				_, _ = io.WriteString(w, test.stream[split:])
				if got := w.LastError(); got != test.want || output.String() != test.stream {
					t.Fatalf("split %d: got %q, want %q", split, got, test.want)
				}
			}
		})
	}
}

func TestStatusWriterPendingLineResetAndBound(t *testing.T) {
	w := NewStatusWriter(nil)
	_, _ = io.WriteString(w, "CUDA error: previous child")
	if got := w.LastError(); got != "CUDA error: previous child" {
		t.Fatal(got)
	}
	w.SetLastError("")
	_, _ = io.WriteString(w, "\n")
	if got := w.LastError(); got != "" {
		t.Fatal("old fragment returned after clearing: " + got)
	}
	_, _ = io.WriteString(w, strings.Repeat(".", 102400)+"CUDA error: out of memory\n")
	if got := w.LastError(); !strings.Contains(got, "CUDA error: out of memory") || len(got) > maxCapturedErrorBytes {
		t.Fatalf("oversized debug line hid the error (%d bytes)", len(got))
	}
}

func TestStatusWriterLongRecordBoundary(t *testing.T) {
	const marker = "CUDA error: out of memory"
	for i := 1; i < len(marker); i++ {
		w := NewStatusWriter(nil)
		_, _ = io.WriteString(w, strings.Repeat(".", 32768-i)+marker[:i])
		_, _ = io.WriteString(w, marker[i:]+"\n")
		if got := w.LastError(); got != marker || !IsOutOfMemoryMessage(w.memoryFailureSince(0)) {
			t.Fatalf("split at byte %d: got %q, runtime %q", i, got, w.memoryFailureSince(0))
		}
	}
	w := NewStatusWriter(nil)
	_, _ = io.WriteString(w, activityMarker+`{"note":"`+strings.Repeat("x", 72000)+marker+`"}`)
	if w.LastError() != "" {
		t.Fatal("oversized telemetry fragment became an error")
	}
	w.finishLog()
	if w.LastError() != "" || w.memoryFailureSince(0) != "" {
		t.Fatal("oversized telemetry became an error")
	}
}

func TestStatusWriterRetainsBoundedDiagnosticIdentity(t *testing.T) {
	const marker = "out of memory"
	for _, test := range []struct{ name, input string }{
		{"long suffix", "CUDA error: " + marker + strings.Repeat("x", 12000)},
		{"long padding", "CUDA error: " + marker + strings.Repeat(" ", 34000)},
		{"overlap", strings.Repeat("x", 32700) + marker + strings.Repeat("x", 1024)},
		{"middle", strings.Repeat("x", 14000) + marker + strings.Repeat("x", 21000)},
		{"another marker", marker + " while reserving context, error: backend stopped"},
		{"unicode", "CUDA error: " + marker + strings.Repeat("界", 4100)},
		{"accented", strings.Repeat("á", 7500) + marker + strings.Repeat("ç", 3200)},
		{"unicode across internal cut", "CUDA error: " + marker + strings.Repeat("界", 12000)},
		{"unicode before overlap", strings.Repeat("界", 10911) + marker + strings.Repeat("ç", 512)},
		{"padded overlap", strings.Repeat("x", 32600) + marker + strings.Repeat(" ", 520)},
	} {
		t.Run(test.name, func(t *testing.T) {
			w := NewStatusWriter(nil)
			_, _ = io.WriteString(w, test.input)
			if got := w.LastError(); !utf8.ValidString(got) || len(got) > maxCapturedErrorBytes {
				t.Errorf("poll produced a malformed diagnostic of %d bytes", len(got))
			}
			_, _ = io.WriteString(w, "\n")
			if got := w.LastError(); strings.Count(got, marker) != 1 || len(got) > maxCapturedErrorBytes || !utf8.ValidString(got) {
				t.Errorf("diagnostic has %d markers in %d bytes", strings.Count(got, marker), len(got))
			}
			if got := w.memoryFailureSince(0); !IsOutOfMemoryMessage(got) || w.memoryFailureVersion() != 1 || len(got) > maxCapturedErrorBytes || !utf8.ValidString(got) {
				t.Errorf("runtime saw %d errors, has cause=%t", w.memoryFailureVersion(), IsOutOfMemoryMessage(got))
			}
		})
	}
}

func TestStatusWriterDrainsFinalMemoryFailureOnce(t *testing.T) {
	w := NewStatusWriter(nil)
	before := w.memoryFailureVersion()
	_, _ = io.WriteString(w, "CUDA err")
	_, _ = io.WriteString(w, "or: out of memory")
	if w.memoryFailureSince(before) != "" {
		t.Fatal("committed an incomplete diagnostic too soon")
	}
	w.finishLog()
	if got := w.memoryFailureSince(before); got != "CUDA error: out of memory" {
		t.Fatal(got)
	}
	current := w.memoryFailureVersion()
	w.finishLog()
	if w.memoryFailureSince(current) != "" || w.LastError() != "CUDA error: out of memory" {
		t.Fatal("duplicate diagnostic after pipe close")
	}
}

func TestStatusWriterClearingKeepsPendingTelemetry(t *testing.T) {
	w := NewStatusWriter(nil)
	_, _ = io.WriteString(w, "wildllama_activity {\"kind\":\"phase\",")
	w.SetLastError("")
	_, _ = io.WriteString(w, "\"phase\":\"generating\",\"note\":\"CUDA error: out of memory\"}\n")
	if w.ActivitySnapshot().Phase != "generating" || w.LastError() != "" || w.memoryFailureSince(0) != "" {
		t.Fatalf("misclassified telemetry after reset: %q", w.LastError())
	}
}

func TestRuntimeResetDoesNotCarryDraftMemoryOrErrors(t *testing.T) {
	s := cudaRetryTestRunner()
	_, _ = io.WriteString(s.output, "wildllama_activity {\"kind\":\"memory\",\"stage\":\"ram\",\"memory\":{\"cache_id\":2,\"ram_bytes\":30,\"ram_limit_bytes\":90,\"ssd_bytes\":40,\"h2d_bytes\":10}}\nCUDA error: out of memory\n")
	if s.status.memoryFailureSince(0) == "" {
		t.Fatal("missing initial diagnostic")
	}
	s.resetLoadAccounting()
	_, _ = io.WriteString(s.output, "wildllama_activity {\"kind\":\"memory\",\"stage\":\"ram\",\"memory\":{\"cache_id\":1,\"ram_bytes\":8,\"ram_limit_bytes\":10,\"ssd_bytes\":4,\"h2d_bytes\":7}}\n")
	m := s.RuntimeActivity().Memory
	if m == nil || m.RAMBytes != 8 || m.RAMLimitBytes != 10 || m.SSDBytes != 4 || m.H2DBytes != 7 {
		t.Errorf("replacement inherited counters: %+v", m)
	}
	if msg := s.status.memoryFailureSince(0); msg != "" {
		t.Errorf("replacement inherited diagnostic %q", msg)
	}
}

func TestRuntimeRequestStartsWithNewActivity(t *testing.T) {
	w := NewStatusWriter(nil)
	release := w.beginRuntimeRequest("A")
	_, _ = io.WriteString(w, "wildllama_activity {\"kind\":\"phase\",\"phase\":\"prefill\",\"progress\":0.75,\"prompt_total\":80}\nwildllama_activity {\"kind\":\"operation\",\"name\":\"routing\"}\n")
	release()
	// The runner can cancel one prompt before ever leaving prefill.
	finish := w.beginRuntimeRequest("B")
	defer finish()
	a := w.ActivitySnapshot()
	if a.RequestID != "B" || a.Phase != "prefill" || a.Progress != nil || a.Operation != nil || a.PromptTotal != nil {
		t.Fatalf("stale activity attached to next request: %+v", a)
	}
}

func TestRuntimeMemoryCountersDoNotWrap(t *testing.T) {
	w := NewStatusWriter(nil)
	for _, id := range []string{"1", "2"} {
		_, _ = io.WriteString(w, "wildllama_activity {\"kind\":\"memory\",\"stage\":\"ram\",\"memory\":{\"cache_id\":"+id+",\"ram_bytes\":9223372036854775808,\"ssd_bytes\":9223372036854775808,\"h2d_bytes\":9223372036854775808}}\n")
	}
	if m := w.ActivitySnapshot().Memory; m == nil || m.RAMBytes != math.MaxUint64 || m.SSDBytes != math.MaxUint64 || m.H2DBytes != math.MaxUint64 {
		t.Fatalf("byte counters wrapped: %+v", m)
	}
}

func BenchmarkStatusWriterOutput(b *testing.B) {
	chunk := bytes.Repeat([]byte("load_tensors: CPU_Mapped model buffer size = 42.00 MiB\nmoe_ram: hits = 2048, misses = 128, staged = 4.00 MiB\nwildllama_activity {\"kind\":\"operation\",\"name\":\"routing\",\"layer\":3}\n"), 32)
	w := NewStatusWriter(io.Discard)
	b.SetBytes(int64(len(chunk)))
	b.ReportAllocs()
	for b.Loop() {
		_, _ = w.Write(chunk)
	}
}
