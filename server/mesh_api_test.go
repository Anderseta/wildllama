package server

import (
	"bytes"
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/imagegen"
)

func TestMeshRequestBoundaries(t *testing.T) {
	const base = `{"model":"apple-FLiTo","coverage":80,"seed":4294967295,"budget_mib":99999,`
	for _, tail := range []string{`"detail":"custom","target":99}`, `"detail":"custom","target":10000001}`, `"detail":"other"}`, `"detail":"custom"}`, `"detail":"native","seed":-1}`} {
		if _, e := decodeMeshRequest(base + tail); e == nil {
			t.Error("unexpected acceptance:", tail)
		}
	}
	for name, count := range map[string]int{"native": 0, "light": 60000, "balanced": 200000, "custom": 135000} {
		got, e := decodeMeshRequest(base + `"target":135000,"detail":"` + name + `"}`)
		if e != nil || got.Target != count || got.BudgetMiB != 0 || got.Seed != 4294967295 {
			t.Fatal(got, e)
		}
	}
	file := filepath.Join(t.TempDir(), "source")
	if e := storeMeshSource(file, strings.NewReader("Not an image file, at all")); e == nil {
		t.Fatal("non-image accepted")
	}
	b := append([]byte("\x89PNG\r\n\x1a\n"), make([]byte, 100)...)
	if e := storeMeshSource(file, bytes.NewReader(b)); e != nil {
		t.Fatal(e)
	}
	if got, _ := os.ReadFile(file); !bytes.Equal(b, got) {
		t.Error("bytes changed")
	}
}

type meshTestText struct {
	free            []uint64
	saved, restored int
}

func (t *meshTestText) FreeVRAM(context.Context) (uint64, error) {
	v := t.free[0]
	t.free = t.free[1:]
	return v << 20, nil
}
func (t *meshTestText) Suspend(context.Context) ([]imageTextState, error) {
	t.saved++
	return []imageTextState{{duration: time.Hour}}, nil
}
func (t *meshTestText) Restore(context.Context, []imageTextState) []string { t.restored++; return nil }

func TestMeshGPUOwnership(t *testing.T) {
	for _, test := range []struct {
		name                        string
		free                        []uint64
		restore                     bool
		suspended, restored, budget int
	}{
		{"resident", []uint64{7200}, true, 0, 0, 6176},
		{"release-and-restore", []uint64{151, 16384}, true, 1, 1, 15360},
		{"leave-unloaded", []uint64{151, 16384}, false, 1, 0, 15360},
		{"reserve", []uint64{256, 2800}, true, 1, 1, 0},
	} {
		t.Run(test.name, func(t *testing.T) {
			backend := &meshTestText{free: test.free}
			v := imageService{gate: newImageGPUGate(), text: backend}
			called := 0
			ctx := t.Context()
			err := v.withMeshGPU(ctx, ctx, "1", 256, test.restore, func(imagegen.MeshProgress) {}, func(budget int) error {
				called = budget
				if v.gate.closeIfIdle() {
					t.Error("worker lost the GPU lock")
				}
				return context.Canceled
			})
			if err == nil || called != test.budget || backend.saved != test.suspended || backend.restored != test.restored || !v.gate.closeIfIdle() {
				t.Fatal(err, called, backend)
			}
		})
	}
	v := imageService{gate: newImageGPUGate(), meshRunning: true}
	if !v.mediaBusyLocked() {
		t.Fatal("idle shutdown can interrupt upload")
	}
	release, e := v.gate.reader(t.Context())
	if e != nil {
		t.Fatal(e)
	}
	defer release()
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := v.withMeshGPU(ctx, t.Context(), "2", 256, true, nil, nil); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
