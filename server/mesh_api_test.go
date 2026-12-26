package server

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"image"
	"image/png"
	"io"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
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
	b := imageUploadFixture(t, 1)
	if e := storeMeshSource(file, bytes.NewReader(b)); e != nil {
		t.Fatal(e)
	}
	if got, _ := os.ReadFile(file); !bytes.Equal(b, got) {
		t.Error("bytes changed")
	}
}

type meshInterruptedUpload struct {
	*bytes.Reader
}

func (b meshInterruptedUpload) Read(p []byte) (int, error) {
	n, err := b.Reader.Read(p)
	if n > 0 {
		return n, io.ErrUnexpectedEOF
	}
	return n, err
}

func TestMeshUploadPreflight(t *testing.T) {
	data := imageUploadFixture(t, 2)
	var tiny bytes.Buffer
	if err := png.Encode(&tiny, image.NewGray(image.Rect(0, 0, 15, 16))); err != nil {
		t.Fatal(err)
	}
	for name, input := range map[string]io.Reader{
		"interrupted":   meshInterruptedUpload{bytes.NewReader(data)},
		"broken-header": bytes.NewReader(data[:20]),
		"too-small":     &tiny,
	} {
		if err := storeMeshSource(filepath.Join(t.TempDir(), name), input); err == nil {
			t.Errorf("accepted %s", name)
		}
	}
}

func TestMeshUploadLengthAndCancellation(t *testing.T) {
	data := imageUploadFixture(t, 3)
	for _, delta := range []int64{-1, 0, 1} {
		c, _ := gin.CreateTestContext(httptest.NewRecorder())
		c.Request = httptest.NewRequest("POST", "/", bytes.NewReader(data))
		c.Request.ContentLength += delta
		err := receiveMeshSource(t.Context(), c, filepath.Join(t.TempDir(), "source"))
		if (delta == 0) != (err == nil) {
			t.Fatalf("delta %d, err %v", delta, err)
		}
	}
	reader, writer := io.Pipe()
	defer writer.Close()
	c, _ := gin.CreateTestContext(httptest.NewRecorder())
	c.Request = httptest.NewRequest("POST", "/", reader)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	done := make(chan error, 1)
	path := filepath.Join(t.TempDir(), "source")
	go func() { done <- receiveMeshSource(ctx, c, path) }()
	if _, err := writer.Write(data[:8]); err != nil {
		t.Fatal(err)
	}
	cancel()
	select {
	case err := <-done:
		if !errors.Is(err, context.Canceled) {
			t.Fatal(err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("upload did not release the worker")
	}
}

func TestMeshOutputIntegrity(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, data []byte) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(dir, name), data, 0600); err != nil {
			t.Fatal(err)
		}
	}
	var preview bytes.Buffer
	if err := png.Encode(&preview, image.NewGray(image.Rect(0, 0, 256, 256))); err != nil {
		t.Fatal(err)
	}
	write("preview.png", preview.Bytes())
	for _, color := range []bool{false, true} {
		req := meshRequest{Model: "apple-FLiTo", Seed: 27, Coverage: 75, Detail: "native", Color: color, BudgetMiB: 3000}
		n := 3*24 + 12
		if color {
			n += 3 * 12
		}
		attrs := map[string]int{"POSITION": 0, "NORMAL": 1}
		if color {
			attrs["COLOR_0"] = 2
		}
		var views, accessors []map[string]any
		for i := 0; i <= len(attrs); i++ {
			length, kind, component := 36, "VEC3", 5126
			if i == len(attrs) {
				length, kind, component = 12, "SCALAR", 5125
			}
			views = append(views, map[string]any{"byteOffset": 36 * i, "byteLength": length})
			accessors = append(accessors, map[string]any{"bufferView": i, "count": 3, "componentType": component, "type": kind})
		}
		doc, err := json.Marshal(map[string]any{
			"asset":       map[string]string{"version": "2.0"},
			"buffers":     []any{map[string]int{"byteLength": n}},
			"bufferViews": views,
			"accessors":   accessors,
			"meshes":      []any{map[string]any{"primitives": []any{map[string]any{"attributes": attrs, "indices": len(attrs)}}}},
		})
		if err != nil {
			t.Fatal(err)
		}
		for len(doc)%4 != 0 {
			doc = append(doc, ' ')
		}
		data := make([]byte, 28+len(doc)+n)
		copy(data, "glTF")
		le := binary.LittleEndian
		le.PutUint32(data[4:], 2)
		le.PutUint32(data[8:], uint32(len(data)))
		le.PutUint32(data[12:], uint32(len(doc)))
		copy(data[16:], "JSON")
		copy(data[20:], doc)
		le.PutUint32(data[20+len(doc):], uint32(n))
		copy(data[24+len(doc):], "BIN\x00")
		record, err := json.Marshal(map[string]any{"model": req.Model, "coverage": 75, "color": color, "detail": "native", "seed": 27, "target": 0, "remove_background": false, "vertices": 3, "triangles": 1, "native_triangles": 1, "size": len(data), "allocated_mib": 0, "reserved_mib": 0, "elapsed_ms": 50})
		if err != nil {
			t.Fatal(err)
		}
		write("model.glb", data)
		write("result.json", record)
		if err := verifyMeshOutput(dir, req); err != nil {
			t.Fatal(err)
		}
		write("preview.png", preview.Bytes()[:preview.Len()-12])
		if verifyMeshOutput(dir, req) == nil {
			t.Fatal("accepted a truncated preview")
		}
		write("preview.png", preview.Bytes())
		write("model.glb", bytes.Replace(data, []byte(`"byteOffset":36`), []byte(`"byteOffset":72`), 1))
		if verifyMeshOutput(dir, req) == nil {
			t.Fatal("accepted a misplaced normal buffer")
		}
		write("model.glb", data)
		other := req
		other.Seed++
		if verifyMeshOutput(dir, other) == nil {
			t.Fatal("accepted another request's result")
		}
		write("model.glb", bytes.Replace(data, []byte("POSITION"), []byte("INVALID!"), 1))
		if verifyMeshOutput(dir, req) == nil {
			t.Fatal("accepted missing vertex positions")
		}
		write("model.glb", data[:len(data)-4])
		if verifyMeshOutput(dir, req) == nil {
			t.Fatal("accepted missing vertex data")
		}
		data[20+len(doc)]++
		write("model.glb", data)
		if verifyMeshOutput(dir, req) == nil {
			t.Fatal("accepted incompatible GLB length")
		}
	}
}

func TestMeshCancelledBeforeSuspendOrRun(t *testing.T) {
	for _, free := range []uint64{7200, 500} {
		ctx, cancel := context.WithCancel(t.Context())
		backend := &meshTestText{free: []uint64{free, 7200}}
		v := imageService{gate: newImageGPUGate(), text: backend}
		called := false
		err := v.withMeshGPU(ctx, t.Context(), "1", 256, true, func(imagegen.MeshProgress) { cancel() }, func(int) error { called = true; return nil })
		cancel()
		if !errors.Is(err, context.Canceled) || called || backend.saved != 0 || !v.gate.closeIfIdle() {
			t.Errorf("cancel free=%d err=%v called=%v suspended=%d", free, err, called, backend.saved)
		}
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
