package imagegen

import (
	"bytes"
	"encoding/binary"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/fs/gguf"
)

func TestInspectGGUFConvolution(t *testing.T) {
	write := func(version uint32, shape []uint64, names ...string) string {
		t.Helper()
		var buf bytes.Buffer
		put := func(x any) {
			if err := binary.Write(&buf, binary.LittleEndian, x); err != nil {
				t.Fatal(err)
			}
		}
		buf.WriteString("GGUF")
		put(version)
		if version == 1 {
			put(uint32(len(names)))
			put(uint32(0))
		} else {
			put(uint64(len(names)))
			put(uint64(0))
		}
		for i, name := range names {
			if version == 1 {
				name += "\x00"
			}
			put(uint64(len(name)))
			buf.WriteString(name)
			put(uint32(len(shape)))
			put(shape)
			put(uint32(0))
			put(uint64(i * 32))
		}
		buf.Write(make([]byte, (-buf.Len()&31)+32*len(names)))
		path := filepath.Join(t.TempDir(), "filter.gguf")
		if err := os.WriteFile(path, buf.Bytes(), 0600); err != nil {
			t.Fatal(err)
		}
		return path
	}
	shape := []uint64{1, 1, 2, 2, 2}
	// v1 exercises the scalar reader, v3 the buffered descriptor path.
	for _, version := range []uint32{1, 3} {
		path := write(version, shape, "patch_embedding.weight")
		for _, role := range []string{"diffusion_model", "vae"} {
			if m, err := InspectLocalComponent(path, role); err != nil || m.Compatibility != "supported" || m.TensorCount != 1 {
				t.Fatalf("v%d %s: %+v %v", version, role, m, err)
			}
		}
		if _, err := gguf.ReadFileMetadata(path, 32); !errors.Is(err, gguf.ErrUnsupported) {
			t.Fatalf("text reader accepted a 5D tensor: %v", err)
		}
		for _, role := range []string{"text_encoder", "vision_encoder", "lora"} {
			if _, err := InspectLocalComponent(path, role); !errors.Is(err, gguf.ErrUnsupported) {
				t.Fatalf("%s accepted a 5D tensor: %v", role, err)
			}
		}
	}
	h3 := write(3, shape, "video_patch_proj.weight", "condition_proj.weight")
	if adapter := detectImageReferenceAdapter(h3); adapter == nil || adapter.family != "minimax-h3-image" {
		t.Fatal("lost the reference syntax for a diffusion checkpoint with a 5D filter")
	}
	for _, bad := range [][]uint64{{1, 1, 1, 2, 2, 2}, {1, 1, 2, 2, 3}, {1, 1, 2, 2, ^uint64(0)}} {
		if _, err := InspectLocalComponent(write(3, bad, "filter"), "diffusion_model"); !errors.Is(err, gguf.ErrUnsupported) {
			t.Fatalf("invalid shape %v: %v", bad, err)
		}
	}
}
