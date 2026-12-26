package server

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
)

// The worker writes exactly one GLB, one thumbnail and a small result record.
// Check the envelope before the atomic rename without reading vertex buffers
// back into RAM. Keep the layout in sync with mesh/formats.py and Wildgoose.
func verifyMeshOutput(dir string, req meshRequest) error {
	bad := errors.New("A geração 3D produziu arquivos incompletos ou incompatíveis.")
	for _, name := range []string{"result.json", "model.glb", "preview.png"} {
		st, err := os.Lstat(filepath.Join(dir, name))
		if err != nil || !st.Mode().IsRegular() || st.Size() == 0 {
			return bad
		}
		switch name {
		case "result.json":
			if st.Size() > 32768 {
				return bad
			}
		case "preview.png":
			if st.Size() > 512<<10 {
				return bad
			}
		}
	}
	record, err := os.ReadFile(filepath.Join(dir, "result.json"))
	var result struct {
		meshRequest
		Size                int64
		Vertices, Triangles uint32
		Native              uint32  `json:"native_triangles"`
		Elapsed             int64   `json:"elapsed_ms"`
		Allocated           *uint32 `json:"allocated_mib"`
		Reserved            *uint32 `json:"reserved_mib"`
	}
	req.BudgetMiB = 0
	if err != nil || json.Unmarshal(record, &result) != nil || result.meshRequest != req ||
		result.Size < 32 || result.Vertices == 0 || result.Triangles == 0 || result.Native == 0 ||
		result.Elapsed <= 0 || result.Allocated == nil || result.Reserved == nil {
		return bad
	}

	preview, err := os.ReadFile(filepath.Join(dir, "preview.png"))
	if err != nil {
		return bad
	}
	cfg, err := imageDecodeConfig(bytes.NewReader(preview), "image/png")
	if err != nil || cfg.Width != 256 || cfg.Height != 256 {
		return bad
	}
	if _, err := imageDecode(bytes.NewReader(preview), "image/png"); err != nil {
		return bad
	}

	file, err := os.Open(filepath.Join(dir, "model.glb"))
	if err != nil {
		return bad
	}
	defer file.Close()
	info, err := file.Stat()
	var h [20]byte
	if err != nil || info.Size() != result.Size {
		return bad
	}
	if _, err = io.ReadFull(file, h[:]); err != nil {
		return bad
	}
	le := binary.LittleEndian
	length := le.Uint32(h[12:])
	if string(h[:4]) != "glTF" || le.Uint32(h[4:]) != 2 || int64(le.Uint32(h[8:])) != result.Size ||
		length == 0 || length > 32768 || length%4 != 0 || string(h[16:]) != "JSON" {
		return bad
	}
	doc := make([]byte, length)
	var layout struct {
		Asset       struct{ Version string }
		Buffers     []struct{ ByteLength int64 }
		BufferViews []struct {
			Buffer, ByteOffset, ByteLength, ByteStride int64
		}
		Accessors []struct {
			BufferView, ComponentType int
			Count, ByteOffset         int64
			Type                      string
		}
		Meshes []struct {
			Primitives []struct {
				Attributes map[string]int
				Indices    int
			}
		}
	}
	if _, err = io.ReadFull(file, doc); err != nil || json.Unmarshal(doc, &layout) != nil ||
		layout.Asset.Version != "2.0" || len(layout.Buffers) != 1 ||
		len(layout.Meshes) != 1 || len(layout.Meshes[0].Primitives) != 1 {
		return bad
	}
	if _, err = io.ReadFull(file, h[:8]); err != nil || string(h[4:8]) != "BIN\x00" {
		return bad
	}
	// XYZ and normals, optional RGB, and three uint32 indices per face.
	geo := layout.Meshes[0].Primitives[0]
	keys := []string{"POSITION", "NORMAL"}
	if req.Color {
		keys = append(keys, "COLOR_0")
	}
	if len(geo.Attributes) != len(keys) || geo.Indices != len(keys) ||
		len(layout.BufferViews) != len(keys)+1 || len(layout.Accessors) != len(keys)+1 {
		return bad
	}
	var expected int64
	for i, acc := range layout.Accessors {
		view := layout.BufferViews[i]
		count, kind, component, width := int64(result.Vertices), "VEC3", 5126, int64(12)
		if i == geo.Indices {
			count, kind, component, width = int64(result.Triangles)*3, "SCALAR", 5125, 4
		} else if index, ok := geo.Attributes[keys[i]]; !ok || index != i {
			return bad
		}
		if acc.BufferView != i || acc.Count != count || acc.Type != kind || acc.ComponentType != component ||
			acc.ByteOffset != 0 || view.Buffer != 0 || view.ByteStride != 0 || view.ByteOffset != expected ||
			view.ByteLength != count*width || view.ByteLength > 64000000*4 {
			return bad
		}
		expected += view.ByteLength
	}
	if layout.Buffers[0].ByteLength != expected || int64(le.Uint32(h[:])) != expected || expected+int64(length)+28 != result.Size {
		return bad
	}
	return nil
}
