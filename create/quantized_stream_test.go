package create

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"testing"

	st "github.com/ollama/ollama/fs/safetensors"
	"github.com/ollama/ollama/manifest"
)

// The synthetic saver replaces the native quantizer, exercising only the
// file handoff, storage, and cleanup.
func TestQuantizedBlobHandoff(t *testing.T) {
	const name = "linear.weight"
	payload, err := io.ReadAll(st.BuildPackedSafetensorsReaderWithMetadata([]*st.TensorData{
		st.NewTensorDataFromBytes(name, "U32", []int32{1, 2}, []byte{1, 2, 3, 4, 5, 6, 7, 8}),
		st.NewTensorDataFromBytes(name+".scale", "U8", []int32{1, 1}, []byte{0x35}),
	}, map[string]string{"quant_type": "nvfp4"}))
	if err != nil {
		t.Fatal(err)
	}
	sentinel := errors.New("storage failed")
	for _, tc := range []struct {
		step      string
		wantStore bool
		wantErr   error
	}{
		{"success", true, nil},
		{"save fails", false, sentinel},
		{"cancel after save", false, context.Canceled},
		{"cancel during read", true, context.Canceled},
		{"store fails", true, sentinel},
		{"truncate during read", true, io.ErrUnexpectedEOF},
	} {
		t.Run(tc.step, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			var path string
			save := func(p string) error {
				path = p
				if err := os.WriteFile(path, payload, 0o600); err != nil {
					return err
				}
				switch tc.step {
				case "save fails":
					return sentinel
				case "cancel after save":
					cancel()
				}
				return nil
			}
			stored := false
			store := blobStoreFunc(func(r io.Reader, media, key string) (LayerInfo, error) {
				stored = true
				if media != manifest.MediaTypeImageTensor || key != name {
					t.Fatalf("unexpected blob %s (%s)", key, media)
				}
				switch tc.step {
				case "store fails":
					return LayerInfo{}, sentinel
				case "cancel during read":
					if _, err := io.CopyN(io.Discard, r, 8); err != nil {
						t.Fatal(err)
					}
					cancel()
				case "truncate during read":
					if err := os.Truncate(path, int64(len(payload)-1)); err != nil {
						t.Fatal(err)
					}
				}
				data, err := io.ReadAll(r)
				if err == nil && !bytes.Equal(data, payload) {
					t.Fatalf("stored %d altered bytes", len(data))
				}
				return LayerInfo{Name: key, Size: int64(len(data))}, err
			})
			got, err := writeQuantizedBlob(ctx, name, store, save)
			if !errors.Is(err, tc.wantErr) || stored != tc.wantStore {
				t.Errorf("store called = %v, error = %v, want %v and %v", stored, err, tc.wantStore, tc.wantErr)
			}
			if err == nil && (got.Name != name || got.Size != int64(len(payload))) {
				t.Errorf("unexpected layer %+v", got)
			}
			if _, err := os.Stat(filepath.Dir(path)); !errors.Is(err, os.ErrNotExist) {
				t.Errorf("expected temporary directory cleanup, stat error = %v", err)
			}
		})
	}
}

func TestQuantizedBlobRejectsIncompleteOutput(t *testing.T) {
	store := newCaptureStore()
	const name = "linear.weight"
	_, err := writeQuantizedBlob(t.Context(), name, store, func(path string) error {
		td := st.NewTensorDataFromBytes(name, "U32", []int32{1, 1}, []byte{1, 2, 3, 4})
		data, err := io.ReadAll(td.SafetensorsReader())
		if err != nil {
			return err
		}
		return os.WriteFile(path, data[:len(data)-1], 0o600)
	})
	if err == nil || len(store.blobs) != 0 {
		t.Fatalf("incomplete output reached store, %d blobs, error = %v", len(store.blobs), err)
	}
}

func BenchmarkQuantizedBlobHandoff(b *testing.B) {
	for _, size := range []int32{1 << 20, 8 << 20} {
		b.Run(fmt.Sprintf("%dMiB", size>>20), func(b *testing.B) {
			const name = "linear.weight"
			td := st.NewTensorDataFromBytes(name, "U32", []int32{size / 1024, 256}, make([]byte, size))
			payload, err := io.ReadAll(td.SafetensorsReader())
			if err != nil {
				b.Fatal(err)
			}
			save := func(path string) error { return os.WriteFile(path, payload, 0o600) }
			store := blobStoreFunc(func(r io.Reader, _, _ string) (LayerInfo, error) {
				n, err := io.Copy(io.Discard, r)
				return LayerInfo{Size: n}, err
			})
			b.SetBytes(int64(len(payload)))
			b.ReportAllocs()
			for b.Loop() {
				if layer, err := writeQuantizedBlob(b.Context(), name, store, save); err != nil || layer.Size != int64(len(payload)) {
					b.Fatalf("handoff: %d bytes, %v", layer.Size, err)
				}
			}
		})
	}
}
