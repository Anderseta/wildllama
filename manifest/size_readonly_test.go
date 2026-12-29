package manifest

import (
	"math"
	"sync"
	"testing"
)

func TestManifestSizeDoesNotPublishInvalidTotals(t *testing.T) {
	for _, m := range []*Manifest{
		{Config: Layer{Size: -1}, Layers: []Layer{{Size: 1024}}},
		{Config: Layer{Size: 1}, Layers: []Layer{{Size: -2}}},
		{Config: Layer{Size: 1}, Layers: []Layer{{Size: math.MaxInt64}}},
	} {
		if size := m.Size(); size != 0 {
			t.Errorf("published %d bytes for invalid layer sizes", size)
		}
	}
}

func TestManifestSizeDoesNotModifyLayerBackingArray(t *testing.T) {
	backing := []Layer{{Size: 2}, {Size: 3}, {Size: 4}, {Digest: "sentinel", Size: 99}}
	manifest := &Manifest{Layers: backing[:3], Config: Layer{Digest: "config", Size: 5}}
	var readers sync.WaitGroup
	for range 16 {
		readers.Go(func() {
			for range 100 {
				if got := manifest.Size(); got != 14 {
					t.Errorf("manifest size = %d, want 14", got)
				}
			}
		})
	}
	readers.Wait()
	if backing[3].Digest != "sentinel" || backing[3].Size != 99 {
		t.Fatal("read-only size lookup modified shared layer storage")
	}
}

func BenchmarkManifestSizeReadOnly(b *testing.B) {
	manifest := &Manifest{Layers: make([]Layer, 128), Config: Layer{Size: 100}}
	for i := range manifest.Layers {
		manifest.Layers[i].Size = 100
	}
	b.ReportAllocs()
	for b.Loop() {
		if got := manifest.Size(); got != 12900 {
			b.Fatal(got)
		}
	}
}
