package transfer

import (
	"bytes"
	"crypto/sha256"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"
)

// Measure cold registry latency independently of the concurrency test.
// Only the initial request round-trip is simulated, not link bandwidth.
func BenchmarkRegistryBlobBatch(b *testing.B) {
	files := make(map[string][]byte)
	blobs := make([]Blob, 10)
	for i := range blobs {
		data := bytes.Repeat([]byte{byte(i)}, 1024+i*100)
		digest := fmt.Sprintf("sha256:%x", sha256.Sum256(data))
		files[digest] = data
		blobs[i] = Blob{Digest: digest, Size: int64(len(data))}
	}
	var requests atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		time.Sleep(100 * time.Millisecond)
		data, ok := files[filepath.Base(r.URL.Path)]
		if !ok {
			http.NotFound(w, r)
			return
		}
		w.Write(data)
	}))
	defer srv.Close()
	for b.Loop() {
		if err := Download(b.Context(), DownloadOptions{
			Blobs: blobs, BaseURL: srv.URL, DestDir: b.TempDir(), Concurrency: 4, BodyConcurrency: 4,
		}); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(requests.Load())/float64(b.N), "requests/op")
}
