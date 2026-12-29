package transfer

import (
	"bytes"
	"context"
	"errors"
	"io"
	"testing"
	"testing/synctest"
	"time"
)

func TestDownloadIgnoresLocalBackpressure(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancelCause(t.Context())
		defer cancel(nil)
		d := &downloader{stallTimeout: time.Second, speeds: &speedTracker{speeds: []float64{1e6, 1e6, 1e6, 1e6, 1e6}}}
		payload := bytes.Repeat([]byte{7}, 65536)
		d.progress = newProgressTracker(int64(len(payload)), func(int64, int64) { time.Sleep(8 * time.Second) })
		var stored bytes.Buffer
		n, err := d.copy(ctx, cancel, &stored, bytes.NewReader(payload), io.Discard, int64(len(payload)))
		if err != nil || n != int64(len(payload)) || !bytes.Equal(stored.Bytes(), payload) || ctx.Err() != nil {
			t.Fatalf("canceled a healthy connection after %d bytes: %v, cause %v", n, err, context.Cause(ctx))
		}
	})
}

type trickleReader struct{}

func (trickleReader) Read(p []byte) (int, error) {
	time.Sleep(500 * time.Millisecond)
	return copy(p, "a"), nil
}

func TestDownloadStillDetectsNetworkTrickle(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		d := &downloader{stallTimeout: time.Second, speeds: &speedTracker{speeds: []float64{1000, 1000, 1000, 1000, 1000}}}
		ctx, cancel := context.WithCancelCause(t.Context())
		defer cancel(nil)
		n, err := d.copy(ctx, cancel, io.Discard, trickleReader{}, io.Discard, 100)
		if !errors.Is(err, errSlow) || n < 9 || n > 13 {
			t.Fatalf("received %d, want slow transfer: %v", n, err)
		}
	})
}
