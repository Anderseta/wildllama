package imagegen

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"os"
	"testing"
	"testing/synctest"
	"time"

	"github.com/stretchr/testify/require"
)

// Models a transport that has already returned response headers and does
// not observe request cancellation until the consumer closes the body.
type delayedComponent struct {
	data   []byte
	gap    time.Duration
	closed chan struct{}
	first  bool
}

func (d *delayedComponent) Read(p []byte) (int, error) {
	if len(d.data) == 0 {
		return 0, io.EOF
	}
	if d.first {
		select {
		case <-d.closed:
			return 0, io.ErrClosedPipe
		case <-time.After(d.gap):
		}
	}
	d.first = true
	n := copy(p, d.data[:min(256, len(d.data))])
	d.data = d.data[n:]
	return n, nil
}

func (d *delayedComponent) Close() error {
	close(d.closed) // also fail on double close
	return nil
}

func TestComponentBodyCanBeInterruptedAfterHeaders(t *testing.T) {
	for _, mode := range []string{"stall", "cancel", "slow-but-progressing"} {
		t.Run(mode, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				data := modelBytes()
				asset := tinyDownload(t, data)
				body := &delayedComponent{data: data, gap: 4 * time.Minute, closed: make(chan struct{})}
				ctx, cancel := context.WithCancel(t.Context())
				defer cancel()
				client := &http.Client{Transport: testRoundTrip(func(r *http.Request) (*http.Response, error) {
					return &http.Response{StatusCode: 200, Body: body, ContentLength: asset.Size}, nil
				})}
				if mode == "cancel" {
					time.AfterFunc(time.Second, cancel)
				}
				if mode == "slow-but-progressing" {
					body.gap = time.Minute
				}
				start := time.Now()
				err := downloadComponent(ctx, client, "https://test.invalid", asset, func(p DownloadProgress) {
					if mode == "slow-but-progressing" && p.Phase == "downloading" {
						time.Sleep(4 * time.Minute) // no pending network read
					}
				})
				select {
				case <-body.closed:
				default:
					t.Fatal("response not closed")
				}
				switch mode {
				case "slow-but-progressing":
					require.NoError(t, err)
					require.FileExists(t, asset.Path)
					return
				case "stall":
					require.ErrorContains(t, err, "stalled")
					require.Equal(t, 2*time.Minute, time.Since(start))
				case "cancel":
					require.ErrorIs(t, err, context.Canceled)
					require.Equal(t, time.Second, time.Since(start))
				}
				require.NoFileExists(t, asset.Path)
				prefix, readErr := os.ReadFile(asset.Path + ".part")
				require.NoError(t, readErr)
				require.True(t, bytes.Equal(data[:256], prefix))
			})
		})
	}
}
