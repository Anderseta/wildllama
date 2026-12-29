package transfer

import (
	"bytes"
	"context"
	"errors"
	"io"
	"net/http"
	"testing"
	"testing/synctest"
	"time"
)

type pendingResponse struct {
	closed chan struct{}
	read   int
	data   []byte
}

func (p *pendingResponse) Read(dst []byte) (int, error) {
	if len(p.data) > 0 {
		n := copy(dst, p.data)
		p.read += n
		p.data = p.data[n:]
		return n, nil
	}
	select {
	case <-p.closed:
		return 0, io.ErrClosedPipe
	case <-time.After(time.Minute):
		return 0, io.EOF
	}
}

func (p *pendingResponse) Close() error { close(p.closed); return nil }

func TestDownloadCancelsUnresponsiveBody(t *testing.T) {
	dest := t.TempDir()
	blob, _ := createTestBlob(t, t.TempDir(), 128)
	synctest.Test(t, func(t *testing.T) {
		body := &pendingResponse{closed: make(chan struct{})}
		client := &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: 200, ContentLength: blob.Size, Body: body}, nil
		})}
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		time.AfterFunc(time.Second, cancel)
		start := time.Now()
		err := Download(ctx, DownloadOptions{Blobs: []Blob{blob}, BaseURL: "https://fixture.invalid", DestDir: dest, Client: client})
		if !errors.Is(err, context.Canceled) || time.Since(start) != time.Second {
			t.Fatalf("abandoned after %v: %v", time.Since(start), err)
		}
		select {
		case <-body.closed:
		default:
			t.Fatal("response still open")
		}
	})
}

func TestUploadAcknowledgementBounds(t *testing.T) {
	for _, size := range []int{0, 1 << 20} {
		synctest.Test(t, func(t *testing.T) {
			body := &pendingResponse{closed: make(chan struct{}), data: bytes.Repeat([]byte{'x'}, size)}
			client := &http.Client{Transport: roundTripFunc(func(*http.Request) (*http.Response, error) {
				return &http.Response{StatusCode: http.StatusCreated, ContentLength: -1, Body: body}, nil
			})}
			u := uploader{client: client, baseURL: "https://fixture.invalid", repository: "example/model"}
			start := time.Now()
			_, err := u.initUpload(t.Context(), Blob{Size: 128})
			if err != nil || time.Since(start) > 5*time.Second || body.read > 4096 {
				t.Errorf("consumed %d bytes in %v, err %v", body.read, time.Since(start), err)
			}
			select {
			case <-body.closed:
			default:
				t.Fatal("acknowledgement still open")
			}
		})
	}
}
