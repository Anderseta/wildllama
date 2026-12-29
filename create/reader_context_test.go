package create

import (
	"context"
	"errors"
	"io"
	"testing"
)

type cancellingBlobRead struct{ cancel context.CancelFunc }

func (r cancellingBlobRead) Read(p []byte) (int, error) {
	r.cancel()
	return copy(p, "last"), io.EOF
}
func TestCancelledBlobReadCannotCommitFinalBytes(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	_, err := io.Copy(io.Discard, ReaderWithContext(ctx, cancellingBlobRead{cancel}))
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancelled read completed with %v", err)
	}
}
