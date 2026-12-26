package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/imagegen"
	"github.com/stretchr/testify/require"
)

func testModelDiskBudget(free *int64) *modelDiskBudget {
	return &modelDiskBudget{filesystem: func(string) (string, error) { return "fixture-volume", nil }, check: func(_ context.Context, _ string, remaining int64) error {
		if remaining > *free {
			return imagegen.ErrInsufficientDiskSpace
		}
		return nil
	}}
}

func TestModelDiskBudgetReservesAggregateAndReleasesWrittenBytes(t *testing.T) {
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "1")
	free := int64(100)
	budget := testModelDiskBudget(&free)
	first, err := budget.reserve(t.Context(), "first", 60)
	require.NoError(t, err)
	defer first.close()
	_, err = budget.reserve(t.Context(), "second", 50)
	require.ErrorIs(t, err, imagegen.ErrInsufficientDiskSpace)
	first.consume(40)
	free -= 40
	second, err := budget.reserve(t.Context(), "second", 40)
	require.NoError(t, err)
	second.close()
	second.close()
	require.Len(t, budget.active, 1)
	first.close()
	require.Empty(t, budget.active)
}

func TestModelDiskWriterDoesNotDoubleReserveRetryRanges(t *testing.T) {
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "1")
	free := int64(100)
	budget := testModelDiskBudget(&free)
	reservation, err := budget.reserve(t.Context(), "fixture", 10)
	require.NoError(t, err)
	defer reservation.close()
	part := &blobDownloadPart{}
	first := &modelDiskWriter{writer: io.Discard, reservation: reservation, part: part}
	_, err = first.Write([]byte("abc"))
	require.NoError(t, err)
	require.Equal(t, int64(7), reservation.remaining.Load())
	retry := &modelDiskWriter{writer: io.Discard, reservation: reservation, part: part}
	_, err = retry.Write([]byte("abcd"))
	require.NoError(t, err)
	require.Equal(t, int64(6), reservation.remaining.Load())
}

func TestModelDiskBudgetChecksUnknownLengthBeforePublishingReadBytes(t *testing.T) {
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "1")
	free := int64(5)
	budget := testModelDiskBudget(&free)
	reservation, err := budget.reserve(t.Context(), "fixture", 0)
	require.NoError(t, err)
	defer reservation.close()
	reader := &modelDiskReader{source: bytes.NewBufferString("abcdefgh"), reservation: reservation, unknown: true}
	buffer := make([]byte, 4)
	n, err := reader.Read(buffer)
	require.NoError(t, err)
	require.Equal(t, 4, n)
	free -= 4
	n, err = reader.Read(buffer)
	require.Zero(t, n)
	require.ErrorIs(t, err, imagegen.ErrInsufficientDiskSpace)
}

func TestModelDiskBudgetAmortizesChunkedImportChecks(t *testing.T) {
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "1")
	const size = 4 << 20
	free := int64(size)
	budget := testModelDiskBudget(&free)
	check, calls := budget.check, 0
	budget.check = func(ctx context.Context, path string, remaining int64) error {
		calls++
		return check(ctx, path, remaining)
	}
	reservation, err := budget.reserve(t.Context(), "fixture", 0)
	require.NoError(t, err)
	defer reservation.close()
	reader := &modelDiskReader{source: bytes.NewReader(make([]byte, size)), reservation: reservation, unknown: true}
	buffer := make([]byte, 32<<10)
	for free > 0 {
		n, err := reader.Read(buffer)
		require.NoError(t, err)
		require.Equal(t, len(buffer), n)
		require.GreaterOrEqual(t, reservation.remaining.Load(), int64(n))
		free -= int64(n)
	}
	_, err = reader.Read(buffer)
	require.ErrorIs(t, err, io.EOF)
	require.Zero(t, reservation.remaining.Load())
	require.LessOrEqual(t, calls, 6, "free-space queries per 4 MiB")
}

func TestModelDiskBudgetRechecksSlowImportAndKeepsOtherReservations(t *testing.T) {
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "1")
	free := int64(2 << 20)
	budget := testModelDiskBudget(&free)
	other, err := budget.reserve(t.Context(), "other", 100)
	require.NoError(t, err)
	defer other.close()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	reservation, err := budget.reserve(ctx, "fixture", 0)
	require.NoError(t, err)
	defer reservation.close()
	reader := &modelDiskReader{source: bytes.NewBufferString("abcdefgh"), reservation: reservation, unknown: true}
	buf := make([]byte, 2)
	_, err = reader.Read(buf)
	require.NoError(t, err)
	_, err = budget.reserve(t.Context(), "third", free-100)
	require.ErrorIs(t, err, imagegen.ErrInsufficientDiskSpace)
	// Another application filled most of the disk during a slow read.
	reservation.lastCheck = time.Now().Add(-2 * time.Second)
	free = 102
	n, err := reader.Read(buf)
	require.NoError(t, err)
	require.Equal(t, 2, n)
	require.Equal(t, int64(2), reservation.remaining.Load())
	free -= 2
	n, err = reader.Read(buf)
	require.Zero(t, n)
	require.ErrorIs(t, err, imagegen.ErrInsufficientDiskSpace)
	cancel()
	_, err = reader.Read(buf)
	require.ErrorIs(t, err, context.Canceled)
}

func TestModelDiskBudgetCanBeDisabled(t *testing.T) {
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "0")
	budget := &modelDiskBudget{}
	reservation, err := budget.reserve(t.Context(), "not-a-path", 100)
	require.NoError(t, err)
	require.Nil(t, reservation)
}

func TestCreateBlobDiskPreflightRejectsBeforeWriting(t *testing.T) {
	t.Setenv("WILDLLAMA_MIN_FREE_DISK_MIB", "1")
	models := t.TempDir()
	t.Setenv("OLLAMA_MODELS", models)
	previous := modelTransfersDisk
	t.Cleanup(func() { modelTransfersDisk = previous })
	free := int64(0)
	modelTransfersDisk = testModelDiskBudget(&free)
	payload := []byte("model-fixture")
	digest := fmt.Sprintf("sha256:%x", sha256.Sum256(payload))
	server := &Server{}
	router := gin.New()
	router.POST("/api/blobs/:digest", server.CreateBlobHandler)
	response := httptest.NewRecorder()
	router.ServeHTTP(response, httptest.NewRequest(http.MethodPost, "/api/blobs/"+digest, bytes.NewReader(payload)))
	require.Equal(t, http.StatusInsufficientStorage, response.Code, response.Body.String())
	entries, err := os.ReadDir(filepath.Join(models, "blobs"))
	require.NoError(t, err)
	require.Empty(t, entries)
}
