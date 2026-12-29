package transfer

import (
	"errors"
	"fmt"
	"net/http"
	"strconv"
	"strings"
)

// ErrInvalidDownloadRange means the server did not return the requested blob
// bytes. Retrying the same response cannot safely advance a partial download.
var ErrInvalidDownloadRange = errors.New("invalid blob download range")

// ValidateDownloadResponse checks a blob response before its body reaches disk.
// A full 200 response is allowed only for the entire blob; partial responses
// must identify the exact requested span. Unknown Content-Length (chunked HTTP)
// and unknown complete length in Content-Range remain supported.
func ValidateDownloadResponse(resp *http.Response, offset, size, total int64) error {
	got, err := DownloadResponseSize(resp, offset, size, total)
	if err == nil && got != size {
		return fmt.Errorf("%w: Content-Range does not match the requested bytes", ErrInvalidDownloadRange)
	}
	return err
}

// DownloadResponseSize accepts a contiguous prefix of a requested range
// for resumable multipart workers. The caller must verify the body against
// the returned length, then request the missing suffix before publishing.
func DownloadResponseSize(resp *http.Response, offset, size, total int64) (int64, error) {
	invalid := func(reason string) error { return fmt.Errorf("%w: %s", ErrInvalidDownloadRange, reason) }
	if resp == nil || offset < 0 || size < 0 || total < 0 || offset > total || size > total-offset {
		return 0, invalid("invalid expected byte range")
	}
	ranges := resp.Header.Values("Content-Range")
	switch resp.StatusCode {
	case http.StatusOK:
		if len(ranges) != 0 {
			return 0, invalid("unexpected Content-Range on a full response")
		}
		if offset != 0 || size != total {
			return 0, invalid("server ignored the requested byte range")
		}
	case http.StatusPartialContent:
		if len(ranges) != 1 {
			return 0, invalid("expected exactly one Content-Range")
		}
		fields := strings.Fields(ranges[0])
		if size == 0 || len(fields) != 2 || !strings.EqualFold(fields[0], "bytes") {
			return 0, invalid("missing or malformed Content-Range")
		}
		span, complete, ok := strings.Cut(fields[1], "/")
		if !ok {
			return 0, invalid("malformed Content-Range")
		}
		first, last, ok := strings.Cut(span, "-")
		start, firstErr := strconv.ParseUint(first, 10, 63)
		end, lastErr := strconv.ParseUint(last, 10, 63)
		if !ok || firstErr != nil || lastErr != nil || int64(start) != offset || int64(end) < offset || int64(end) >= offset+size {
			return 0, invalid("Content-Range does not match the requested bytes")
		}
		size = int64(end) - offset + 1
		if complete != "*" {
			length, err := strconv.ParseUint(complete, 10, 63)
			if err != nil || int64(length) != total {
				return 0, invalid("Content-Range does not match the expected blob size")
			}
		}
	default:
		return 0, fmt.Errorf("unexpected blob download status %d", resp.StatusCode)
	}
	if resp.ContentLength >= 0 && resp.ContentLength != size {
		return 0, invalid("Content-Length does not match the requested bytes")
	}
	return size, nil
}
