package llm

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/ollama/ollama/internal/streamio"
)

type emptyNativeRead struct {
	remaining int
	io.Reader
}

func (b *emptyNativeRead) Read(p []byte) (int, error) {
	if b.remaining > 0 {
		b.remaining--
		return 0, nil
	}
	return b.Reader.Read(p)
}

func TestNativeBodyChecksBufferedResults(t *testing.T) {
	const valid = "{\"tokens\":[42],\"tokens_batch\":[[42]],\"status\":\"ok\"}"
	for _, tc := range []struct {
		label        string
		delta, empty int
		want         error
	}{
		{"early-eof", 1, 0, io.ErrUnexpectedEOF},
		{"extra", -1, 0, streamio.ErrExcessLength},
		{"empty-reads", 0, 1100, io.ErrNoProgress},
		{"transient", 0, 2, nil},
	} {
		for _, size := range []int{128, 8192} {
			t.Run(fmt.Sprintf("%s-%d", tc.label, size), func(t *testing.T) {
				reply := valid + strings.Repeat(" ", size-len(valid))
				runner := &llamaServerRunner{client: &http.Client{Transport: nativeReplyFixture(func(*http.Request) (*http.Response, error) {
					return &http.Response{StatusCode: 200, ContentLength: int64(size + tc.delta), Body: io.NopCloser(&emptyNativeRead{tc.empty, strings.NewReader(reply)})}, nil
				})}}
				_, err := runner.Tokenize(t.Context(), "test")
				_, batchErr := runner.TokenizeBatch(t.Context(), []string{"test"})
				_, healthErr := runner.getServerStatus(t.Context())
				for name, got := range map[string]error{"tokens": err, "batch": batchErr, "health": healthErr} {
					if !errors.Is(got, tc.want) {
						t.Errorf("%s: got %v, want %v", name, got, tc.want)
					}
				}
			})
		}
	}
}

func TestBufferedNativeReplyLastRead(t *testing.T) {
	for _, size := range []int{128, 4096, 1048577, 9 << 20} {
		data := strings.Repeat("x", size)
		for _, delta := range []int{-1, 0, 1} {
			_, err := readNativeReply(strings.NewReader(data), int64(size+delta))
			if !errors.Is(err, map[int]error{-1: streamio.ErrExcessLength, 1: io.ErrUnexpectedEOF}[delta]) {
				t.Errorf("size=%d delta=%d got %v", size, delta, err)
			}
		}
		_, err := readNativeReply(&finalNativeRead{data: data, err: io.ErrClosedPipe}, int64(size))
		if !errors.Is(err, io.ErrClosedPipe) {
			t.Errorf("lost late error for %d: %v", size, err)
		}
	}
}

func TestCompactTokenForwardMatchesIntegerPath(t *testing.T) {
	compare := func(data []byte) {
		t.Helper()
		values, want, valid := readCompactTokenIDs(data, false)
		got, count, ok := readCompactTokenIDs(data, true)
		var decoded []int
		if valid && (json.Unmarshal(data, &decoded) != nil || !slices.Equal(values, decoded)) {
			t.Fatalf("invalid compact decode %q: %v, reference %v", data, values, decoded)
		}
		if valid != ok || ok && (got != nil || count != want || count != len(values)) {
			t.Fatalf("wire %q: decoded %v/%d, forwarded %v/%d", data, valid, want, ok, count)
		}
	}
	for _, original := range []string{"[1]", "[123456789,3,0,17,100000,9403,8]", "[0000000,9]", "[1234567890]", "[0,0,0,0,0,0,0,0]"} {
		data := []byte(original)
		compare(data)
		for i := range data {
			for b := range 256 {
				data[i] = byte(b)
				compare(data)
			}
			data[i] = original[i]
		}
	}
}

func TestCompactTokenIntegerRange(t *testing.T) {
	ids := []int{0, 9, 10, 99, 100, 101, 999, 1000, 10000, 100000, 1000000, 10000000, 99999999, 999999999}
	for i := range 200000 {
		ids = append(ids, i, int((int64(i)*499979)%1000000000))
	}
	data, err := json.Marshal(ids)
	if err != nil {
		t.Fatal(err)
	}
	got, ok := compactTokenIDs(data)
	if !ok || !slices.Equal(got, ids) {
		t.Fatal("integer ID conversion changed token list")
	}
}

func BenchmarkReadNativeReply(b *testing.B) {
	for _, size := range []int{256, 384 << 10, 2800 << 10} {
		data := bytes.Repeat([]byte("a"), size)
		b.Run(fmt.Sprint(size), func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(size))
			for b.Loop() {
				got, err := readNativeReply(bytes.NewReader(data), int64(size))
				if err != nil || len(got) != size {
					b.Fatal(len(got), err)
				}
			}
		})
	}
}
