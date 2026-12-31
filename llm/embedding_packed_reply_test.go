package llm

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"reflect"
	"strings"
	"testing"

	"golang.org/x/sync/semaphore"
)

// Match format_embeddings_response_oaicompat in the pinned llama-server.
func packedReplyFixture(rows, dims int) string {
	var s strings.Builder
	fmt.Fprintf(&s, `{"model":"local","object":"list","usage":{"prompt_tokens":%d,"total_tokens":%d},"data":[`, rows*7, rows*7)
	raw := make([]byte, dims*4)
	for i := range rows {
		if i > 0 {
			s.WriteByte(',')
		}
		for j := range dims {
			binary.NativeEndian.PutUint32(raw[j*4:], math.Float32bits(float32(i)-float32(j)/float32(dims)))
		}
		fmt.Fprintf(&s, `{"embedding":"%s","index":%d,"object":"embedding","encoding_format":"base64","tokens_evaluated":7}`, base64.StdEncoding.EncodeToString(raw), i)
	}
	return s.String() + `]}`
}

func packedReplyRunner(rows int, wire string) *llamaServerRunner {
	return &llamaServerRunner{
		client: &http.Client{Transport: tokenBatchReply(wire)},
		sem:    semaphore.NewWeighted(int64(rows)),
		launch: llamaServerLaunchConfig{embedding: true, numParallel: rows},
	}
}

func TestNativePackedReplyParity(t *testing.T) {
	for _, rows := range []int{1, 2, 32} {
		wire := packedReplyFixture(rows, 193)
		for _, body := range []string{
			wire,
			strings.Replace(wire, `"local"`, `"local\\path"`, 1),
			strings.Replace(wire, `"embedding":"`, `"embedding":"\r\n`, 1),
			strings.Replace(wire, fmt.Sprintf(`"prompt_tokens":%d`, rows*7), `"prompt_tokens":0`, 1),
		} {
			var want nativeEmbeddingResponse
			if err := json.Unmarshal([]byte(body), &want); err != nil {
				t.Fatal(err)
			}
			got, n, err := packedReplyRunner(rows, body).EmbeddingBatch(t.Context(), make([]string, rows))
			if err != nil || n != rows*7 || len(got) != rows {
				t.Fatalf("rows=%d tokens=%d err=%v", len(got), n, err)
			}
			for i, row := range want.Data {
				if !reflect.DeepEqual(got[i], []float32(row.Embedding)) {
					t.Fatalf("row %d differs from JSON", i)
				}
			}
			if rows == 1 {
				single, tokens, err := decodeEmbeddingResponse([]byte(body))
				if err != nil || tokens != n || !reflect.DeepEqual(single, got[0]) {
					t.Fatalf("single reply mismatch: tokens=%d err=%v", tokens, err)
				}
			}
		}
	}
}

func TestNativePackedReplyInvalid(t *testing.T) {
	wire := packedReplyFixture(1, 1)
	var nonfinite [4]byte
	binary.NativeEndian.PutUint32(nonfinite[:], 0x7f800000)
	for name, body := range map[string]string{
		"truncated":           wire[:len(wire)-1],
		"extra":               wire + "{}",
		"outer error":         wire[:len(wire)-1] + `,"error":"failed"}`,
		"row error":           strings.Replace(wire, `"tokens_evaluated":7`, `"tokens_evaluated":7,"error":"failed"`, 1),
		"raw newline":         strings.Replace(wire, "AAAAAA==", "AAAA\n\n\n\nAA==", 1),
		"raw carriage return": strings.Replace(wire, "AAAAAA==", "AAAA\r\r\r\rAA==", 1),
		"nonfinite":           strings.Replace(wire, "AAAAAA==", base64.StdEncoding.EncodeToString(nonfinite[:]), 1),
		"bad index":           strings.Replace(wire, `"index":0`, `"index":1`, 1),
		"leading zero":        strings.Replace(wire, `"index":0`, `"index":00`, 1),
		"negative count":      strings.Replace(wire, `"tokens_evaluated":7`, `"tokens_evaluated":-1`, 1),
		"overflow":            strings.Replace(wire, `"prompt_tokens":7`, `"prompt_tokens":999999999999999999999`, 1),
	} {
		if v, n, err := decodeEmbeddingResponse([]byte(body)); err == nil || v != nil || n != 0 {
			t.Errorf("%s: accepted invalid single embedding", name)
		}
		if v, n, err := packedReplyRunner(1, body).EmbeddingBatch(t.Context(), []string{"a"}); err == nil || v != nil || n != 0 {
			t.Errorf("%s: accepted invalid batch", name)
		}
	}
}

func BenchmarkNativePackedReply(b *testing.B) {
	for _, shape := range []struct{ rows, dims int }{{1, 768}, {1, 4096}, {16, 768}, {32, 4096}} {
		rows, dims := shape.rows, shape.dims
		wire := packedReplyFixture(rows, dims)
		b.Run(fmt.Sprintf("%dx%d", rows, dims), func(b *testing.B) {
			b.ReportAllocs()
			if rows == 1 {
				body := []byte(wire)
				for b.Loop() {
					v, n, err := decodeEmbeddingResponse(body)
					if err != nil || n != 7 || len(v) != dims || v[dims/2] != -0.5 {
						b.Fatal(n, err)
					}
				}
				return
			}
			inputs := make([]string, rows)
			runner := packedReplyRunner(rows, wire)
			for b.Loop() {
				v, n, err := runner.EmbeddingBatch(b.Context(), inputs)
				if err != nil || n != 7*rows || len(v) != rows || len(v[rows-1]) != dims || v[rows-1][dims/2] != float32(rows)-1.5 {
					b.Fatal(n, err)
				}
			}
		})
	}
}
