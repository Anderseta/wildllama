package llm

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"net/url"
	"reflect"
	"strconv"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"golang.org/x/sync/semaphore"
)

type tokenBatchReply string

func TestEmbeddingBatchLimitsMatchLaunch(t *testing.T) {
	for _, parallel := range []int{1, 2, 4, 64} {
		runner := &llamaServerRunner{launch: llamaServerLaunchConfig{
			embedding: true, numParallel: parallel,
			opts: api.Options{Runner: api.Runner{NumBatch: 2048, NumCtx: 256}},
		}}
		rows, tokens := runner.EmbeddingBatchLimits()
		if rows != min(parallel, 32) || tokens != min(2048, 256*parallel) {
			t.Errorf("parallel=%d: got %d rows, %d tokens", parallel, rows, tokens)
		}
	}
}

func (reply tokenBatchReply) RoundTrip(r *http.Request) (*http.Response, error) {
	r.Body.Close()
	return &http.Response{StatusCode: http.StatusOK, ContentLength: int64(len(reply)), Body: io.NopCloser(strings.NewReader(string(reply)))}, nil
}

func batchReplyTransport(wire string, chunked bool) nativeReplyFixture {
	length := int64(len(wire))
	if chunked {
		length = -1
	}
	return func(*http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, ContentLength: length, Body: io.NopCloser(strings.NewReader(wire))}, nil
	}
}

func TestNativeBatchBufferOwnership(t *testing.T) {
	r := packedReplyRunner(2, "")
	inputs := []string{"a", "b"}
	wire := packedReplyFixture(2, 768)
	r.client.Transport = batchReplyTransport(wire, true)
	vec, n, err := r.EmbeddingBatch(t.Context(), inputs)
	if err != nil || n != 14 || len(vec) != 2 {
		t.Fatalf("vectors=%d count=%d err=%v", len(vec), n, err)
	}
	row := "[" + strings.Repeat("1234,", 1024) + "9]"
	tokens := `{"tokens_batch":[` + row + `,[3]]}`
	r.client.Transport = batchReplyTransport(tokens, false)
	ids, err := r.TokenizeBatch(t.Context(), inputs)
	if err != nil || len(ids) != 2 || len(ids[0]) != 1025 {
		t.Fatalf("token reply: %v", err)
	}
	for _, text := range []string{wire + "{}", wire[:len(wire)-1] + `,"error":"failed"}`} {
		r.client.Transport = batchReplyTransport(text, true)
		if got, n, err := r.EmbeddingBatch(t.Context(), inputs); err == nil || got != nil || n != 0 {
			t.Fatal("accepted invalid embedding tail")
		}
	}
	if vec[1][384] != 0.5 || ids[0][0] != 1234 || ids[0][1024] != 9 || ids[1][0] != 3 {
		t.Fatal("later wire reads corrupted a returned batch")
	}
}

func TestNativeChunkedBatchBoundaries(t *testing.T) {
	const tokens = `{"tokens_batch":[[1,2]]}`
	for _, padding := range []int{0, 1<<20 - len(tokens), 1<<20 + 17} {
		wire := strings.Repeat(" ", padding) + tokens
		for _, cause := range []error{io.EOF, io.ErrUnexpectedEOF} {
			r := &http.Response{ContentLength: -1, Body: io.NopCloser(&finalNativeRead{data: wire, err: cause})}
			rows, err := decodeBatchTokenIDs(r, 1)
			if cause == io.EOF {
				if err != nil || !reflect.DeepEqual(rows, [][]int{{1, 2}}) {
					t.Fatalf("padding=%d rows=%v err=%v", padding, rows, err)
				}
			} else if rows != nil || !errors.Is(err, cause) {
				t.Fatalf("padding=%d lost final read error: %v", padding, err)
			}
		}
	}
}

func BenchmarkNativeBatchTransport(b *testing.B) {
	const rows = 16
	inputs := make([]string, rows)
	row := "[" + strings.Repeat("12345,", 255) + "19]"
	tokens := `{"tokens_batch":[` + strings.Repeat(row+",", rows-1) + row + "]}"
	vectors := packedReplyFixture(rows, 768)
	for _, framing := range []string{"sized", "chunked"} {
		b.Run("tokens/"+framing, func(b *testing.B) {
			r := packedReplyRunner(rows, "")
			r.client.Transport = batchReplyTransport(tokens, framing == "chunked")
			b.ReportAllocs()
			for b.Loop() {
				got, err := r.TokenizeBatch(b.Context(), inputs)
				if err != nil || len(got) != rows || got[rows-1][255] != 19 {
					b.Fatal(err)
				}
			}
		})
		b.Run("embeddings/"+framing, func(b *testing.B) {
			r := packedReplyRunner(rows, "")
			r.client.Transport = batchReplyTransport(vectors, framing == "chunked")
			b.ReportAllocs()
			for b.Loop() {
				got, n, err := r.EmbeddingBatch(b.Context(), inputs)
				if err != nil || n != rows*7 || len(got) != rows || got[rows-1][384] != rows-1.5 {
					b.Fatal(n, err)
				}
			}
		})
	}
}

func TestNativeTokenizeBatchInvalidFrame(t *testing.T) {
	for _, body := range []string{
		`{"tokens_batch":[[1]]}{"error":"late"}`,
		`{"tokens_batch":[[1]]}junk`,
		`{"tokens_batch":[[1, null]]}`,
		`{"tokens_batch":[[` + strings.Repeat("1,", 2048) + `2]]}{}`,
	} {
		r := &http.Response{Body: io.NopCloser(strings.NewReader(body)), ContentLength: int64(len(body))}
		if _, err := decodeBatchTokenIDs(r, 1); err == nil {
			t.Errorf("accepted invalid token reply %.50s", body)
		}
	}
}

func TestNativeEmbeddingErrorsOverrideSuccessData(t *testing.T) {
	for _, body := range []string{
		`{"error":"failed","data":[{"embedding":[1]}]}`,
		`{"data":[{"embedding":[1],"error":{"message":"failed"}}]}`,
		`[{"embedding":[1],"error":"failed"}]`,
	} {
		if rows, count, err := decodeEmbeddingResponse([]byte(body)); err == nil || !strings.Contains(err.Error(), "failed") || rows != nil || count != 0 {
			t.Errorf("single result=%v count=%d err=%v", rows, count, err)
		}
	}
	for _, body := range []string{
		`{"error":"failed","data":[{"index":0,"embedding":[1]},{"index":1,"embedding":[2]}]}`,
		`{"data":[{"index":0,"embedding":[1]},{"index":1,"embedding":[2],"error":{"message":"failed"}}]}`,
	} {
		runner := &llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(body)}, sem: semaphore.NewWeighted(2), launch: llamaServerLaunchConfig{embedding: true, numParallel: 2}}
		if rows, count, err := runner.EmbeddingBatch(t.Context(), []string{"a", "b"}); err == nil || !strings.Contains(err.Error(), "failed") || rows != nil || count != 0 {
			t.Errorf("batch result=%v count=%d err=%v", rows, count, err)
		}
		if !runner.sem.TryAcquire(2) {
			t.Fatal("failed batch retained slots")
		}
	}
	if _, _, err := decodeEmbeddingResponse([]byte(`{"error":null,"data":[{"embedding":[1],"error":null}]}`)); err != nil {
		t.Fatal(err)
	}
}

func TestNativeEmbeddingTokenUsage(t *testing.T) {
	for _, tc := range []struct {
		name, body string
		want       int
	}{
		{"legacy", `[{"embedding":[1],"tokens_evaluated":7}]`, 7},
		{"row only", `{"data":[{"embedding":[1],"tokens_evaluated":7}]}`, 7},
		{"total only", `{"data":[{"embedding":[1]}],"usage":{"prompt_tokens":7}}`, 7},
		{"negative row", `{"data":[{"embedding":[1],"tokens_evaluated":-1}]}`, -1},
		{"negative total", `{"data":[{"embedding":[1]}],"usage":{"prompt_tokens":-1}}`, -1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			vector, count, err := decodeEmbeddingResponse([]byte(tc.body))
			if tc.want < 0 {
				if err == nil || vector != nil || count != 0 {
					t.Fatalf("invalid usage accepted: %v, %d, %v", vector, count, err)
				}
			} else if err != nil || count != tc.want || len(vector) != 1 {
				t.Fatalf("vector=%v count=%d err=%v", vector, count, err)
			}
		})
	}
}

func TestNativeEmbeddingBatchTokenUsage(t *testing.T) {
	for _, tc := range []struct {
		name, row, usage string
		want             int
	}{
		{"rows only", `,"tokens_evaluated":3`, "", 5},
		{"zero total", `,"tokens_evaluated":3`, `,"usage":{"prompt_tokens":0}`, 5},
		{"missing row count", "", "", 0},
		{"authoritative total", "", `,"usage":{"prompt_tokens":7}`, 7},
		{"negative row", `,"tokens_evaluated":-3`, "", -1},
		{"negative total", "", `,"usage":{"prompt_tokens":-7}`, -1},
		{"overflow", fmt.Sprintf(`,"tokens_evaluated":%d`, math.MaxInt), "", -1},
	} {
		t.Run(tc.name, func(t *testing.T) {
			body := `{"data":[{"index":1,"embedding":[1],"tokens_evaluated":2},{"index":0,"embedding":[2]` + tc.row + `}]` + tc.usage + `}`
			s := &llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(body)}, sem: semaphore.NewWeighted(2), launch: llamaServerLaunchConfig{embedding: true, numParallel: 2}}
			vectors, count, err := s.EmbeddingBatch(t.Context(), []string{"a", "b"})
			if tc.want < 0 {
				if err == nil || vectors != nil || count != 0 {
					t.Fatalf("invalid usage accepted: %v, %d, %v", vectors, count, err)
				}
			} else if err != nil || count != tc.want || len(vectors) != 2 || vectors[0][0] != 2 {
				t.Fatalf("vectors=%v count=%d err=%v", vectors, count, err)
			}
			if !s.sem.TryAcquire(2) {
				t.Fatal("batch retained slots")
			}
		})
	}
}

func TestNativeEmbeddingRetryClassification(t *testing.T) {
	for _, tt := range []struct {
		status int
		body   string
		want   int
	}{
		{500, `{"error":{"message":"out of memory: context size too large"}}`, 507},
		{400, `{"error":"image dimensions too large"}`, 400},
		{400, `{"error":"invalid context length option"}`, 400},
		{500, `{"error":"backend failed","detail":"physical batch size"}`, 500},
		{503, `{"error":"input is too large to process"}`, 503},
		{400, `{"error":"input exceeds context size"}`, 413},
		{400, `{"error":"input too large"}`, 413},
		{500, `{"error":"context size exceeded"}`, 413},
		{400, `{"error":"prompt is too long for the configured context length"}`, 413},
	} {
		status, message := normalizeEmbeddingError(tt.status, []byte(tt.body))
		if status != tt.want || tt.want != 413 && message != extractLlamaServerErrorMessage([]byte(tt.body)) {
			t.Errorf("%s: status=%d message=%q want status=%d", tt.body, status, message, tt.want)
		}
	}
}

func TestNativeTokenizationBatchFailure(t *testing.T) {
	for _, body := range []string{`{"tokens":[]}`, `{"tokens_batch":[]}`, `{"tokens_batch":[[1]]}`, `{"tokens_batch":[[1],null]}`, `{}`} {
		runner := &llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(body)}}
		rows, err := runner.TokenizeBatch(t.Context(), []string{"a", "b"})
		legacy := body == `{"tokens":[]}`
		if rows != nil || err == nil || errors.Is(err, ErrTokenizationBatchUnsupported) != legacy {
			t.Errorf("reply=%s rows=%v err=%v", body, rows, err)
		}
	}
	for _, body := range []string{
		`{"tokens_batch":[[1]],"error":{"code":503,"message":"tokenizer failed"}}`,
		`{"tokens":[],"error":{"code":503,"message":"tokenizer failed"}}`,
	} {
		runner := &llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(body)}}
		rows, err := runner.TokenizeBatch(t.Context(), []string{"a"})
		var status api.StatusError
		if rows != nil || !errors.As(err, &status) || status.StatusCode != 503 || status.ErrorMessage != "tokenizer failed" {
			t.Errorf("rows=%v err=%v", rows, err)
		}
	}
}

func TestNativeTokenizeBatchLargeReplies(t *testing.T) {
	row := "[" + strings.Repeat("1234,", 1024) + "9]"
	for _, tc := range []struct {
		name, body string
		valid      bool
	}{
		{"compact", `{"tokens_batch":[` + row + `,[],[0,3]]}`, true},
		{"other-fields", `{"other":1, "tokens_batch":[` + row + `,null,[ -2, 1500000000 ]]}`, true},
		{"duplicate-key", `{"tokens_batch":[` + row + `,[],[0,3]],"tokens_batch":[[3],[2],[1]]}`, true},
		{"missing-row", `{"tokens_batch":[` + row + `,[]]}`, false},
		{"extra-row", `{"tokens_batch":[` + row + `,[],[],[]]}`, false},
		{"invalid-int", `{"tokens_batch":[` + row + `,[],[001]]}`, false},
		{"missing-comma", `{"tokens_batch":[` + row + `,[][]]}`, false},
		{"invalid-tail", `{"tokens_batch":[` + row + `,[],[]]`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			runner := llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(tc.body)}}
			got, err := runner.TokenizeBatch(t.Context(), []string{"a", "", "c"})
			if !tc.valid {
				if err == nil {
					t.Fatal("accepted invalid batch")
				}
				return
			}
			var want struct {
				Tokens [][]int `json:"tokens_batch"`
			}
			if jsonErr := json.Unmarshal([]byte(tc.body), &want); jsonErr != nil {
				t.Fatal(jsonErr)
			}
			if err != nil || !reflect.DeepEqual(want.Tokens, got) {
				t.Fatalf("batch decoding differs from encoding/json: %v", err)
			}
		})
	}
}

func BenchmarkNativeTokenizeBatchReply(b *testing.B) {
	for _, shape := range []struct{ rows, tokens int }{{1, 16}, {16, 256}, {64, 1024}} {
		inputs := make([]string, shape.rows)
		rows := make([][]int, shape.rows)
		for i := range rows {
			rows[i] = make([]int, shape.tokens)
			for j := range rows[i] {
				rows[i][j] = (i*71 + j*173) % 151000
			}
		}
		body, err := json.Marshal(map[string]any{"tokens_batch": rows})
		if err != nil {
			b.Fatal(err)
		}
		runner := llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(body)}}
		b.Run(fmt.Sprintf("%dx%d", shape.rows, shape.tokens), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				got, err := runner.TokenizeBatch(b.Context(), inputs)
				if err != nil || len(got) != shape.rows || len(got[0]) != shape.tokens {
					b.Fatalf("invalid batch: %v", err)
				}
			}
		})
	}
}

func TestNativeEmbeddingBatchOrderAndTokenization(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Error(err)
			return
		}
		if r.URL.Path == "/tokenize" {
			fmt.Fprint(w, `{"tokens_batch":[[1,2],[3]]}`)
			return
		}
		if body["encoding_format"] != "base64" || len(body["input"].([]any)) != 2 {
			t.Error("not a real array request")
		}
		fmt.Fprint(w, `{"data":[{"index":1,"embedding":[3,4]},{"index":0,"embedding":[1,2]}],"usage":{"prompt_tokens":5}}`)
	}))
	defer server.Close()
	address, _ := url.Parse(server.URL)
	port, _ := strconv.Atoi(address.Port())
	runner := &llamaServerRunner{port: port, sem: semaphore.NewWeighted(4), launch: llamaServerLaunchConfig{embedding: true, numParallel: 4, opts: api.Options{Runner: api.Runner{NumBatch: 512}}}}
	tokens, err := runner.TokenizeBatch(t.Context(), []string{"a", "b"})
	if err != nil || len(tokens) != 2 || len(tokens[0]) != 2 {
		t.Fatalf("tokenization: %v", err)
	}
	vectors, count, err := runner.EmbeddingBatch(t.Context(), []string{"a", "b"})
	if err != nil || count != 5 || vectors[0][0] != 1 || vectors[1][0] != 3 {
		t.Fatalf("embedding ordering or usage: %v", err)
	}
}

func TestPackedNativeEmbedding(t *testing.T) {
	bits := []uint32{0, 1, 0x80000000, 0x3eaaaaab, 0xc0000000, 0x7f7fffff}
	raw := make([]byte, 4*len(bits))
	for i, b := range bits {
		binary.NativeEndian.PutUint32(raw[i*4:], b)
	}
	encoded, err := json.Marshal(raw)
	if err != nil {
		t.Fatal(err)
	}
	body := []byte(fmt.Sprintf(`{"data":[{"embedding":%s,"tokens_evaluated":7}]}`, encoded))
	values, count, err := decodeEmbeddingResponse(body)
	if err != nil || count != 7 || len(values) != len(bits) {
		t.Fatalf("decode: %v, %d, %v", values, count, err)
	}
	for i, v := range values {
		if math.Float32bits(v) != bits[i] {
			t.Fatalf("element %d changed bits", i)
		}
	}
	for _, invalid := range []string{`"!"`, `"AA=="`, `""`} {
		body := []byte(fmt.Sprintf(`{"data":[{"embedding":%s}]}`, invalid))
		if _, _, err := decodeEmbeddingResponse(body); err == nil {
			t.Fatalf("accepted invalid packed vector %s", invalid)
		}
	}
	binary.NativeEndian.PutUint32(raw, 0x7fc00000)
	encoded, _ = json.Marshal(raw)
	var vector nativeEmbeddingVector
	if err := json.Unmarshal(encoded, &vector); err == nil {
		t.Fatal("accepted non-finite embedding")
	}
}

func TestDecodeSingleEmbeddingRejectsIncompleteResults(t *testing.T) {
	for _, body := range []string{`{"data":[{"embedding":null}]}`, `{"data":[{"embedding":[]}]}`, `[]`, `[{"embedding":[[]]}]`, `{"data":[{"embedding":[1]},{"embedding":[2]}]}`} {
		if _, _, err := decodeEmbeddingResponse([]byte(body)); err == nil {
			t.Errorf("accepted %s", body)
		}
	}
}

func TestPackedEmbeddingDecodeBlockBoundaries(t *testing.T) {
	for _, dims := range []int{191, 192, 193, 194, 195, 384} {
		raw := make([]byte, dims*4)
		for i := range dims {
			binary.NativeEndian.PutUint32(raw[4*i:], math.Float32bits(-float32(i)/777))
		}
		encoded := base64.StdEncoding.EncodeToString(raw)
		for _, content := range []string{encoded, encoded[:7] + "\r\n" + encoded[7:]} {
			wire, err := json.Marshal(content)
			if err != nil {
				t.Fatal(err)
			}
			var vector nativeEmbeddingVector
			if err := json.Unmarshal(wire, &vector); err != nil || len(vector) != dims {
				t.Fatalf("decoded %d dimensions as %d: %v", dims, len(vector), err)
			}
			for i, value := range vector {
				if math.Float32bits(value) != binary.NativeEndian.Uint32(raw[4*i:]) {
					t.Fatalf("float %d changed bits", i)
				}
			}
		}
	}
	// Padding can only terminate the entire vector, even if it lands
	// exactly at the boundary of two independently decoded blocks.
	var invalid nativeEmbeddingVector
	wire := `"` + strings.Repeat("AAAA", 255) + `AA==AAAAAA=="`
	if err := json.Unmarshal([]byte(wire), &invalid); err == nil {
		t.Fatal("accepted padding inside the vector")
	}
}

func BenchmarkPackedEmbeddingDecode(b *testing.B) {
	for _, dims := range []int{128, 768, 4096} {
		raw := make([]byte, 4*dims)
		for i := range dims {
			binary.NativeEndian.PutUint32(raw[4*i:], math.Float32bits(float32(i)/float32(dims)))
		}
		wire, err := json.Marshal(raw)
		if err != nil {
			b.Fatal(err)
		}
		b.Run(strconv.Itoa(dims), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				var vector nativeEmbeddingVector
				if err := json.Unmarshal(wire, &vector); err != nil || len(vector) != dims {
					b.Fatalf("decode %d dimensions: %v", dims, err)
				}
			}
		})
	}
}

func BenchmarkNativeEmbeddingBatchReply(b *testing.B) {
	const dims = 768
	for _, rows := range []int{1, 16} {
		inputs := make([]string, rows)
		data := make([]map[string]any, rows)
		for i := range data {
			raw := make([]byte, dims*4)
			binary.NativeEndian.PutUint32(raw, math.Float32bits(float32(i)))
			data[i] = map[string]any{"index": i, "embedding": raw}
		}
		wire, err := json.Marshal(map[string]any{"data": data})
		if err != nil {
			b.Fatal(err)
		}
		runner := llamaServerRunner{client: &http.Client{Transport: tokenBatchReply(wire)},
			sem: semaphore.NewWeighted(int64(rows)), launch: llamaServerLaunchConfig{embedding: true, numParallel: rows}}
		b.Run(fmt.Sprintf("%dx%d", rows, dims), func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				result, _, err := runner.EmbeddingBatch(b.Context(), inputs)
				if err != nil || len(result) != rows || len(result[rows-1]) != dims || result[rows-1][0] != float32(rows-1) {
					b.Fatal(len(result), err)
				}
			}
		})
	}
}

func TestNativeEmbeddingBatchRejectsAmbiguousResults(t *testing.T) {
	for name, reply := range map[string]string{
		"missing index":  `{"data":[{"embedding":[1]},{"index":1,"embedding":[2]}]}`,
		"null index":     `{"data":[{"index":null,"embedding":[1]},{"index":1,"embedding":[2]}]}`,
		"mixed widths":   `{"data":[{"index":1,"embedding":[1,2]},{"index":0,"embedding":[2]}]}`,
		"null component": `{"data":[{"index":0,"embedding":[null]},{"index":1,"embedding":[2]}]}`,
		"trailing data":  `{"data":[{"index":0,"embedding":[1]},{"index":1,"embedding":[2]}]}{}`,
	} {
		t.Run(name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { fmt.Fprint(w, reply) }))
			defer server.Close()
			address, _ := url.Parse(server.URL)
			port, _ := strconv.Atoi(address.Port())
			runner := &llamaServerRunner{port: port, sem: semaphore.NewWeighted(2), launch: llamaServerLaunchConfig{embedding: true, numParallel: 2}}
			if rows, count, err := runner.EmbeddingBatch(t.Context(), []string{"a", "b"}); err == nil || rows != nil || count != 0 {
				t.Fatalf("rows=%v count=%d err=%v", rows, count, err)
			}
		})
	}
}

func TestEmbeddingResponseRequiresOneCompleteVector(t *testing.T) {
	for _, body := range []string{`[{"embedding":[1,null]}]`, `[{"embedding":[[1,null]]}]`, `[{"embedding":[[1],[2]]}]`, `{"data":[{"index":1,"embedding":[1]}]}`, `{"data":[{"embedding":[1,null]}]}`} {
		if _, _, err := decodeEmbeddingResponse([]byte(body)); err == nil {
			t.Errorf("accepted %s", body)
		}
	}
	for _, body := range []string{`[{"embedding":[1,2]}]`, `[{"embedding":[[1,2]]}]`, `{"data":[{"embedding":[1,2]}]}`} {
		if v, _, err := decodeEmbeddingResponse([]byte(body)); err != nil || len(v) != 2 || v[0] != 1 || v[1] != 2 {
			t.Errorf("vector=%v err=%v", v, err)
		}
	}
}
