package llm

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"

	"github.com/ollama/ollama/api"
)

// ErrTokenizationBatchUnsupported identifies older runners that ignored
// "contents" and returned the single-input "tokens" envelope.
var ErrTokenizationBatchUnsupported = errors.New("runner does not support batch tokenization")

// A non-null error overrides any data in the same reply, even after HTTP 200.
// Use this on the envelope and on individual rows to reject partial results.
type nativeEmbeddingError struct{}

func (*nativeEmbeddingError) UnmarshalJSON(raw []byte) error {
	status := nativeErrorStatus(raw, "native embedding request failed")
	status.StatusCode, status.ErrorMessage = normalizeEmbeddingMessage(status.StatusCode, status.ErrorMessage)
	return status
}

const maxNativeEmbeddingRows = 32

func (s *llamaServerRunner) EmbeddingBatchLimits() (int, int) {
	if !s.launch.embedding {
		return 1, 0
	}
	// Match the actual -b and -ub passed to llama-server. A single slot
	// cannot batch rows, but still has a physical limit for 413 retries.
	return min(max(s.launch.numParallel, 1), maxNativeEmbeddingRows), embeddingBatchSize(s.launch.opts, s.launch.numParallel)
}

type nativeTokenBatchRequest struct {
	Contents []string `json:"contents"`
}

// For a large batch of plain documents the strings are already wire-ready.
// Encode the small typed header as usual and copy the text just once. Keep
// the standard encoder for small jobs, escapes and nonstandard inputs.
func encodeNativeBatch(input any) (*bytes.Buffer, error) {
	var texts []string
	switch req := input.(type) {
	case nativeTokenBatchRequest:
		texts = req.Contents
	case nativeEmbeddingRequest:
		texts, _ = req.Input.([]string)
	}
	size := 0
	for _, text := range texts {
		size += len(text)
	}
	if size < 8192 {
		return encodeNativeInput(input)
	}
	for _, text := range texts {
		if !nativePlainText(text) {
			return encodeNativeInput(input)
		}
	}
	var header any = nativeTokenBatchRequest{}
	if req, ok := input.(nativeEmbeddingRequest); ok {
		req.Input = nil
		header = req
	}
	frame, err := encodeNativeInput(header)
	if err != nil {
		return nil, err
	}
	prefix, ok := bytes.CutSuffix(frame.Bytes(), []byte(`null}`))
	if !ok {
		return encodeNativeInput(input)
	}
	buf := make([]byte, 0, len(prefix)+size+3*len(texts)+2)
	buf = append(buf, prefix...)
	buf = append(buf, '[')
	for i, text := range texts {
		if i != 0 {
			buf = append(buf, ',')
		}
		buf = append(buf, '"')
		buf = append(buf, text...)
		buf = append(buf, '"')
	}
	return bytes.NewBuffer(append(buf, ']', '}')), nil
}

func (s *llamaServerRunner) batchJSON(ctx context.Context, route string, input any, decode func(*http.Response) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	data, err := encodeNativeBatch(input)
	if err != nil {
		return err
	}
	req, err := s.newNativePost(ctx, route, data)
	if err != nil {
		return err
	}
	response, err := s.doNative(req)
	if err != nil {
		return err
	}
	if response.StatusCode >= 400 {
		body, err := readNativeResponse(ctx, response)
		if err != nil {
			return err
		}
		status, message := normalizeEmbeddingError(response.StatusCode, body)
		return api.StatusError{StatusCode: status, ErrorMessage: message}
	}
	defer response.Body.Close()
	return decode(response)
}

func (s *llamaServerRunner) TokenizeBatch(ctx context.Context, inputs []string) ([][]int, error) {
	if len(inputs) == 0 || len(inputs) > 64 {
		return nil, fmt.Errorf("tokenization batch must contain 1 to 64 strings")
	}
	var result [][]int
	err := s.batchJSON(ctx, "/tokenize", nativeTokenBatchRequest{inputs}, func(r *http.Response) error {
		var err error
		result, err = decodeBatchTokenIDs(r, len(inputs))
		return err
	})
	if err != nil {
		return nil, err
	}
	for i, ids := range result {
		// Legacy runners may represent an empty input as a null row.
		// For actual text this would silently undercount the batch.
		if ids == nil && inputs[i] != "" {
			return nil, fmt.Errorf("missing tokens for input %d", i)
		}
	}
	return result, nil
}

func decodeBatchTokenIDs(r *http.Response, count int) ([][]int, error) {
	batch, err := readNativeBatch(r)
	if err != nil {
		return nil, err
	}
	defer batch.release()
	if rows, ok := compactTokenBatch(batch.body, count); ok {
		return rows, nil
	}
	var response struct {
		Tokens []nativeTokenIDs      `json:"tokens_batch"`
		Legacy nativeTokenIDs        `json:"tokens"`
		Error  *nativeEmbeddingError `json:"error"`
	}
	if err := batch.decode(&response, "tokenization batch"); err != nil {
		return nil, err
	}
	if response.Tokens == nil && response.Legacy != nil {
		return nil, ErrTokenizationBatchUnsupported
	}
	if len(response.Tokens) != count {
		return nil, fmt.Errorf("invalid tokenization batch length")
	}
	result := make([][]int, len(response.Tokens))
	for i, tokens := range response.Tokens {
		result[i] = tokens
	}
	return result, nil
}

// Interleaved documents can share different sets of instructions. Keep one
// tokenizer window of validated rows, borrowing the wire only during decode.
type tokenPrefixWindow [8][]byte

func (w *tokenPrefixWindow) match(row []byte, index int) (source, start int) {
	const block = 128
	matched := 0
	for i := index - 1; i >= max(0, index-len(w)) && len(row)-matched >= block; i-- {
		prev := w[i%len(w)]
		// Probe the first block past the best match. A candidate that
		// extends it must also match every earlier byte, including '['.
		next := matched + block
		if len(prev) < next || !bytes.Equal(row[matched:next], prev[matched:next]) ||
			!bytes.Equal(row[:matched], prev[:matched]) {
			continue
		}
		source, matched = i, next
		limit := min(len(row), len(prev))
		// Long instructions often span several KiB. Compare them in
		// larger runs, then refine the first mismatch at block precision.
		const run = 16 * block
		for limit-matched >= run && bytes.Equal(row[matched:matched+run], prev[matched:matched+run]) {
			matched += run
		}
		for limit-matched >= block && bytes.Equal(row[matched:matched+block], prev[matched:matched+block]) {
			matched += block
		}
	}
	if matched == 0 {
		return 0, 1
	}
	// Only reuse complete IDs, leaving any partial ID for validation.
	return source, bytes.LastIndexByte(row[:matched], ',') + 1
}

func compactTokenBatch(data []byte, count int) ([][]int, bool) {
	const prefix = `{"tokens_batch":[`
	rows, ok := bytes.CutPrefix(data, []byte(prefix))
	if !ok {
		return nil, false
	}
	result := make([][]int, count)
	// Commas separate IDs or rows. One plus their count is exact for
	// nonempty rows and reserves one extra slot for each empty row.
	// Bound storage that a caller retaining just one row can keep live.
	var flat []int
	if count > 1 && len(rows) <= maxBatchScratch {
		if n := 1 + bytes.Count(rows, []byte(",")); n <= 64<<10 && n <= len(rows)/2 {
			flat = make([]int, 0, n)
		}
	}
	var recent tokenPrefixWindow
	for i := range result {
		if i != 0 {
			rows, ok = bytes.CutPrefix(rows, []byte(","))
			if !ok {
				return nil, false
			}
		}
		end := bytes.IndexByte(rows, ']')
		if end < 0 {
			return nil, false
		}
		row := rows[:end+1]
		if bytes.Equal(row, []byte("[]")) {
			result[i] = []int{}
		} else {
			start, dst := 1, flat
			if flat != nil && i > 0 {
				var source int
				source, start = recent.match(row, i)
				if start > 1 {
					n := bytes.Count(row[:start], []byte(","))
					dst = append(dst, result[source][:n]...)
				}
			}
			ids, _, ok := readCompactTokenIDsInto(row, false, start, dst)
			if !ok {
				return nil, false
			}
			result[i] = ids[:len(ids):len(ids)]
			if flat != nil {
				flat = ids[len(ids):]
			}
		}
		recent[i%len(recent)] = row
		rows = rows[end+1:]
	}
	return result, bytes.Equal(rows, []byte("]}"))
}

type nativeEmbeddingRow struct {
	Error           *nativeEmbeddingError `json:"error"`
	Embedding       nativeEmbeddingVector `json:"embedding"`
	Index           *int                  `json:"index"`
	TokensEvaluated *int                  `json:"tokens_evaluated"`
}

type nativeEmbeddingResponse struct {
	Error *nativeEmbeddingError `json:"error"`
	Data  []nativeEmbeddingRow  `json:"data"`
	Usage struct {
		PromptTokens int `json:"prompt_tokens"`
	} `json:"usage"`
}

// Match only the ordered base64 envelope from format_embeddings_response_oaicompat.
// Locate the quoted vectors without scanning every base64 character as JSON.
// Unknown fields (including errors) or incomplete frames use the regular decoder.
func compactEmbeddingReply(body []byte, rows int) (nativeEmbeddingResponse, bool) {
	f := nativeTokenFrame(body)
	if rows < 1 || rows > maxNativeEmbeddingRows ||
		!f.take(`{"model":`) || f.text(nil) == nil ||
		!f.take(`,"object":"list","usage":{"prompt_tokens":`) {
		return nativeEmbeddingResponse{}, false
	}
	var res nativeEmbeddingResponse
	if !f.readCount(&res.Usage.PromptTokens) || !f.take(`,"total_tokens":`) || !f.number() || !f.take(`},"data":[`) {
		return nativeEmbeddingResponse{}, false
	}
	var vectors [maxNativeEmbeddingRows][]byte
	res.Data = make([]nativeEmbeddingRow, rows)
	for i := range res.Data {
		if (i != 0 && !f.take(",")) || !f.take(`{"embedding":"`) {
			return nativeEmbeddingResponse{}, false
		}
		end := bytes.IndexByte(f, '"')
		if end < 0 {
			return nativeEmbeddingResponse{}, false
		}
		vectors[i], f = f[:end], f[end+1:]
		var counts struct{ index, tokens int }
		if !f.take(`,"index":`) || !f.readCount(&counts.index) ||
			!f.take(`,"object":"embedding","encoding_format":"base64","tokens_evaluated":`) ||
			!f.readCount(&counts.tokens) || !f.take("}") {
			return nativeEmbeddingResponse{}, false
		}
		res.Data[i].Index, res.Data[i].TokensEvaluated = &counts.index, &counts.tokens
	}
	if !f.take("]}") || len(f) != 0 {
		return nativeEmbeddingResponse{}, false
	}
	for i, raw := range vectors[:rows] {
		// The base64 decoder accepts raw line breaks, which JSON forbids.
		if bytes.IndexByte(raw, '\r') >= 0 || bytes.IndexByte(raw, '\n') >= 0 ||
			res.Data[i].Embedding.decodeBase64(raw) != nil {
			return nativeEmbeddingResponse{}, false
		}
	}
	return res, true
}

func (r *nativeEmbeddingResponse) tokenCount() (int, error) {
	if r.Usage.PromptTokens < 0 {
		return 0, errors.New("negative embedding token count")
	}
	// Some runners omit usage. Only substitute a complete sum, since
	// reporting a subtotal as the batch total would undercount the prompt.
	total, complete := 0, true
	for _, item := range r.Data {
		if item.TokensEvaluated == nil {
			complete = false
			continue
		}
		n := *item.TokensEvaluated
		if n < 0 || n > math.MaxInt-total {
			return 0, errors.New("invalid embedding row token count")
		}
		total += n
	}
	if r.Usage.PromptTokens > 0 || !complete {
		return r.Usage.PromptTokens, nil
	}
	return total, nil
}

func (s *llamaServerRunner) EmbeddingBatch(ctx context.Context, inputs []string) ([][]float32, int, error) {
	maximum, _ := s.EmbeddingBatchLimits()
	if len(inputs) == 0 || len(inputs) > maximum {
		return nil, 0, fmt.Errorf("embedding batch exceeds %d sequences", maximum)
	}
	if err := s.acquireSlots(ctx, int64(len(inputs))); err != nil {
		return nil, 0, err
	}
	defer s.sem.Release(int64(len(inputs)))
	defer s.status.beginRuntimeRequest(api.RequestID(ctx))()
	request := newNativeEmbeddingRequest(inputs, s.rawEmbeddings)
	var response nativeEmbeddingResponse
	if err := s.batchJSON(ctx, "/v1/embeddings", request, func(r *http.Response) error {
		batch, err := readNativeBatch(r)
		if err != nil {
			return err
		}
		defer batch.release()
		if packed, ok := compactEmbeddingReply(batch.body, len(inputs)); ok {
			response = packed
			return nil
		}
		return batch.decode(&response, "embedding batch")
	}); err != nil {
		return nil, 0, err
	}
	if len(response.Data) != len(inputs) {
		return nil, 0, fmt.Errorf("invalid embedding batch length")
	}
	result := make([][]float32, len(inputs))
	width := len(response.Data[0].Embedding)
	for _, item := range response.Data {
		// A single legacy result is unambiguous even without an index.
		index := 0
		if item.Index != nil {
			index = *item.Index
		} else if len(result) > 1 {
			return nil, 0, fmt.Errorf("missing embedding batch index")
		}
		if index < 0 || index >= len(result) || result[index] != nil {
			return nil, 0, fmt.Errorf("invalid embedding batch index")
		}
		if width == 0 || len(item.Embedding) != width {
			return nil, 0, fmt.Errorf("invalid embedding batch dimensions")
		}
		result[index] = item.Embedding
	}
	count, err := response.tokenCount()
	if err != nil {
		return nil, 0, err
	}
	return result, count, nil
}
