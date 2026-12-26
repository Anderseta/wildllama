package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/ollama/ollama/api"
)

// ErrTokenizationBatchUnsupported identifies older runners that ignored
// "contents" and returned the single-input "tokens" envelope.
var ErrTokenizationBatchUnsupported = errors.New("runner does not support batch tokenization")

// A non-null error overrides any data in the same reply, even after HTTP 200.
// Use this on the envelope and on individual rows to reject partial results.
type nativeEmbeddingError struct{}

func (*nativeEmbeddingError) UnmarshalJSON(raw []byte) error {
	var detail struct {
		Code    int    `json:"code"`
		Message string `json:"message"`
	}
	if raw[0] == '"' {
		_ = json.Unmarshal(raw, &detail.Message)
	} else {
		_ = json.Unmarshal(raw, &detail)
	}
	if detail.Code < 400 || detail.Code > 599 {
		detail.Code = http.StatusInternalServerError
	}
	message := strings.TrimSpace(detail.Message)
	if message == "" {
		message = "native embedding request failed"
	}
	status, message := normalizeEmbeddingMessage(detail.Code, message)
	return api.StatusError{StatusCode: status, ErrorMessage: message}
}

func (s *llamaServerRunner) EmbeddingBatchLimits() (int, int) {
	if !s.launch.embedding || s.launch.numParallel < 2 {
		return 1, 0
	}
	physical := s.launch.opts.NumBatch
	if s.launch.opts.NumUbatch > 0 {
		physical = min(physical, s.launch.opts.NumUbatch)
	}
	return min(s.launch.numParallel, 32), physical
}

func (s *llamaServerRunner) batchJSON(ctx context.Context, route string, input any, decode func(*http.Response) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	data, err := json.Marshal(input)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d%s", s.port, route), bytes.NewReader(data))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	response, err := s.httpClient().Do(req)
	if err != nil {
		return err
	}
	defer response.Body.Close()
	if response.StatusCode >= 400 {
		body, err := io.ReadAll(io.LimitReader(response.Body, 64*1024))
		if err != nil {
			return err
		}
		status, message := normalizeEmbeddingError(response.StatusCode, body)
		return api.StatusError{StatusCode: status, ErrorMessage: message}
	}
	return decode(response)
}

func (s *llamaServerRunner) TokenizeBatch(ctx context.Context, inputs []string) ([][]int, error) {
	if len(inputs) == 0 || len(inputs) > 64 {
		return nil, fmt.Errorf("tokenization batch must contain 1 to 64 strings")
	}
	var result [][]int
	err := s.batchJSON(ctx, "/tokenize", struct {
		Contents []string `json:"contents"`
	}{inputs}, func(r *http.Response) error {
		var err error
		result, err = decodeBatchTokenIDs(r, len(inputs))
		return err
	})
	return result, err
}

// Read one complete HTTP frame, including any late transport error.
func decodeNativeBatch(reader io.Reader, dst any, kind string) error {
	decoder := json.NewDecoder(reader)
	if err := decoder.Decode(dst); err != nil {
		return err
	}
	if _, err := decoder.Token(); err != io.EOF {
		if err != nil {
			return err
		}
		return fmt.Errorf("unexpected data after %s batch", kind)
	}
	return nil
}

func decodeBatchTokenIDs(r *http.Response, count int) ([][]int, error) {
	var reader io.Reader = r.Body
	// Native replies have a compact envelope and a known length. For large
	// batches, read once and parse each row with the single-request decoder.
	if r.ContentLength >= 4096 {
		body, err := readNativeReply(reader, r.ContentLength)
		if err != nil {
			return nil, err
		}
		if rows, ok := compactTokenBatch(body, count); ok {
			return rows, nil
		}
		reader = bytes.NewReader(body)
	}
	var response struct {
		Tokens []nativeTokenIDs      `json:"tokens_batch"`
		Legacy nativeTokenIDs        `json:"tokens"`
		Error  *nativeEmbeddingError `json:"error"`
	}
	if err := decodeNativeBatch(reader, &response, "tokenization"); err != nil {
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

func compactTokenBatch(data []byte, count int) ([][]int, bool) {
	const prefix = `{"tokens_batch":[`
	rows, ok := bytes.CutPrefix(data, []byte(prefix))
	if !ok {
		return nil, false
	}
	result := make([][]int, count)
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
		} else if result[i], ok = compactTokenIDs(row); !ok {
			return nil, false
		}
		rows = rows[end+1:]
	}
	return result, bytes.Equal(rows, []byte("]}"))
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
	request := map[string]any{"input": inputs, "encoding_format": "base64"}
	if s.rawEmbeddings {
		request["embd_normalize"] = -1
	}
	var response struct {
		Error *nativeEmbeddingError `json:"error"`
		Data  []struct {
			Error     *nativeEmbeddingError `json:"error"`
			Embedding nativeEmbeddingVector `json:"embedding"`
			Index     *int                  `json:"index"`
		} `json:"data"`
		Usage struct {
			Tokens int `json:"prompt_tokens"`
		} `json:"usage"`
	}
	if err := s.batchJSON(ctx, "/v1/embeddings", request, func(r *http.Response) error {
		return decodeNativeBatch(r.Body, &response, "embedding")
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
	return result, response.Usage.Tokens, nil
}
