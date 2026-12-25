package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"

	"github.com/ollama/ollama/api"
)

func (s *llamaServerRunner) SystemOne(ctx context.Context, state, questions json.RawMessage, images []api.ImageData) (answers, usage json.RawMessage, err error) {
	// Include expensive state/image preparation in the existing runner slot
	// budget. Queued requests must not each retain a fully encoded extra copy.
	if err := s.acquireSlots(ctx, 1); err != nil {
		return nil, nil, err
	}
	defer s.sem.Release(1)
	defer s.status.beginRuntimeRequest(api.RequestID(ctx))()

	request := struct {
		State     json.RawMessage `json:"state"`
		Images    []string        `json:"images,omitempty"`
		Questions json.RawMessage `json:"questions"`
	}{State: state, Questions: questions}
	for _, image := range images {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		data, err := llamaServerMediaBytes(image)
		if err != nil {
			return nil, nil, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: err.Error()}
		}
		request.Images = append(request.Images, imageDataURL(http.DetectContentType(data), data))
	}
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	data, err := json.Marshal(request)
	if err != nil {
		return nil, nil, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d/v1/systemone", s.port), bytes.NewReader(data))
	if err != nil {
		return nil, nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	memoryVersion := s.status.memoryFailureVersion()
	res, err := s.httpClient().Do(req)
	if err != nil {
		if ctx.Err() != nil {
			return nil, nil, ctx.Err()
		}
		if msg := s.status.memoryFailureSince(memoryVersion); msg != "" {
			return nil, nil, fmt.Errorf("decision failed: %s: %w", msg, err)
		}
		return nil, nil, err
	}
	defer res.Body.Close()
	body, err := io.ReadAll(res.Body)
	if err != nil {
		return nil, nil, err
	}
	if res.StatusCode != http.StatusOK {
		msg := s.statusErrorMessage(body, memoryVersion)
		// Decision models that read a whole prompt in one batch run with a batch
		// as large as the context, so outgrowing it means outgrowing the context.
		if strings.Contains(msg, "physical batch size") {
			return nil, nil, api.StatusError{StatusCode: http.StatusBadRequest, ErrorMessage: promptTooLongMessage}
		}
		return nil, nil, api.StatusError{StatusCode: res.StatusCode, ErrorMessage: msg}
	}
	var response struct {
		Answers json.RawMessage `json:"answers"`
		Usage   json.RawMessage `json:"usage"`
	}
	if err := json.Unmarshal(body, &response); err != nil {
		return nil, nil, fmt.Errorf("invalid decision response: %w", err)
	}
	return response.Answers, response.Usage, nil
}
