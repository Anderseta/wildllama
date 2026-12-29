package server

import (
	"encoding/base64"
	"errors"
	"fmt"
	"strings"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
)

// Zero is a valid token. Missing or invalid IDs must never match ordinary
// tokens when deciding whether to reserve BOS/EOS space.
func embeddingSpecialToken(md ggufMetadata, key string) int {
	if n, ok := md.number(key); ok {
		if id, err := n.Int64(); err == nil && id >= 0 && int64(int(id)) == id {
			return int(id)
		}
	}
	return -1
}

func parseEmbeddingItem(fields map[string]any) (embeddingInput, error) {
	var item embeddingInput
	for key, value := range fields {
		if _, ok := value.(string); !ok {
			return item, fmt.Errorf("input.%s must be a string", key)
		}
		switch key {
		case "text", "image", "audio":
		case "video":
			return item, errors.New("input.video not supported")
		default:
			return item, fmt.Errorf("unknown input field %q", key)
		}
	}

	item.text, _ = fields["text"].(string)
	// The runner binds media to prompt markers by position. JSON object key
	// order must not change the embedding for the same document.
	for _, key := range [...]string{"image", "audio"} {
		if encoded, ok := fields[key].(string); ok {
			raw, err := base64.StdEncoding.DecodeString(encoded)
			if err != nil {
				return item, fmt.Errorf("input.%s: %w", key, err)
			}
			if len(raw) == 0 {
				return item, fmt.Errorf("input.%s is empty", key)
			}
			item.media = append(item.media, raw)
		}
	}
	if item.text == "" && len(item.media) == 0 {
		return item, errors.New("input item has no text, image, or audio")
	}
	return item, nil
}

// Validate aggregate work before decoding media or reserving a model. A compact
// list of repeated strings can otherwise allocate arbitrarily many full vectors.
func validateEmbeddingInput(input any, limits inferenceLimits) (int, error) {
	count := 1
	if batch, ok := input.([]any); ok {
		count = len(batch)
	}
	// A standalone empty prompt is a load-only request. Empty rows inside
	// an actual batch still have a corresponding output vector.
	if input == nil || input == "" {
		count = 0
	}
	if count > limits.EmbedItems {
		return 0, fmt.Errorf("embedding input exceeds %d items", limits.EmbedItems)
	}
	var decoded int64
	check := func(value any) error {
		if item, ok := value.(map[string]any); ok {
			for _, key := range []string{"image", "audio"} {
				encoded, ok := item[key].(string)
				if !ok {
					continue
				}
				// DecodedLen is an upper bound. Do not allocate to establish it.
				size := int64(base64.StdEncoding.DecodedLen(len(encoded)))
				if strings.HasSuffix(encoded, "==") {
					size -= 2
				} else if strings.HasSuffix(encoded, "=") {
					size--
				}
				if size > 0 {
					decoded += size
				}
				if decoded > limits.DecodedBytes {
					return fmt.Errorf("embedding media exceeds %d decoded bytes", limits.DecodedBytes)
				}
			}
		}
		return nil
	}
	if batch, ok := input.([]any); ok {
		for _, item := range batch {
			if err := check(item); err != nil {
				return 0, err
			}
		}
	} else if err := check(input); err != nil {
		return 0, err
	}
	return count, nil
}

func validateEmbeddingOutput(count int, m *Model, req api.EmbedRequest, limits inferenceLimits) error {
	_, err := embeddingOutputBytes(count, m, limits)
	return err
}

func embeddingOutputBytes(count int, m *Model, limits inferenceLimits) (int64, error) {
	dimensions := int64(m.metadata.Int("embedding_length"))
	if dimensions <= 0 {
		dimensions = int64(m.Config.EmbedLen)
	}
	if dimensions <= 0 {
		dimensions = 65536
	} // Unknown metadata must not disable the allocation guard.
	if count > 0 && dimensions > limits.OutputBytes/4/int64(count) {
		return 0, fmt.Errorf("embedding output exceeds %d bytes; reduce the input batch", limits.OutputBytes)
	}
	return int64(count) * dimensions * 4, nil
}

func shrinkEmbeddingReservation(c *gin.Context, outputBytes int64) error {
	value, exists := c.Get("wildllama_reservation")
	if !exists {
		return nil
	}
	reservation, ok := value.(*inferenceReservation)
	if !ok {
		return nil
	}
	base, ok := c.Get("wildllama_input_reservation")
	if !ok {
		return nil
	}
	input, ok := base.(int64)
	if !ok {
		return nil
	}
	if value, exists := c.Get("wildllama_body_counter"); exists {
		if counter, ok := value.(*inferenceBodyCounter); ok {
			input = inferenceInputWeight(counter.read)
		}
	}
	// Release conservative output capacity before inference. Small embedding
	// batches then use all available slots, without a second acquisition that
	// could deadlock while holding already parsed input buffers.
	if outputBytes < 0 || !reservation.shrink(input+3*outputBytes) {
		return errInferenceSize
	}
	return nil
}
