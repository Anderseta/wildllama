package safetensors

import (
	"encoding/json"
	"fmt"

	"github.com/buger/jsonparser"
)

// ParseWeightIndex reads the assignments from model.safetensors.index.json.
// Reject ambiguous assignments before they can hide an entire shard.
func ParseWeightIndex(data []byte) (map[string]string, error) {
	var index struct {
		WeightMap weightMap `json:"weight_map"`
	}
	if err := json.Unmarshal(data, &index); err != nil {
		return nil, err
	}
	if len(index.WeightMap) == 0 {
		return nil, fmt.Errorf("model.safetensors.index.json has no entries in weight_map")
	}
	return index.WeightMap, nil
}

type weightMap map[string]string

func (m *weightMap) UnmarshalJSON(data []byte) error {
	if *m != nil {
		return fmt.Errorf("duplicate weight_map in safetensors index")
	}
	var files map[string]string
	if err := json.Unmarshal(data, &files); err != nil {
		return err
	}
	if err := checkTensorNames(data, len(files)); err != nil {
		return fmt.Errorf("invalid weight_map: %w", err)
	}
	*m = files
	return nil
}

// encoding/json silently merges repeated keys. Count the original members
// against the decoded map to catch duplicates, including escaped spellings,
// without retaining a second map of all tensor names.
func checkTensorNames(data []byte, unique int) error {
	count := 0
	err := jsonparser.ObjectEach(data, func(_, _ []byte, _ jsonparser.ValueType, _ int) error {
		count++
		return nil
	})
	if err != nil {
		return err
	}
	if count != unique {
		return fmt.Errorf("duplicate tensor names in safetensors object (%d entries, %d unique)", count, unique)
	}
	return nil
}
