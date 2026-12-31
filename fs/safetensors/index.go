package safetensors

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"unicode/utf8"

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
	// The enclosing json.Unmarshal has already validated the syntax.
	// Leave escapes and UTF-8 replacement to the standard decoder.
	if len(data) >= 4096 && data[0] == '{' && bytes.IndexByte(data, '\\') < 0 && utf8.Valid(data) {
		if files := compactWeightMap(data); files != nil {
			*m = files
			return nil
		}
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

// Expert indexes repeat a handful of shard paths across thousands of
// entries. Copy each common path once and pack names in bounded chunks.
// Fall back on duplicates and non-strings to preserve the usual errors.
func compactWeightMap(data []byte) map[string]string {
	files := make(map[string]string, min(bytes.Count(data, []byte(":")), 4096))
	shards := make(map[string]string)
	var names strings.Builder
	err := jsonparser.ObjectEach(data, func(key, raw []byte, kind jsonparser.ValueType, _ int) error {
		if kind != jsonparser.String {
			return jsonparser.MalformedObjectError
		}
		path, ok := shards[string(raw)]
		if !ok {
			path = string(raw)
			if len(shards) < 256 {
				shards[path] = path
			}
		}
		count := len(files)
		files[compactString(&names, key)] = path
		if len(files) == count {
			return jsonparser.MalformedObjectError
		}
		return nil
	})
	if err != nil {
		return nil
	}
	return files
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
