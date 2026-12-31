package model

import (
	"encoding/json"
	"math"
)

// GenerationDefaults contains model-authored sampler defaults keyed by Ollama
// option names.
type GenerationDefaults map[string]any

type generationDefaultKind int

const (
	generationDefaultInt generationDefaultKind = iota
	generationDefaultFloat
)

type generationDefaultMapping struct {
	option   string
	hfKeys   []string
	ggufKeys []string
	kind     generationDefaultKind
}

func generationDefault(option string, kind generationDefaultKind, ggufKey string, hfKeys ...string) generationDefaultMapping {
	return generationDefaultMapping{
		option:   option,
		hfKeys:   hfKeys,
		ggufKeys: []string{ggufKey},
		kind:     kind,
	}
}

var generationDefaultMappings = []generationDefaultMapping{
	generationDefault("top_k", generationDefaultInt, "general.sampling.top_k", "top_k"),
	generationDefault("top_p", generationDefaultFloat, "general.sampling.top_p", "top_p"),
	generationDefault("min_p", generationDefaultFloat, "general.sampling.min_p", "min_p"),
	generationDefault("typical_p", generationDefaultFloat, "general.sampling.typ_p"), // GGUF only: MLX does not support typical_p
	generationDefault("temperature", generationDefaultFloat, "general.sampling.temp", "temperature"),
	generationDefault("repeat_last_n", generationDefaultInt, "general.sampling.penalty_last_n", "repeat_last_n", "penalty_last_n"),
	generationDefault("repeat_penalty", generationDefaultFloat, "general.sampling.penalty_repeat", "repetition_penalty", "repeat_penalty", "penalty_repeat"),
	generationDefault("presence_penalty", generationDefaultFloat, "general.sampling.penalty_present", "presence_penalty"),
	generationDefault("frequency_penalty", generationDefaultFloat, "general.sampling.penalty_freq", "frequency_penalty"),
}

// GenerationDefaultOptions returns the Ollama option names that can be populated
// from model-authored generation defaults.
func GenerationDefaultOptions() []string {
	options := make([]string, 0, len(generationDefaultMappings))
	for _, mapping := range generationDefaultMappings {
		options = append(options, mapping.option)
	}

	return options
}

// ParseHFGenerationDefaults extracts sampler defaults from Hugging Face
// generation_config.json data.
func ParseHFGenerationDefaults(data []byte) (GenerationDefaults, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, err
	}

	defaults := GenerationDefaults{}
	for _, mapping := range generationDefaultMappings {
		for _, key := range mapping.hfKeys {
			b, ok := raw[key]
			if !ok {
				continue
			}

			switch mapping.kind {
			case generationDefaultInt:
				if value, ok := intGenerationDefault(b); ok {
					defaults[mapping.option] = value
				}
			case generationDefaultFloat:
				if value, ok := floatGenerationDefault(b); ok {
					defaults[mapping.option] = value
				}
			}

			if _, ok := defaults[mapping.option]; ok {
				break
			}
		}
	}

	if len(defaults) == 0 {
		return nil, nil
	}

	return defaults, nil
}

// ParseGGUFGenerationDefaults extracts sampler defaults from GGUF metadata.
func ParseGGUFGenerationDefaults(intValue func(string) (int64, bool), floatValue func(string) (float64, bool)) GenerationDefaults {
	defaults := GenerationDefaults{}
	for _, mapping := range generationDefaultMappings {
		for _, key := range mapping.ggufKeys {
			switch mapping.kind {
			case generationDefaultInt:
				if value, ok := intValue(key); ok && value >= math.MinInt && value <= math.MaxInt {
					defaults[mapping.option] = value
				}
			case generationDefaultFloat:
				if value, ok := floatValue(key); ok && validSamplerFloat(value) {
					defaults[mapping.option] = value
				}
			}

			if _, ok := defaults[mapping.option]; ok {
				break
			}
		}
	}

	if len(defaults) == 0 {
		return nil
	}

	return defaults
}

func intGenerationDefault(data json.RawMessage) (int64, bool) {
	var value int64
	if err := json.Unmarshal(data, &value); err == nil {
		return value, string(data) != "null" && value >= math.MinInt && value <= math.MaxInt
	}

	var f float64
	if err := json.Unmarshal(data, &f); err != nil {
		return 0, false
	}

	return SamplerInteger(f)
}

// SamplerInteger accepts whole floating-point values (e.g. 40.0) under
// the same rules as Options.FromMap. Do not silently truncate a fraction.
func SamplerInteger(value float64) (int64, bool) {
	if value >= math.MinInt && value < -float64(math.MinInt) && value == math.Trunc(value) {
		return int64(value), true
	}
	return 0, false
}

func validSamplerFloat(value float64) bool {
	return !math.IsNaN(value) && !math.IsInf(float64(float32(value)), 0)
}

func floatGenerationDefault(data json.RawMessage) (float64, bool) {
	var value float64
	if err := json.Unmarshal(data, &value); err != nil || string(data) == "null" {
		return 0, false
	}

	return value, validSamplerFloat(value)
}

// WithConfig fills gaps in the GGUF sampler from the manifest. Only
// known sampling fields belong here, never runner or placement options.
// Neither the GGUF values nor the manifest are modified.
func (d GenerationDefaults) WithConfig(config GenerationDefaults) GenerationDefaults {
	if len(config) == 0 {
		return d
	}
	var merged GenerationDefaults
	for _, mapping := range generationDefaultMappings {
		v, ok := d[mapping.option]
		if !ok {
			v = config[mapping.option]
		}
		switch n := v.(type) {
		case float64:
			if mapping.kind == generationDefaultInt {
				if v, ok = SamplerInteger(n); !ok {
					continue
				}
			} else if !validSamplerFloat(n) {
				continue
			}
		case int64:
			if mapping.kind == generationDefaultFloat {
				v = float64(n)
			} else if n < math.MinInt || n > math.MaxInt {
				continue
			}
		default:
			continue
		}
		if merged == nil {
			merged = make(GenerationDefaults)
		}
		merged[mapping.option] = v
	}
	return merged
}
