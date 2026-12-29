package ml

import (
	"errors"
	"math"
)

// NormalizeEmbeddingPrefix measures the norm over the entire vector, including its discarded suffix.
// Scale only the requested prefix, keeping both existing rounding steps.
func NormalizeEmbeddingPrefix(vec []float32, width int) ([]float32, error) {
	if width < 0 || width > len(vec) {
		return nil, errors.New("invalid embedding prefix width")
	}
	var sum float32
	for _, v := range vec {
		sum += v * v
	}

	// A nonfinite component always propagates to the sum of squares.
	// Only the exceptional path needs to distinguish it from finite overflow.
	if math.IsNaN(float64(sum)) {
		return nil, errors.New("embedding contains NaN or Inf values")
	}
	if math.IsInf(float64(sum), 1) {
		// Finite components can overflow the float32 sum of squares. Keep the
		// ordinary arithmetic unchanged, but avoid turning these vectors into zero.
		var wideSum float64
		for _, v := range vec {
			value := float64(v)
			if math.IsInf(value, 0) {
				return nil, errors.New("embedding contains NaN or Inf values")
			}
			wideSum += value * value
		}
		norm := 1.0 / max(math.Sqrt(wideSum), 1e-12)
		vec = vec[:width]
		for i, v := range vec {
			vec[i] = float32(float64(v) * norm)
		}
		return vec, nil
	}

	norm := float32(1.0 / max(math.Sqrt(float64(sum)), 1e-12))
	vec = vec[:width]
	for i := range vec {
		vec[i] *= norm
	}
	return vec, nil
}
