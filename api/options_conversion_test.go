package api

import (
	"encoding/json"
	"math"
	"slices"
	"testing"
)

func TestOptionsFromMapRejectsLossyNumbers(t *testing.T) {
	for _, name := range []string{"num_ctx", "num_batch", "main_gpu", "draft_num_predict", "num_predict"} {
		for _, invalid := range []float64{1.5, -0.5, math.NaN(), math.Inf(1), -math.MaxFloat64, -float64(math.MinInt)} {
			var opts Options
			if err := opts.FromMap(map[string]any{name: invalid}); err == nil {
				t.Errorf("accepted %s=%v", name, invalid)
			}
		}
	}
	for _, invalid := range []any{math.Inf(-1), math.NaN(), math.MaxFloat64, float32(math.Inf(1))} {
		var opts Options
		if err := opts.FromMap(map[string]any{"temperature": invalid}); err == nil {
			t.Errorf("accepted temperature=%v", invalid)
		}
	}
	for _, invalid := range []string{"NaN", "+Inf", "-Inf"} {
		if _, err := FormatParams(map[string][]string{"temperature": {invalid}}); err == nil {
			t.Errorf("formatted temperature=%s", invalid)
		}
	}
}

func TestOptionsFromMapFormattedParams(t *testing.T) {
	params, err := FormatParams(map[string][]string{
		"use_mmap": {"false"}, "temperature": {"0.75"}, "stop": {"one", "two"},
		"num_ctx": {"81920"}, "num_gpu": {"-1"}, "main_gpu": {"0"},
	})
	if err != nil {
		t.Fatal(err)
	}
	var opts Options
	if err := opts.FromMap(params); err != nil {
		t.Fatal(err)
	}
	*params["use_mmap"].(*bool) = true
	params["stop"].([]string)[0] = "overwritten"
	if opts.UseMMap == nil || *opts.UseMMap || opts.Temperature != .75 ||
		!slices.Equal(opts.Stop, []string{"one", "two"}) || opts.NumCtx != 81920 ||
		opts.NumGPU != -1 || opts.MainGPU == nil || *opts.MainGPU != 0 {
		t.Fatalf("profile changed in conversion: %+v", opts)
	}
}

func TestDurationRejectsOverflow(t *testing.T) {
	for _, raw := range []string{"9223372037", "1e200"} {
		var d Duration
		if err := json.Unmarshal([]byte(raw), &d); err == nil {
			t.Errorf("accepted %s seconds as %v", raw, d)
		}
	}
}
