package safetensors

import (
	"bytes"
	"encoding/json"
	"fmt"
	"reflect"
	"testing"
)

func expertIndex(count int) []byte {
	var out bytes.Buffer
	out.WriteString(`{"metadata":{"total_size":268435456},"weight_map":{`)
	for i := range count {
		if i > 0 {
			out.WriteString(",\n")
		}
		fmt.Fprintf(&out, ` "model.layers.%d.mlp.experts.%d.gate_proj.weight": "model-%05d-of-00008.safetensors"`, i/64, i%64, i%8+1)
	}
	out.WriteString("}}")
	return out.Bytes()
}

func BenchmarkParseExpertIndex(b *testing.B) {
	data := expertIndex(4096)
	b.ReportAllocs()
	for b.Loop() {
		files, err := ParseWeightIndex(data)
		if err != nil || len(files) != 4096 {
			b.Fatal(len(files), err)
		}
	}
}

func TestParseExpertIndex(t *testing.T) {
	for _, tc := range []struct {
		name, extra string
		valid       bool
	}{
		{"plain", `,"tê:nsor": "shard-β.safetensors"`, true},
		{"escaped", `,"a\u0062": "path\\shard.safetensors"`, true},
		{"malformed", `,"a": 123`, false},
		{"duplicate", `,"x":"a","x":"b"`, false},
		{"escaped-duplicate", `,"x":"a","\u0078":"b"`, false},
		{"duplicate-map", `},"weight_map":{"x":"b"`, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			data := append(bytes.TrimSuffix(expertIndex(260), []byte("}}")), tc.extra+"}}"...)
			before := bytes.Clone(data)
			got, err := ParseWeightIndex(data)
			if (err == nil) != tc.valid || !bytes.Equal(data, before) {
				t.Fatalf("valid=%v, changed=%v, err=%v", tc.valid, !bytes.Equal(data, before), err)
			}
			if tc.valid {
				var index struct {
					Files map[string]string `json:"weight_map"`
				}
				clear(data)
				if err := json.Unmarshal(before, &index); err != nil || !reflect.DeepEqual(got, index.Files) {
					t.Fatalf("index differs from standard decoder: %v", err)
				}
			}
		})
	}
}
