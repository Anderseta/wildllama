package server

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func writeSafetensorsShowFixture(t testing.TB, capability string) string {
	t.Helper()
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	cfg, err := createConfigLayer(model.ConfigV2{ModelFormat: "safetensors", Capabilities: []string{capability}})
	if err != nil {
		t.Fatal(err)
	}
	config, err := manifest.NewLayer(strings.NewReader(`{"model_type":"fixture","max_position_embeddings":512}`), manifest.MediaTypeImageJSON)
	if err != nil {
		t.Fatal(err)
	}
	config.Name = "config.json"
	layers := []manifest.Layer{config}
	for i := range 16 {
		name := fmt.Sprintf("layer.%02d.weight", i)
		quantType := "int8"
		if i == 15 {
			name = "draft." + name
			quantType = "int4"
		}
		header := fmt.Appendf(nil, `{"__metadata__":{"quant_type":%q},%q:{"dtype":"U32","shape":[2,4],"data_offsets":[0,32]}}`, quantType, name)
		header = append(header, bytes.Repeat([]byte(" "), (-len(header))&7)...)
		data := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
		data = append(data, header...)
		data = append(data, make([]byte, 32)...)
		layer, err := manifest.NewLayer(bytes.NewReader(data), manifest.MediaTypeImageTensor)
		if err != nil {
			t.Fatal(err)
		}
		layer.Name = name
		layers = append(layers, layer)
	}
	name := model.ParseName("show-safetensors-fixture")
	if err := manifest.WriteManifest(name, *cfg, layers); err != nil {
		t.Fatal(err)
	}
	return name.String()
}

func BenchmarkGetModelInfoSafetensors(b *testing.B) {
	name := writeSafetensorsShowFixture(b, "completion")
	for _, verbose := range []bool{false, true} {
		b.Run(fmt.Sprintf("verbose=%t", verbose), func(b *testing.B) {
			req := api.ShowRequest{Model: name, Verbose: verbose}
			b.ReportAllocs()
			for b.Loop() {
				resp, err := GetModelInfo(req)
				if err != nil || resp.ModelInfo["general.parameter_count"] != int64(544) {
					b.Fatalf("show: %v, %v", resp, err)
				}
			}
		})
	}
}
