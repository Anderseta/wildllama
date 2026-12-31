package server

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"slices"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/types/model"
)

func TestGGUFModelSamplerInheritance(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	_, digest := createBinFile(t, map[string]any{
		"general.sampling.top_k":          float32(8.5),
		"general.sampling.temp":           float32(0),
		"general.sampling.penalty_last_n": uint64(1) << 63,
		"general.sampling.min_p":          float64(1e70),
		"general.sampling.top_p":          float32(0.75),
	}, nil)
	cfg, err := createConfigLayer(model.ConfigV2{ModelFormat: "gguf", GenerationDefaults: model.GenerationDefaults{
		"top_k": 40, "temperature": 0.7, "top_p": 0.8, "min_p": 0.1, "num_ctx": 3, "repeat_last_n": 128,
	}})
	if err != nil {
		t.Fatal(err)
	}
	m, err := modelFromManifest(model.ParseName("samplers"), &manifest.Manifest{
		Config: *cfg, Layers: []manifest.Layer{{MediaType: manifest.MediaTypeImageModel, Digest: digest}},
	})
	if err != nil {
		t.Fatal(err)
	}
	opts, err := (&Server{}).modelOptions(m, nil)
	if err != nil || opts.Temperature != 0 || opts.TopK != 40 || opts.TopP != 0.75 || opts.MinP != 0.1 ||
		opts.RepeatLastN != 128 || opts.NumCtx == 3 || m.Config.GenerationDefaults["temperature"] != 0.7 {
		t.Fatalf("unexpected effective defaults: %#v, err %v", m.GenerationDefaults, err)
	}
	m.Options = map[string]any{"temperature": 0.6, "top_k": 7}
	opts, err = (&Server{}).modelOptions(m, map[string]any{"top_k": 0})
	if err != nil || opts.Temperature != 0.6 || opts.TopK != 0 {
		t.Fatalf("overrides lost: temperature %v top_k %v error %v", opts.Temperature, opts.TopK, err)
	}
}

func TestGGUFModelLegacyProjectorKeys(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	for _, flag := range []string{"has_vision_encoder", "has_audio_encoder"} {
		// The usual fixture writer implicitly prefixes both keys with "clip.".
		b := ggufBytes(2, nil)
		put := func(v string) {
			b = binary.LittleEndian.AppendUint64(b, uint64(len(v)))
			b = append(b, v...)
		}
		put("general.architecture")
		b = binary.LittleEndian.AppendUint32(b, 8)
		put("clip")
		put(flag)
		b = binary.LittleEndian.AppendUint32(b, 7)
		b = append(b, 1)
		b = append(b, make([]byte, (-len(b))&31)...)
		layer, err := manifest.NewLayer(bytes.NewReader(b), manifest.MediaTypeImageProjector)
		if err != nil {
			t.Fatal(err)
		}
		path, err := manifest.BlobsPath(layer.Digest)
		if err != nil {
			t.Fatal(err)
		}
		md, err := gguf.ReadFileMetadata(path, 8)
		if err != nil || !isProjectorGGUF(md) {
			t.Fatalf("flag %s: %v", flag, err)
		}
		cached, err := readGGUFMetadata(layer.Digest)
		if err != nil || projectorHasAudio(cached) != (flag == "has_audio_encoder") {
			t.Fatalf("cached flag %s: %v", flag, err)
		}
	}
}

func TestGGUFModelProjectorModalities(t *testing.T) {
	for _, tc := range []struct {
		name          string
		kv            map[string]any
		vision, audio bool
	}{
		{"audio", map[string]any{"clip.has_audio_encoder": true}, false, true},
		{"vision", map[string]any{"clip.has_vision_encoder": true}, true, false},
		{"audio-only", map[string]any{"clip.has_audio_encoder": true, "clip.has_vision_encoder": false}, false, true},
		{"audio-blocks", map[string]any{"clip.audio.block_count": uint32(4)}, false, true},
		{"both", map[string]any{"clip.has_audio_encoder": true, "clip.vision.block_count": uint32(2)}, true, true},
		{"legacy", map[string]any{"general.type": "mmproj"}, true, false},
		{"disabled", map[string]any{"general.type": "mmproj", "clip.has_audio_encoder": false, "clip.audio.block_count": uint32(4)}, true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv("OLLAMA_MODELS", t.TempDir())
			_, base := createBinFile(t, map[string]any{"test.vision.block_count": uint32(0), "test.audio.block_count": uint32(0)}, nil)
			tc.kv["general.architecture"] = "clip"
			_, proj := createBinFile(t, tc.kv, nil)
			resp := createRequest(t, (&Server{}).CreateHandler, api.CreateRequest{
				Model: tc.name, Files: map[string]string{"base.gguf": base, "mmproj.gguf": proj}, Stream: &stream,
			})
			if resp.Code != 200 {
				t.Fatalf("import failed: %v", resp.Body)
			}
			show, err := GetModelInfo(api.ShowRequest{Model: tc.name})
			if err != nil {
				t.Fatal(err)
			}
			tags := listedModel(t, tc.name+":latest")
			if !slices.Equal(tags.Capabilities, show.Capabilities) ||
				slices.Contains(show.Capabilities, model.CapabilityVision) != tc.vision ||
				slices.Contains(show.Capabilities, model.CapabilityAudio) != tc.audio {
				t.Fatalf("show %v, tags %v, want vision %t audio %t", show.Capabilities, tags.Capabilities, tc.vision, tc.audio)
			}
		})
	}
}

func TestGGUFModelCatalogPreservesBrokenModelForRepair(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	name := model.ParseName("broken-gguf")
	cfg, err := createConfigLayer(model.ConfigV2{ModelFormat: "gguf", ModelFamily: "bert"})
	if err != nil {
		t.Fatal(err)
	}
	layer, err := manifest.NewLayer(bytes.NewReader([]byte("GGUF")), manifest.MediaTypeImageModel)
	if err != nil {
		t.Fatal(err)
	}
	if err := manifest.WriteManifest(name, *cfg, []manifest.Layer{layer}); err != nil {
		t.Fatal(err)
	}
	row := listedModel(t, "broken-gguf:latest")
	if len(row.Capabilities) != 0 || row.Details.Family != "bert" || row.Digest == "" {
		t.Fatalf("broken GGUF advertised unsupported capabilities or lost identity: %+v", row)
	}
}

func TestGGUFModelDetailsMatchAcrossEndpoints(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	createListedModelFromKV(t, "dims", map[string]any{
		"test.context_length": uint32(65536), "test.embedding_length": uint32(4096),
		"general.file_type": uint32(15),
	}, "")
	got, err := GetModelInfo(api.ShowRequest{Model: "dims"})
	if err != nil {
		t.Fatal(err)
	}
	list := listedModel(t, "dims:latest")
	for _, d := range []api.ModelDetails{got.Details, list.Details} {
		if d.ContextLength != 65536 || d.EmbeddingLength != 4096 || d.QuantizationLevel != "Q4_K_M" {
			t.Errorf("unexpected dimensions: %+v", d)
		}
	}
	for _, invalid := range []any{"string", json.Number("4294967311"), json.Number("18446744073709551615"), json.Number("-4294967296")} {
		m := &Model{ModelPath: "model.gguf", metadata: ggufMetadata{KV: map[string]any{"general.file_type": invalid}}}
		if details := modelDetailsFor(m, m.Config, ""); !isUnknownQuantization(details.QuantizationLevel) {
			t.Errorf("bad file_type %v turned into %s", invalid, details.QuantizationLevel)
		}
	}
}
